"""Policy-loss-trained Mamba memory, independent of the frozen task observer."""
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from models.task_context_encoder import reference_step


@dataclass
class PolicyTemporalState:
    layers: list
    steps: int = 0


RECURRENCES = ('mamba', 'none')


class PerFrameBlock(nn.Module):
    """The Mamba block with its causal convolution and selective scan removed (recurrence ablation, 2026-12-05).

    Mamba: in_proj -> (x, z); x -> causal conv -> SiLU -> selective scan (+ D skip); y * SiLU(z) -> out_proj.
    Here:  in_proj -> (x, z); SiLU(x) * SiLU(z) -> out_proj. Same widths (expand 2), bias-free projections as in
    mamba_ssm, about the same parameter count (6 width^2), and no dependence on earlier frames: each output depends only
    on the current frame's input. That input (observer summary or plain projection) includes the state and elapsed-time
    features unless the model removes the clock (ALIGNIntentionModel policy_temporal_time=False).
    """
    def __init__(self, width, expand=2):
        super().__init__()
        inner = expand * width
        self.in_proj = nn.Linear(width, 2 * inner, bias=False)
        self.out_proj = nn.Linear(inner, width, bias=False)

    def forward(self, x):
        a, z = self.in_proj(x).chunk(2, -1)
        return self.out_proj(F.silu(a) * F.silu(z))


class PolicyTemporalEncoder(nn.Module):
    def __init__(self, input_dim, token_dim, width=128, layers=1, frame_config=None, recurrence='mamba'):
        super().__init__()
        if any(not isinstance(x, int) or isinstance(x, bool) or x < 1
               for x in (input_dim, token_dim, width, layers)):
            raise ValueError('Policy temporal dimensions/layers must be positive integers')
        if recurrence not in RECURRENCES:
            raise ValueError(f'Unknown policy temporal recurrence {recurrence!r}')
        # 'none': the same residual stack with per-frame blocks, so the token is a function of the current frame's
        # input only (visual slots, state and, unless removed by the model, elapsed time).
        self.recurrence = recurrence
        self.input = nn.Sequential(nn.LayerNorm(input_dim), nn.Linear(input_dim, width))
        if recurrence == 'mamba':
            from mamba_ssm import Mamba
            self.blocks = nn.ModuleList([Mamba(d_model=width, d_state=16, d_conv=4,
                expand=2, layer_idx=i) for i in range(layers)])
        else:
            self.blocks = nn.ModuleList([PerFrameBlock(width) for _ in range(layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(width) for _ in range(layers)])
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, token_dim))
        # Optional plain per-frame projection trained end to end by the policy
        # loss: the observer summary's architecture (CLS + 2x2 cells + state +
        # time) without its task-contrastive teacher pretraining. Built last so
        # the Mamba weights draw the same initial values with or without it.
        self.frame = None
        if frame_config is not None:
            from models.task_context_teacher import DemonstrationSummary
            if frame_config.get('width') != input_dim:
                raise ValueError('Plain frame projection width must equal the policy temporal input width')
            self.frame = DemonstrationSummary(frame_config['cameras'], frame_config['raw_dim'], frame_config['width'])

    def project(self, slots, geometry, seconds):
        """Frame inputs (TaskContextPolicyBranch.frame_inputs) -> B,T,input_dim."""
        if self.frame is None:
            raise ValueError('This policy temporal encoder reads the observer summary; it has no frame projection')
        with torch.autocast(device_type=geometry.device.type, enabled=False):
            return self.frame(slots.float(), geometry.float(), seconds.float())

    def forward(self, summaries, lengths):
        if summaries.ndim != 3 or lengths.shape != summaries.shape[:1]:
            raise ValueError('Policy temporal encoder requires B,T,D summaries and B lengths')
        if (lengths < 1).any() or (lengths > summaries.shape[1]).any():
            raise ValueError('Invalid policy temporal sequence lengths')
        valid = torch.arange(summaries.shape[1], device=summaries.device)[None] < lengths[:, None]
        # Sanitize padding before projection while preserving trainable summary gradients.
        summaries = torch.where(valid[..., None], summaries, 0.)
        with torch.autocast(device_type=summaries.device.type, enabled=False):
            x = self.input(summaries.float())
            for norm, block in zip(self.norms, self.blocks):
                value = norm(x)
                if x.is_cuda or self.recurrence == 'none':
                    y = block(value)
                else:
                    conv, ssm = block.allocate_inference_cache(len(x), x.shape[1])
                    values = []
                    for t in range(x.shape[1]):
                        y, conv, ssm = reference_step(block, value[:, t], conv, ssm)
                        values.append(y)
                    y = torch.stack(values, 1)
                x = x + y
            tokens = self.output(x)
        return torch.where(valid[..., None], tokens, 0.).unsqueeze(-2)

    def new_stream(self, batch_size):
        if self.recurrence == 'none':
            return PolicyTemporalState([None] * len(self.blocks))
        return PolicyTemporalState([block.allocate_inference_cache(batch_size, 1) for block in self.blocks])

    @torch.no_grad()
    def step(self, summary, state):
        with torch.autocast(device_type=summary.device.type, enabled=False):
            x = self.input(summary.float())
            for i, (norm, block) in enumerate(zip(self.norms, self.blocks)):
                value = norm(x)
                if self.recurrence == 'none':
                    x = x + block(value)
                    continue
                conv, ssm = state.layers[i]
                if x.is_cuda:
                    y, conv, ssm = block.step(value[:, None], conv, ssm)
                    y = y[:, 0]
                else:
                    y, conv, ssm = reference_step(block, value, conv, ssm)
                state.layers[i] = conv, ssm
                x = x + y
            token = self.output(x).unsqueeze(-2)
        state.steps += 1
        return token
