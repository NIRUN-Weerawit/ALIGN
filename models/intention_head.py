#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Intention heads: K past states + intent tokens → K future actions.

V4: All heads consume intent tokens (B, N, intent_dim) instead of
h_current (B, mamba_output_dim). Text conditioning removed.

Supported V4 heads: DiffusionPolicyHead and FlowMatchingPolicyHead.
Legacy regression heads are future work for the V4 training contract:
  - IntentionTransformerHead: standard transformer (K+N tokens)
  - MambaActionHead: Mamba recurrent head
  - DiffusionPolicyHead: 1D U-Net (Chi et al. 2023)

All consume:
  - z_v_pooled_window: (B, K, pool_out_dim) — K past pooled visions
  - z_s_window:        (B, K, state_dim)    — K past states
  - intent_emb:        (B, N, intent_dim)   — N intent tokens (V4)

Output:
  - actions: (B, K, action_dim) — K future actions
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
from models.attention_backend import attention_backend as _diffusion_attention_backend


def _valid_loss_samples(actions_target, cond, sample_mask):
    """Exclude padded samples before noise generation and loss reduction.

    Returns the kept rows and their indices. A host mask selects them without
    waiting for CUDA; a device mask costs one nonzero() read instead of several.
    """
    if sample_mask is None:
        return actions_target, cond, None
    sample_mask = sample_mask.to(dtype=torch.bool)
    if sample_mask.shape != (actions_target.shape[0],):
        raise ValueError("sample_mask must have shape (batch_size,)")
    index = sample_mask.nonzero().squeeze(1)
    if not index.numel():
        raise ValueError("loss requires at least one valid sample")
    index = index.to(actions_target.device, non_blocking=True)
    return actions_target.index_select(0, index), cond.index_select(0, index), index


# ================================================================
# Intention Transformer Head
# ================================================================

class IntentionTransformerHead(nn.Module):
    """Transformer head for action prediction from intention state.

    Prepends N intent tokens as context tokens, then K per-timestep
    tokens from concat[z_v_pooled, z_s]. Transformer encoder over
    (K+N) tokens. Output K actions.

    Args:
        pool_out_dim:     dim of z_v_pooled (V * vision_dim)
        state_dim:        robot state dim (e.g., 256)
        intent_dim:       intent token dim (e.g., 512). Set to 0 to disable.
        action_dim:       action output dim (e.g., 7)
        chunk_size:       K — number of past steps / future actions
        num_intent_tokens: N — number of intent tokens (default 2)
        d_model:          internal transformer dim
        nhead:            attention heads
        num_layers:       transformer layers
        dim_feedforward:  FFN dim
        dropout:          dropout
    """
    def __init__(self, pool_out_dim: int = 256, state_dim: int = 256,
                 intent_dim: int = 512, action_dim: int = 6,
                 chunk_size: int = 10, num_intent_tokens: int = 2,
                 d_model: int = 384, nhead: int = 4,
                 num_layers: int = 2, dim_feedforward: int = 1024,
                 dropout: float = 0.0):
        super().__init__()
        self.chunk_size = chunk_size
        self.action_dim = action_dim
        self.pool_out_dim = pool_out_dim
        self.state_dim = state_dim
        self.d_model = d_model
        self.use_intent = intent_dim > 0
        self.num_intent_tokens = num_intent_tokens
        self.intent_dim = intent_dim

        # Per-timestep projection: concat[z_v_pooled, z_s] → d_model
        per_step_in_dim = pool_out_dim + state_dim
        self.input_proj = nn.Linear(per_step_in_dim, d_model)

        # Intent token projection (prepended as context tokens)
        if self.use_intent:
            self.intent_proj = nn.Linear(intent_dim, d_model)
        else:
            self.intent_proj = None

        # Positional encoding (learned) — sized for K+N tokens
        self.pos_emb = nn.Parameter(
            torch.randn(chunk_size + num_intent_tokens, d_model) * 0.02
        )

        # Transformer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead,
            dim_feedforward=dim_feedforward, batch_first=True,
            dropout=dropout, activation='gelu',
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers
        )

        # Output: K actions (one per timestep)
        self.output_proj = nn.Linear(d_model, action_dim)

        # Initialize output near zero (identity-ish start)
        nn.init.normal_(self.output_proj.weight, std=1e-3)
        nn.init.zeros_(self.output_proj.bias)

    def forward(self, z_v_pooled_window: torch.Tensor,
                z_s_window: torch.Tensor,
                intent_emb: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            z_v_pooled_window: (B, K, pool_out_dim) — K past pooled visions
            z_s_window:        (B, K, state_dim)    — K past states
            intent_emb:        (B, N, intent_dim)   — N intent tokens (or None)
        Returns:
            actions: (B, K, action_dim) — K future actions
        """
        B, K = z_v_pooled_window.shape[:2]
        assert K == self.chunk_size, (
            f"Window size {K} doesn't match chunk_size {self.chunk_size}"
        )

        # Per-timestep input: concat[z_v_pooled, z_s]
        per_step_in = torch.cat([z_v_pooled_window, z_s_window], dim=-1)
        x = self.input_proj(per_step_in)  # (B, K, d_model)

        # Prepend intent tokens as context
        if self.use_intent and intent_emb is not None:
            intent_tokens = self.intent_proj(intent_emb)  # (B, N, d_model)
            x = torch.cat([intent_tokens, x], dim=1)  # (B, K+N, d_model)

        # Add positional encoding
        x = x + self.pos_emb[:x.size(1)].unsqueeze(0)

        # Transformer (use math backend to avoid cuDNN issues with Mamba)
        try:
            from torch.nn.attention import sdpa_kernel, SDPBackend
            with sdpa_kernel(backends=[SDPBackend.MATH]):
                x = self.transformer(x)
        except ImportError:
            x = self.transformer(x)

        # Drop intent tokens; keep K timestep tokens
        if self.use_intent and intent_emb is not None:
            N = intent_emb.shape[1]
            x = x[:, N:]  # (B, K, d_model)

        # Output: K actions
        actions = self.output_proj(x)  # (B, K, action_dim)
        return actions


# ================================================================
# Mamba Action Head
# ================================================================

try:
    from mamba_ssm import Mamba as _MambaSSM
    _HAS_MAMBA_HEAD = True
except ImportError:
    _HAS_MAMBA_HEAD = False


class MambaActionHead(nn.Module):
    """Mamba-based action head: K past (z_v_pooled, z_s) + intent → K future actions.

    Architecture:
      input[t] = concat[z_v_pooled[t], z_s[t], intent_pooled]
      mamba_seq = Mamba(input_seq)               # (B, K, hidden_dim)
      actions = output_proj(mamba_seq)            # (B, K, action_dim)

    Intent tokens are pooled to a single vector and repeated per-step.
    """
    def __init__(self, pool_out_dim: int = 256, state_dim: int = 256,
                 intent_dim: int = 512, action_dim: int = 6,
                 chunk_size: int = 10, mamba_d_state: int = 16,
                 mamba_d_conv: int = 4, mamba_expand: int = 2,
                 use_intent: bool = True):
        super().__init__()
        if not _HAS_MAMBA_HEAD:
            raise ImportError(
                "mamba_ssm not installed. Run: pip install mamba-ssm causal-conv1d"
            )

        self.action_dim = action_dim
        self.chunk_size = chunk_size
        self.intent_dim = intent_dim
        self.use_intent = use_intent and intent_dim > 0

        # Input dim: per-step = pool + state
        # Intent tokens are projected to this same dim and prepended to the
        # K-step sequence (Mamba processes the full (B, N+K, D) sequence).
        per_step_in = pool_out_dim + state_dim
        self.input_dim = per_step_in
        if self.use_intent:
            # Project N intent tokens (B, N, intent_dim) to per_step_in_dim
            self.intent_proj = nn.Linear(intent_dim, per_step_in)

        # Mamba block
        self.mamba = _MambaSSM(
            d_model=self.input_dim,
            d_state=mamba_d_state, d_conv=mamba_d_conv, expand=mamba_expand,
        )
        # Output projection
        self.output_proj = nn.Linear(self.input_dim, action_dim)
        nn.init.normal_(self.output_proj.weight, std=1e-3)
        nn.init.zeros_(self.output_proj.bias)

    def forward(self, z_v_pooled_window: torch.Tensor,
                z_s_window: torch.Tensor,
                intent_emb: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            z_v_pooled_window: (B, K, pool_out_dim) — K past pooled visions
            z_s_window:        (B, K, state_dim)    — K past states
            intent_emb:        (B, N, intent_dim)   — N intent tokens (or None)
        Returns:
            actions: (B, K, action_dim) — K future actions
        """
        B, K = z_v_pooled_window.shape[:2]
        assert K == self.chunk_size, (
            f"Window size {K} doesn't match chunk_size {self.chunk_size}"
        )

        # Per-timestep input: concat[z_v_pooled, z_s]
        per_step_in = torch.cat([z_v_pooled_window, z_s_window], dim=-1)
        # (B, K, per_step_in_dim) where per_step_in_dim = pool_out_dim + state_dim

        # For V4: prepend N intent tokens as context (similar to transformer head).
        # Mamba processes the full (B, K+N, per_step_in_dim) sequence, with
        # intent tokens as context. The output is sliced to (B, K, ...) for
        # the per-step actions.
        if self.use_intent and intent_emb is not None:
            # Project intent tokens to per_step_in_dim
            intent_tokens = self.intent_proj(intent_emb)  # (B, N, per_step_in_dim)
            # Pad per_step_in: needs to match intent_tokens dim. Easiest: project
            # intent to per_step_in dim, then prepend.
            # Actually use the same per_step_in dim for both.
            per_step_in = torch.cat([intent_tokens, per_step_in], dim=1)  # (B, N+K, D)

        # Mamba: (B, N+K, per_step_in_dim) -> (B, N+K, per_step_in_dim)
        out = self.mamba(per_step_in)
        # Slice off the first N tokens (intent context) — we only want per-step actions
        if self.use_intent and intent_emb is not None:
            N = intent_emb.shape[1]
            out = out[:, N:, :]  # (B, K, per_step_in_dim)

        # Output projection: per-timestep action
        actions = self.output_proj(out)  # (B, K, action_dim)
        return actions


# ================================================================
# Diffusion Policy Head (Chi et al. 2023) — 1D Conditional U-Net
# ================================================================

class VisualActionAttention(nn.Module):
    """Action positions query explicit visual tokens, with a residual update."""
    def __init__(self, channels, width=128, heads=4):
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(channels)
        self.query = nn.Linear(channels,width)
        self.output = nn.Linear(width,channels)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, x, kv):
        k,v = kv
        q = self.query(self.norm(x.transpose(1,2)))
        B,T,D = q.shape
        q = q.reshape(B,T,self.heads,D//self.heads).transpose(1,2)
        with _diffusion_attention_backend(q.device):
            context = F.scaled_dot_product_attention(q,k,v,dropout_p=0.)
        context = context.transpose(1,2).reshape(B,T,D)
        return x + self.output(context).transpose(1,2)


class VisualContextProjection(nn.Module):
    """Shared K/V for camera-major patch tokens, reused at all action scales."""
    def __init__(self, token_dim, num_cameras, width=128, heads=4):
        super().__init__()
        if num_cameras < 1 or width < 4 or width % heads or width % 4:
            raise ValueError('Visual attention needs cameras and a width divisible by heads and four')
        self.num_cameras,self.width,self.heads = num_cameras,width,heads
        self.input = nn.Linear(token_dim,width)
        self.camera = nn.Embedding(num_cameras,width)
        self.position = SinusoidalPositionalEncoding(width//2)
        self.norm = nn.LayerNorm(width)
        self.key = nn.Linear(width,width)
        self.value = nn.Linear(width,width)

    def forward(self, tokens):
        if tokens.ndim != 3 or tokens.shape[1] < 1 or tokens.shape[1] % self.num_cameras:
            raise ValueError('Visual context must be [batch, cameras * patches, token_dim]')
        B,N,_ = tokens.shape
        patches = N//self.num_cameras
        side = math.isqrt(patches)
        if side*side != patches:
            raise ValueError('Visual context requires a square patch grid per camera')
        index = torch.arange(patches,device=tokens.device)
        # Explicit 2D position and camera identity; no mean over patches.
        xy = torch.cat([self.position(index//side),self.position(index%side)],dim=-1)
        camera = self.camera(torch.arange(self.num_cameras,device=tokens.device))
        embedding = (camera[:,None]+xy[None]).reshape(1,N,self.width)
        context = self.norm(self.input(tokens)+embedding.to(tokens.dtype))
        def split(x):return x.reshape(B,N,self.heads,self.width//self.heads).transpose(1,2)
        return split(self.key(context)),split(self.value(context))


class DiffusionPolicyUNet1D(nn.Module):
    """1D Conditional U-Net for Diffusion Policy (Chi et al. 2023).

    Architecture:
        Input:  x_t (B, K, action_dim) + cond (B, K, cond_dim) → concat
                → (B, K, action_dim + cond_dim) → permute to (B, C, K)
        Encoder: Conv1dBlock(in, h) → Down → Conv1dBlock(h, 2h) → Down → Conv1dBlock(2h, 4h)
        Bottleneck: Conv1dBlock(4h, 4h)
        Decoder: Upsample + Conv1dBlock(4h + 4h, 2h)
                  + Upsample + Conv1dBlock(2h + 2h, h)
                  + Conv1dBlock(h + h, h)
        Output: Conv1d(h, action_dim)  →  permute back to (B, K, action_dim)

    All conv blocks are FiLM-conditioned on (cond_global, t_emb).
    """
    def __init__(self, action_dim: int, cond_dim: int, time_dim: int = 64,
                 hidden_dim: int = 128, n_groups: int = 8,
                 history_size: int = 1):
        super().__init__()
        self.action_dim = action_dim
        self.cond_dim = cond_dim
        self.time_dim = time_dim
        self.hidden_dim = hidden_dim
        self.history_size = history_size

        self.input_proj = nn.Conv1d(action_dim, hidden_dim,
                                    kernel_size=3, padding=1)

        # Encoder
        self.down1 = _Downsample1d(hidden_dim)
        self.enc1 = _Conv1dBlock(hidden_dim, hidden_dim, cond_dim, time_dim, n_groups)
        self.enc2 = _Conv1dBlock(hidden_dim, hidden_dim * 2, cond_dim, time_dim, n_groups)

        self.down2 = _Downsample1d(hidden_dim * 2)
        self.enc3 = _Conv1dBlock(hidden_dim * 2, hidden_dim * 2, cond_dim, time_dim, n_groups)
        self.enc4 = _Conv1dBlock(hidden_dim * 2, hidden_dim * 4, cond_dim, time_dim, n_groups)

        # Bottleneck
        self.bottleneck = _Conv1dBlock(hidden_dim * 4, hidden_dim * 4,
                                        cond_dim, time_dim, n_groups)

        # Decoder with skip connections
        self.up2 = _Upsample1d(hidden_dim * 4)
        self.dec2 = _Conv1dBlock(hidden_dim * 4 + hidden_dim * 2,
                                hidden_dim * 2, cond_dim, time_dim, n_groups)

        self.up1 = _Upsample1d(hidden_dim * 2)
        self.dec1 = _Conv1dBlock(hidden_dim * 2 + hidden_dim,
                                hidden_dim, cond_dim, time_dim, n_groups)

        self.dec0 = _Conv1dBlock(hidden_dim + hidden_dim,
                                hidden_dim, cond_dim, time_dim, n_groups)

        self.output_proj = nn.Conv1d(hidden_dim, action_dim, kernel_size=1)
        nn.init.zeros_(self.output_proj.weight)
        nn.init.zeros_(self.output_proj.bias)

        # Construct after the shared U-Net layers so identical seeds initialize
        # those layers identically in plain and history ablations.
        if history_size > 1:
            history_width = hidden_dim * 4
            self.history_projection = nn.Sequential(
                nn.LayerNorm(cond_dim), nn.Linear(cond_dim, history_width))
            self.history_position = nn.Embedding(history_size, history_width)
            self.history_attention = nn.MultiheadAttention(
                history_width, 4, batch_first=True)

    def configure_visual_attention(self,pool_dim,token_dim):
        self.visual_pool_dim,self.visual_token_dim = pool_dim,token_dim
        width = self.bottleneck.block[0].out_channels
        self.visual_projection = nn.Linear(token_dim,width)
        self.visual_attention = nn.MultiheadAttention(width,4,batch_first=True)
        self.visual_output = nn.Linear(width,width)
        nn.init.zeros_(self.visual_output.weight)
        nn.init.zeros_(self.visual_output.bias)

    def configure_visual_context(self,token_dim,num_cameras,width=128):
        self.visual_context_projection = VisualContextProjection(token_dim,num_cameras,width)
        self.visual_context_blocks = nn.ModuleDict({
            'bottleneck':VisualActionAttention(self.hidden_dim*4,width),
            'decoder':VisualActionAttention(self.hidden_dim,width),
            'output':VisualActionAttention(self.hidden_dim,width),
        })

    def prepare_visual_context(self,tokens):
        if tokens is None:
            raise ValueError('This head requires explicit visual patch context')
        return self.visual_context_projection(tokens)

    def forward(self, x_t: torch.Tensor, cond: torch.Tensor,
                t_emb: torch.Tensor, visual_context=None, visual_kv=None) -> torch.Tensor:
        """U-Net forward.

        Args:
            x_t:  (B, K, action_dim) — noisy action sequence
            cond: (B, 1, cond_dim) — single per-timestep condition (broadcast across K)
            t_emb: (B, time_dim) — time embedding
        Returns:
            (B, K, action_dim) — predicted noise
        """
        B, K, _ = x_t.shape
        if hasattr(self,'visual_context_projection') and visual_kv is None:
            visual_kv = self.prepare_visual_context(visual_context)
        if visual_kv is not None and visual_kv[0].shape[0] != B:
            raise ValueError('Visual context and action batches must match')

        # FiLM uses the current observation; attention below reads every
        # ordered history token when this is the full-history variant.
        if cond.ndim == 3:
            assert cond.shape[1] == self.history_size, (
                f"expected {self.history_size} history steps, got {cond.shape}")
            cond_global = cond[:, -1]
        else:
            cond_global = cond  # (B, cond_dim)

        # x = torch.cat([x_t, cond], dim=-1)              # (B, K, action+cond)
        x = x_t.permute(0, 2, 1)                          # (B, C, K)
        # print(f"DiffusionPolicyUNet1D: input x shape: {x.shape}, cond shape: {cond.shape}, t_emb shape: {t_emb.shape}")
        x = self.input_proj(x)                          # (B, hidden, K)
        # print(f"DiffusionPolicyUNet1D: projected x shape: {x.shape}")

        skip0 = x

        x = self.down1(x)
        # print("after down1", x.shape)
        x = self.enc1(x, cond_global, t_emb)
        skip1 = x

        x = self.enc2(x, cond_global, t_emb)

        x = self.down2(x)
        # print("after down2", x.shape)
        x = self.enc3(x, cond_global, t_emb)
        skip2 = x

        x = self.enc4(x, cond_global, t_emb)

        x = self.bottleneck(x, cond_global, t_emb)
        if visual_kv is not None:
            x = self.visual_context_blocks['bottleneck'](x,visual_kv)
        if hasattr(self, "history_attention"):
            positions = torch.arange(self.history_size, device=cond.device)
            history = self.history_projection(cond)
            history = history + self.history_position(positions).unsqueeze(0)
            with _diffusion_attention_backend(x.device):
                context, _ = self.history_attention(
                    x.transpose(1, 2), history, history, need_weights=False)
            x = x + context.transpose(1, 2)
        if hasattr(self,"visual_attention"):
            tokens = cond_global[:,:self.visual_pool_dim].reshape(B,-1,self.visual_token_dim)
            tokens = self.visual_projection(tokens)
            q = x.transpose(1,2)
            with _diffusion_attention_backend(q.device):
                context,_ = self.visual_attention(q,tokens,tokens,need_weights=False)
            x = x + self.visual_output(context).transpose(1,2)

        x = self.up2(x, target_len=skip2.shape[-1])
        x = torch.cat([x, skip2], dim=1)
        x = self.dec2(x, cond_global, t_emb)

        x = self.up1(x, target_len=skip1.shape[-1])
        x = torch.cat([x, skip1], dim=1)
        x = self.dec1(x, cond_global, t_emb)
        if visual_kv is not None:
            x = self.visual_context_blocks['decoder'](x,visual_kv)

        if x.shape[-1] != skip0.shape[-1]:
            x = nn.functional.interpolate(x, size=skip0.shape[-1], mode="linear")
        x = torch.cat([x, skip0], dim=1)
        x = self.dec0(x, cond_global, t_emb)
        if visual_kv is not None:
            x = self.visual_context_blocks['output'](x,visual_kv)

        x = self.output_proj(x)
        x = x.permute(0, 2, 1)
        return x


class _Conv1dBlock(nn.Module):
    """Conv1d + GroupNorm + SiLU with FiLM conditioning."""
    def __init__(self, in_channels, out_channels, cond_dim, time_dim, n_groups=8):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(n_groups, out_channels),
            nn.SiLU(),
        )
        # FiLM: scale and shift from (cond + time)
        film_dim = cond_dim + time_dim
        self.film = nn.Sequential(
            nn.SiLU(),
            nn.Linear(film_dim, out_channels * 2),
        )
        # Zero-init FiLM last layer so FiLM is initially identity (h * 1 + 0 = h).
        # This is critical for stable training — random FiLM can amplify numerical
        # errors in BF16 and cause NaN explosions in the U-Net.
        nn.init.zeros_(self.film[-1].weight)
        nn.init.zeros_(self.film[-1].bias)

    def forward(self, x, cond_global, t_emb):
        h = self.block(x)
        # FiLM conditioning
        film_input = torch.cat([cond_global, t_emb], dim=-1)  # (B, cond+time)
        film_params = self.film(film_input).unsqueeze(-1)      # (B, 2*C, 1)
        scale, shift = film_params.chunk(2, dim=1)
        h = h * (1 + scale) + shift
        return h


class _Downsample1d(nn.Module):
    """Average pooling downsample by 2."""
    def __init__(self, dim):
        super().__init__()
        self.pool = nn.AvgPool1d(kernel_size=2, stride=2)

    def forward(self, x):
        return self.pool(x)


class _Upsample1d(nn.Module):
    """Nearest neighbor upsample to target length."""
    def __init__(self, dim):
        super().__init__()

    def forward(self, x, target_len):
        return nn.functional.interpolate(x, size=target_len, mode="nearest")


class DiffusionPolicyHead(nn.Module):
    """Diffusion Policy head (Chi et al. 2023) with 1D Conditional U-Net.

    Conditioned on intent tokens (pooled) + z_v_pooled + z_s.
    No text conditioning.

    Args:
        cond_dim:          per-step condition dim (z_v + z_s + intent)
        action_dim:        output dim (default 6)
        hidden_dim:        U-Net base channels (default 128)
        num_inference_steps: DDIM denoising steps (default 10)
        time_dim:          sinusoidal time embedding dim (default 64)
        chunk_size:        K — number of past steps / future actions
    """
    def __init__(self, cond_dim: int = 768, action_dim: int = 7,
                 hidden_dim: int = 128, num_inference_steps: int = 10,
                 time_dim: int = 64, chunk_size: int = 10,
                 num_train_timesteps: int = None, loss_repeats: int = 1,
                 clip_denoised: bool = False, history_size: int = 1):
        super().__init__()
        self.action_dim = action_dim
        self.num_inference_steps = num_inference_steps
        self.num_train_timesteps = num_train_timesteps or num_inference_steps
        self.loss_repeats = loss_repeats
        self.clip_denoised = clip_denoised
        self.time_dim = time_dim
        self.chunk_size = chunk_size
        self.cond_dim = cond_dim
        self.history_size = history_size

        # Sinusoidal time embedding
        self.time_emb = nn.Sequential(
            SinusoidalPositionalEncoding(time_dim),
            nn.Linear(time_dim, time_dim * 2),
            nn.SiLU(),
            nn.Linear(time_dim * 2, time_dim),
        )

        # DDPM noise schedule (cosine)
        T_steps = self.num_train_timesteps
        s = 0.008
        t_vals = torch.arange(T_steps + 1, dtype=torch.float64)
        theta = torch.tensor(math.pi / 2, dtype=torch.float64) * (
            t_vals / T_steps + s) / (1 + s)
        alpha_bar = torch.cos(theta).pow(2)
        # Index 0 is clean. Keep the terminal signal positive so epsilon-to-x0
        # inversion remains finite; an exactly zero cosine endpoint is singular.
        alpha_bar = (alpha_bar / alpha_bar[0]).clamp(min=1e-4, max=1.0)
        sigma = torch.sqrt(1 - alpha_bar)
        self.register_buffer("alpha_bar", alpha_bar.float())
        self.register_buffer("sigma", sigma.float())

        # The U-Net noise predictor
        self.unet = DiffusionPolicyUNet1D(
            action_dim=action_dim,
            cond_dim=cond_dim,
            time_dim=time_dim,
            hidden_dim=hidden_dim,
            history_size=history_size,
        )

    def _build_per_step_cond(self, z_v_pooled_window: torch.Tensor,
                              z_s_window: torch.Tensor,
                              intent_emb: torch.Tensor = None) -> torch.Tensor:
        """Build condition (B, 1, cond_dim).

        Condition = concat[mean(z_v_pooled), z_s_last, intent_pooled].
        This is a single per-timestep condition (not per-step). The U-Net
        uses FiLM to broadcast this across all K action steps.
        Intent tokens are pooled to a single vector.
        """
        if self.history_size > 1:
            if intent_emb is not None:
                raise ValueError("Full-history conditioning does not accept legacy intent tokens")
            if z_v_pooled_window.shape[1] != self.history_size or z_s_window.shape[1] != self.history_size:
                raise ValueError("Full-history conditioning requires every visual and state step")
            return torch.cat((z_v_pooled_window, z_s_window), dim=-1)

        parts = []

        # Mean-pool z_v_pooled across the K window to get a single per-step vector
        if z_v_pooled_window is not None:
            z_v_pooled_mean = z_v_pooled_window.mean(dim=1, keepdim=True)  # (B, 1, pool_out_dim)
            parts.append(z_v_pooled_mean)

        # Take the last state (current time)
        if z_s_window is not None:
            z_s_last = z_s_window[:, -1:, :]  # (B, 1, state_dim)
            parts.append(z_s_last)

        # Intent tokens pooled to a single vector
        if intent_emb is not None:
            if intent_emb.ndim == 3:
                intent_stacked = intent_emb.reshape(intent_emb.shape[0], -1)  # (B, intent_dim * N)
            else:
                intent_stacked = intent_emb
            intent_pooled = intent_stacked.unsqueeze(1)  # (B, 1, intent_dim * N)
            parts.append(intent_pooled)

        cond = torch.cat(parts, dim=-1)  # (B, 1, cond_dim)
        return cond

    def forward(self, z_v_pooled_window: torch.Tensor,
                z_s_window: torch.Tensor,
                intent_emb: torch.Tensor = None) -> torch.Tensor:
        """Build per-step condition. Returns cond for loss/sample."""
        return self._build_per_step_cond(
            z_v_pooled_window, z_s_window, intent_emb,
        )

    def predict_noise(self, x_t: torch.Tensor, t: torch.Tensor,
                      cond: torch.Tensor, visual_context=None, visual_kv=None) -> torch.Tensor:
        """Predict noise given noisy actions and timestep.

        Args:
            x_t:  (B, K, action_dim) — noisy action sequence
            t:    (B,) — timestep per sample
            cond: (B, K, cond_dim) — per-step condition (preserved for FiLM)
        """
        t_emb = self.time_emb(t.float() / self.num_train_timesteps)  # (B, time_dim)
        if visual_context is not None or visual_kv is not None:
            return self.unet(x_t, cond, t_emb,visual_context=visual_context,visual_kv=visual_kv)
        return self.unet(x_t, cond, t_emb)

    def loss(self, actions_target: torch.Tensor,
             cond: torch.Tensor,
             dim_weights: Optional[torch.Tensor] = None,
             sample_mask: Optional[torch.Tensor] = None, visual_context=None) -> torch.Tensor:
        """DDPM noise-prediction training loss.

        Args:
            actions_target: (B, K, action_dim)
            cond: (B, K, cond_dim)
            dim_weights: (action_dim,) optional per-dimension loss weights.
                         Defaults to equal weights, including gripper.
        """
        actions_target, cond, index = _valid_loss_samples(actions_target, cond, sample_mask)
        visual_kwargs = {}
        if visual_context is not None:
            if index is not None:visual_context = visual_context.index_select(0, index.to(visual_context.device))
            # Identical context across noise draws: project once, then repeat
            # K/V without detaching so every draw still trains the visual path.
            visual_kwargs = {'visual_kv':tuple(value.repeat(self.loss_repeats,1,1,1)
                for value in self.unet.prepare_visual_context(visual_context))}
        actions_target = actions_target.repeat(self.loss_repeats,1,1)
        cond = cond.repeat(self.loss_repeats,1,1)
        B, K = actions_target.shape[:2]
        device = actions_target.device

        # Train only noisy timesteps. Legacy checkpoints have a zero-signal
        # terminal buffer: exclude that singular endpoint when resuming them.
        last = self._schedule_bounds()[0]
        t_indices = torch.randint(1, last + 1, (B,), device=device)
        alpha_bar_t = self.alpha_bar[t_indices][:, None, None]
        sigma_t = self.sigma[t_indices][:, None, None]

        noise = torch.randn_like(actions_target, dtype=torch.float32)
        x_t = alpha_bar_t.sqrt() * actions_target.float() + sigma_t * noise

        predicted_noise = self.predict_noise(x_t, t_indices, cond,**visual_kwargs)
        err = (predicted_noise.float() - noise.float()) ** 2  # (B, K, D)
        if dim_weights is not None:
            err = err * dim_weights.unsqueeze(0).unsqueeze(0)  # broadcast
        return err.mean()

    def _load_from_state_dict(self,state_dict,prefix,*args,**kwargs):
        # Preserve old checkpoints exactly, including their time normalization.
        key = prefix+'alpha_bar'
        if key in state_dict:
            n = len(state_dict[key])-1
            self.num_train_timesteps = n
            if self.alpha_bar.shape != state_dict[key].shape:
                self.alpha_bar = self.alpha_bar.new_empty(n+1)
                self.sigma = self.sigma.new_empty(n+1)
        return super()._load_from_state_dict(state_dict,prefix,*args,**kwargs)

    def _schedule_bounds(self):
        """(last noisy, first clean-ish) schedule indices, read from the buffer
        once rather than with two CUDA syncs per loss/sample call. Recomputed
        whenever alpha_bar is replaced (load, .to) or modified in place."""
        alpha = self.alpha_bar
        cache = self.__dict__.get('_bounds_cache')
        if alpha.is_inference() or cache is None or cache[0] is not alpha or cache[1] != alpha._version:
            bounds = (int(torch.where(alpha > 1e-8)[0][-1]), 1 if float(alpha[0]) == 1.0 else 0)
            if alpha.is_inference():
                return bounds
            # Holding alpha keeps its identity from being reused by a new buffer.
            cache = self.__dict__['_bounds_cache'] = (alpha, alpha._version, bounds)
        return cache[2]

    def sampling_timesteps(self, num_steps=None):
        """Cover the full usable noise schedule, regardless of action horizon.

        Old checkpoints retain their original buffers. Their zero-signal cosine
        endpoint cannot be inverted: use the largest finite timestep and retain
        their slightly noisy index 0 as the last denoising timestep.
        """
        last, first = self._schedule_bounds()
        available = last - first + 1
        steps = self.num_inference_steps if num_steps is None else num_steps
        if not isinstance(steps, int) or not 1 <= steps <= available:
            raise ValueError(f"num_steps must be an integer in [1, {available}]")
        return torch.linspace(last, first, steps, device=self.alpha_bar.device).round().long()

    @torch.no_grad()
    def sample(self, cond: torch.Tensor, num_steps: int = None, visual_context=None) -> torch.Tensor:
        """DDIM (eta=0); fewer steps subsample the full training noise grid."""
        timesteps = self.sampling_timesteps(num_steps)
        B, K, D = cond.shape[0], self.chunk_size, self.action_dim
        x = torch.randn(B, K, D, device=cond.device, dtype=torch.float32)
        # Static visual K/V are projected once, not once per denoising step.
        with torch.autocast(device_type=cond.device.type,enabled=False):
            visual_kwargs = ({'visual_kv':self.unet.prepare_visual_context(visual_context.float())}
                             if visual_context is not None else {})
        # Index the schedule with host ints: a CUDA 0-d index reads it back
        # (one sync) at every lookup.
        steps = timesteps.tolist()
        for j, index in enumerate(timesteps):
            t = index.expand(B)
            # Epsilon errors are amplified by 1/sqrt(alpha). Keep the
            # denoiser in FP32 even when conditioning was encoded under AMP.
            with torch.autocast(device_type=cond.device.type, enabled=False):
                eps = self.predict_noise(x, t, cond.float(),**visual_kwargs).float()
            alpha = self.alpha_bar[steps[j]].float()
            previous = (self.alpha_bar[steps[j + 1]].float()
                        if j + 1 < len(steps) else alpha.new_ones(()))
            x0 = (x - self.sigma[steps[j]].float() * eps) / alpha.sqrt()
            if self.clip_denoised:
                x0 = x0.clamp(-1.,1.)
                if self.action_dim>=7:
                    x0[...,6] = x0[...,6].clamp(0.,1.)
                # Clipping changes the clean estimate. Reconstruct its matching
                # noise so x_t = sqrt(alpha_t)*x0 + sigma_t*eps still holds.
                eps = (x-alpha.sqrt()*x0)/self.sigma[steps[j]].float().clamp_min(1e-12)
            x = previous.sqrt() * x0 + (1.0 - previous).sqrt() * eps
        return x


class FlowMatchingPolicyHead(nn.Module):
    """Flow Matching policy head (Lipman et al. 2023).

    Conditioned on intent tokens (pooled) + z_v_pooled + z_s, predicting a
    continuous action trajectory. The network predicts the velocity field
    v(x_t, t) of a linear ODE that transports noise (t=1) to data (t=0).

    Loss: MSE between predicted velocity and true velocity (noise - target).
    Sampling: Euler ODE integration with optional Heun correction.

    Args:
        cond_dim:          per-step condition dim (z_v + z_s + intent)
        action_dim:        output dim (default 7)
        hidden_dim:        U-Net base channels (default 128)
        num_inference_steps: Euler/Heun integration steps (default 10)
        time_dim:          sinusoidal time embedding dim (default 64)
        chunk_size:        K — number of future actions per chunk
        solver:            "euler" or "heun" ODE solver (default "euler")
        sigma_min:         residual noise at the data endpoint (default 0.0)
        loss_repeats:      independent time/noise draws per action chunk
        clip_denoised:     clip terminal actions to their normalized bounds
        history_size:      ordered observation window (1 uses mean conditioning)

    Note: Reuses the same 1D U-Net architecture as DiffusionPolicyHead. The
    difference is only the training target (velocity vs. noise) and the
    sampling procedure (ODE integration vs. DDIM denoising).
    """
    def __init__(self, cond_dim: int = 768, action_dim: int = 7,
                 hidden_dim: int = 128, num_inference_steps: int = 10,
                 time_dim: int = 64, chunk_size: int = 10,
                 solver: str = "euler", sigma_min: float = 0.0,
                 loss_repeats: int = 1, clip_denoised: bool = False,
                 history_size: int = 1):
        super().__init__()
        if solver not in ("euler", "heun"):
            raise ValueError(f"solver must be 'euler' or 'heun' (got {solver!r})")
        for name, value in (("num_inference_steps", num_inference_steps),
                            ("loss_repeats", loss_repeats), ("history_size", history_size)):
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not math.isfinite(sigma_min) or not 0 <= sigma_min < 1:
            raise ValueError("sigma_min must be finite and in [0, 1)")
        self.loss_repeats = loss_repeats
        self.clip_denoised = clip_denoised
        self.history_size = history_size
        self.action_dim = action_dim
        self.num_inference_steps = num_inference_steps
        self.time_dim = time_dim
        self.chunk_size = chunk_size
        self.cond_dim = cond_dim
        self.solver = solver
        self.sigma_min = sigma_min

        # Sinusoidal time embedding (continuous t in [0, 1])
        self.time_emb = nn.Sequential(
            SinusoidalPositionalEncoding(time_dim),
            nn.Linear(time_dim, time_dim * 2),
            nn.SiLU(),
            nn.Linear(time_dim * 2, time_dim),
        )

        # Reuse the same 1D U-Net architecture as DiffusionPolicyHead.
        # The U-Net predicts a tensor of shape (B, K, action_dim); we
        # interpret it as the velocity field v(x_t, t) at the current point.
        self.unet = DiffusionPolicyUNet1D(
            action_dim=action_dim,
            cond_dim=cond_dim,
            time_dim=time_dim,
            hidden_dim=hidden_dim,
            history_size=history_size,
        )

    # Keep observation ordering and legacy intent flattening identical to DDPM.
    _build_per_step_cond = DiffusionPolicyHead._build_per_step_cond
    forward = DiffusionPolicyHead.forward

    def predict_velocity(self, x_t: torch.Tensor, t: torch.Tensor,
                          cond: torch.Tensor, visual_context=None, visual_kv=None) -> torch.Tensor:
        """Predict the velocity field v(x_t, t).

        Args:
            x_t:  (B, K, action_dim) — current point along the ODE trajectory
            t:    (B,) — continuous time in [0, 1]; 0=data, 1=noise
            cond: (B, 1, cond_dim) — per-step condition (broadcast across K)
        """
        t_emb = self.time_emb(t.float())  # (B, time_dim)
        if visual_context is not None or visual_kv is not None:
            return self.unet(x_t, cond, t_emb,visual_context=visual_context,visual_kv=visual_kv)
        return self.unet(x_t, cond, t_emb)

    def loss(self, actions_target: torch.Tensor,
             cond: torch.Tensor,
             dim_weights: Optional[torch.Tensor] = None,
             sample_mask: Optional[torch.Tensor] = None, visual_context=None) -> torch.Tensor:
        """Flow-matching velocity-prediction training loss.

        For each sample:
          - Sample t ~ Uniform[0, 1].
          - Sample noise eps ~ N(0, I).
          - Interpolated point: x_t = (1 - t) * actions_target + (sigma_min + (1 - sigma_min) * t) * eps.
          - Target velocity: v_target = (1 - sigma_min) * eps - actions_target.
          - Predicted velocity: v_pred = predict_velocity(x_t, t, cond).
          - Loss = MSE(v_pred, v_target).

        This is the standard conditional flow matching (CFM) loss from
        Lipman et al. 2023, with a linear interpolant.

        Args:
            actions_target: (B, K, action_dim)
            cond: (B, K, cond_dim)
            dim_weights: (action_dim,) optional per-dimension loss weights.
        """
        actions_target, cond, index = _valid_loss_samples(actions_target, cond, sample_mask)
        visual_kwargs = {}
        if visual_context is not None:
            if index is not None:
                visual_context = visual_context.index_select(0, index.to(visual_context.device))
            # Project once; every independent noise draw still trains this path.
            visual_kwargs = {'visual_kv': tuple(value.repeat(self.loss_repeats, 1, 1, 1)
                for value in self.unet.prepare_visual_context(visual_context))}
        actions_target = actions_target.repeat(self.loss_repeats, 1, 1)
        cond = cond.repeat(self.loss_repeats, 1, 1)
        B = actions_target.shape[0]
        device = actions_target.device

        # Sample t in (0, 1) per sample (continuous-time formulation).
        # Avoid both endpoints during training, preserving the original time grid.
        t = torch.rand(B, device=device, dtype=torch.float32) * (1 - 1e-3) + 5e-4
        # Broadcast to (B, 1, 1) for per-step multiplication.
        t_b = t[:, None, None]

        noise = torch.randn_like(actions_target, dtype=torch.float32)
        # Noise at t=1, data plus optional residual noise at t=0.
        x_t = (1.0 - t_b) * actions_target.float() + (self.sigma_min + (1.0 - self.sigma_min) * t_b) * noise
        # Derivative of the interpolant with respect to increasing t.
        v_target = (1.0 - self.sigma_min) * noise - actions_target.float()

        v_pred = self.predict_velocity(x_t, t, cond, **visual_kwargs)
        err = (v_pred.float() - v_target) ** 2  # (B, K, D)
        if dim_weights is not None:
            err = err * dim_weights.unsqueeze(0).unsqueeze(0)
        return err.mean()

    @torch.no_grad()
    def sample(self, cond: torch.Tensor, num_steps: int = None, visual_context=None) -> torch.Tensor:
        """ODE integration from noise (t=1) to data (t=0).

        Supports two solvers:
          - "euler": explicit Euler steps (1 forward pass per step).
          - "heun":  Euler + 1 corrective step using the trapezoidal rule
                     (2 forward passes per step, more accurate).
        """
        if num_steps is None:
            num_steps = self.num_inference_steps
        if not isinstance(num_steps, int) or isinstance(num_steps, bool) or num_steps < 1:
            raise ValueError("num_steps must be a positive integer")
        B, K, D = cond.shape[0], self.chunk_size, self.action_dim
        device = cond.device

        # Start from noise (t = 1).
        x = torch.randn(B, K, D, device=device, dtype=torch.float32)
        # Timesteps from t=1 down to t=0, uniformly spaced (inclusive endpoints).
        timesteps = torch.linspace(1.0, 0.0, num_steps + 1, device=device)
        with torch.autocast(device_type=device.type, enabled=False):
            visual_kwargs = ({'visual_kv': self.unet.prepare_visual_context(visual_context.float())}
                             if visual_context is not None else {})

        for i in range(num_steps):
            t_cur = timesteps[i]
            t_next = timesteps[i + 1]
            dt = t_next - t_cur  # negative (we go from t=1 to t=0)

            t_cur_batch = t_cur.expand(B)
            with torch.autocast(device_type=device.type, enabled=False):
                v_cur = self.predict_velocity(x, t_cur_batch, cond.float(), **visual_kwargs).float()

            if self.solver == "euler":
                # x_{t+dt} = x_t + v * dt
                x = x + v_cur * dt
            else:  # "heun"
                # Predictor: Euler step.
                x_euler = x + v_cur * dt
                # Corrector: re-evaluate velocity at predicted point, average.
                t_next_batch = t_next.expand(B)
                with torch.autocast(device_type=device.type, enabled=False):
                    v_next = self.predict_velocity(x_euler, t_next_batch, cond.float(), **visual_kwargs).float()
                x = x + 0.5 * (v_cur + v_next) * dt

        if self.clip_denoised:
            # Clip only the terminal action; intermediate ODE states include noise.
            x = x.clamp(-1., 1.)
            if self.action_dim >= 7:
                x[..., 6] = x[..., 6].clamp(0., 1.)
        return x


# ================================================================
# Sinusoidal time embedding
# ================================================================

class SinusoidalPositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for timesteps.

    Input: t of any shape, e.g. (B, K) or (B, 1, 1)
    Output: same shape with last dim = time_dim
    """
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        device = t.device
        half_dim = self.dim // 2
        if half_dim < 1:
            half_dim = 1
        exponent = torch.arange(half_dim, device=device, dtype=t.dtype)
        exponent = exponent * (-torch.log(torch.tensor(10000.0)) / max(half_dim - 1, 1))
        freqs = torch.exp(exponent)
        original_shape = t.shape
        t_flat = t.reshape(-1)
        angles = t_flat.unsqueeze(-1) * freqs.unsqueeze(0)
        emb = torch.cat([angles.sin(), angles.cos()], dim=-1)
        out_shape = original_shape + (self.dim,)
        return emb.reshape(out_shape)
