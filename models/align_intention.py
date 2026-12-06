#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ALIGN v3/v4: Intention estimation model with Mamba + optional intent tokens + memory bank.

V3 (default): Mamba recurrence + head → K future actions
V4 (opt-in):  Intent tokens + Perceptual-Cognitive Memory Bank

Per timestep t:
  frames(t) (B, [V,] H, W, 3)     robot_state(t) (B, 7)
    ↓ VisionEncoder                ↓ StateEncoder
  z_v_patches (B, [V,] P, D)        z_s (B, state_dim)
    ↓                                ↓
    └─ VisionPatchEncoder ──────────┘
       SE compress + state modulate
              ↓
       z_v_mod (B, VP, comp_dim) → flatten → mamba_in (B, VP*comp_dim + state_dim)
              ↓
          Mamba (recurrent)
              ↓
          h(t) (B, mamba_output_dim)

V4: [z0..zT, INTENT_1..INTENT_N] → Mamba → intent_emb (B, N, intent_dim)
    + PerceptualCognitiveMemoryModule for retrieval + gate fusion
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import re
import math
from typing import Optional, Tuple, List

from models.align_model import VisionEncoder, RobotStateEncoder
from models.intention_encoder import IntentionEncoder
from models.intention_head import (
    IntentionTransformerHead, MambaActionHead, DiffusionPolicyHead,
    FlowMatchingPolicyHead,
)
from models.memory_bank import PerceptualCognitiveMemoryModule, EpisodicMemoryModule


class TaskWordEncoder(nn.Module):
    """Small trainable instruction encoder for the explicit-goal ablation."""

    def __init__(self, vocabulary: List[str], dim: int):
        super().__init__()
        self.word_to_id = {word: index + 2 for index, word in enumerate(vocabulary)}
        self.embedding = nn.Embedding(len(vocabulary) + 2, dim, padding_idx=0)

    def forward(self, texts: List[str]) -> torch.Tensor:
        rows = [torch.tensor([self.word_to_id.get(word, 1) for word in re.findall(r"[a-z0-9]+", text.lower())] or [1],
                             device=self.embedding.weight.device) for text in texts]
        padded = nn.utils.rnn.pad_sequence(rows, batch_first=True)
        valid = padded.ne(0)
        return (self.embedding(padded) * valid.unsqueeze(-1)).sum(1) / valid.sum(1, keepdim=True)


class ALIGNIntentionModel(nn.Module):
    """ALIGN v3/v4 intention model with Mamba.

    V3 (default): Mamba + head → K future actions
    V4 (opt-in):  Intent tokens + Perceptual-Cognitive Memory Bank

    Head construction is deferred to the first forward pass so that
    pool_out_dim (which depends on the actual DINOv2 patch count) is
    known before building the head.
    """
    def __init__(
        self,
        state_dim: int = 256,
        mamba_output_dim: int = 512,
        action_dim: int = 6,
        chunk_size: int = 10,
        history_size: int = 1,
        num_cameras: int = 1,
        use_patch_tokens: bool = True,
        mamba_d_state: int = 16,
        mamba_d_conv: int = 4,
        mamba_expand: int = 2,
        head_type: str = "diffusion",
        head_history_mode: str = "mean",
        task_context_bag_text: bool = False,
        task_context_strip_tokens: bool = False,
        task_context_dropout: float = 0.,
        action_backbone: str = "unet",
        transformer_layers: int = 4,
        transformer_heads: int = 8,
        head_d_model: int = 384,
        head_nhead: int = 4,
        head_num_layers: int = 2,
        head_dim_ff: int = 1024,
        use_text: bool = False,
        text_dim: int = 256,
        text_encoder_type: str = "clip",
        text_vocab: Optional[List[str]] = None,
        text_model_name: str = "distilbert/distilbert-base-uncased",
        text_model_revision: str = "main",
        text_max_length: int = 128,
        compressed_dim: int = 16,
        raw_dim: int = None,
        vision_backbone: str = "dinov2_vitb14",
        # V4 args
        use_intent_tokens: bool = False,
        num_intent_tokens: int = 2,
        intent_dim: int = 512,
        use_memory_bank: bool = False,
        memory_bank_len: int = 16,
        memory_mode: str = "episodic",
        memory_detach_writes: bool = True,
        memory_write_fused: bool = False,
        memory_patch_retrieval: bool = False,
        memory_context_only: bool = False,
        memory_patch_temporal: bool = False,
        memory_value_preserving: bool = False,
        memory_pre_state_visual: bool = False,
        memory_field_masks: bool = False,
        memory_perceptual_recency: float = 0.,
        memory_temporal_cognitive: bool = True,
        memory_consolidation_key: str = "perceptual",
        memory_merge_timestamp: str = "latest",
        flow_inference_steps: int = 10,
        flow_solver: str = "euler",
        flow_loss_repeats: int = 1,
        flow_clip_sample: bool = False,
        flow_sigma_min: float = 0.0,
        diffusion_train_steps: int = 100,
        diffusion_loss_repeats: int = 4,
        visual_token_attention: bool = False,
        visual_context_mode: str = "none",
        memory_retrieval_depth: int = 1,
        memory_intent_query: bool = False,
        diffusion_clip_sample: bool = True,
        intent_future_weight: float = 0.,
        intent_future_horizons=(16,64),
        intent_future_hidden_dim: int = 256,
        task_context_checkpoint: str = None,
        task_context_tokens: int = None,
        task_context_config: dict = None,
        task_context_trainable: bool = False,
        task_context_summary_trainable: bool = False,
        task_context_initialization: str = "pretrained",
        task_context_fusion: str = "additive",
        task_context_fusion_dim: int = 128,
        policy_temporal_mamba: bool = False,
        policy_temporal_width: int = 128,
        policy_temporal_layers: int = 1,
        policy_temporal_input: str = "observer_summary",
        policy_temporal_recurrence: str = "mamba",
        policy_temporal_time: bool = True,
        task_context_source: str = "student",
        transformer_two_block_loop: bool = False,
    ):
        super().__init__()
        self.state_dim = state_dim
        self.mamba_output_dim = mamba_output_dim
        self.action_dim = action_dim
        self.chunk_size = chunk_size
        self.history_size = history_size
        self.num_cameras = num_cameras
        self.use_patch_tokens = use_patch_tokens
        self.use_text = use_text
        self.text_dim = text_dim
        self.text_encoder_type = text_encoder_type
        self.compressed_dim = compressed_dim
        from models.vision_config import feature_width
        raw_dim = feature_width(vision_backbone, raw_dim)
        self.raw_dim = raw_dim
        self.vision_backbone = vision_backbone
        # V4 flags
        self.use_intent_tokens = use_intent_tokens
        if use_intent_tokens and mamba_output_dim <= 0:
            raise ValueError("Intent tokens require the Mamba history encoder")
        self.num_intent_tokens = num_intent_tokens
        self.intent_dim = intent_dim
        if intent_future_weight < 0 or not math.isfinite(intent_future_weight):
            raise ValueError('Future prediction weight must be finite and nonnegative')
        if intent_future_weight and (not use_intent_tokens or mamba_output_dim<=0):
            raise ValueError('Future prediction requires an active intention encoder')
        self.intent_future_weight = intent_future_weight
        if task_context_fusion not in ('additive', 'gated_residual', 'film', 'cross_attention', 'aci'):
            raise ValueError('Unknown task context fusion mode')
        if not isinstance(task_context_fusion_dim, int) or isinstance(task_context_fusion_dim, bool) or task_context_fusion_dim < 1:
            raise ValueError('Task context fusion width must be a positive integer')
        if task_context_fusion in ('cross_attention', 'aci') and task_context_fusion_dim % 4:
            raise ValueError('Cross-attention task context fusion width must be divisible by 4')
        if task_context_fusion != 'additive' and not (task_context_checkpoint or task_context_config):
            raise ValueError('Task context fusion requires a task context checkpoint or config')
        if task_context_tokens is not None:
            if not isinstance(task_context_tokens,int) or isinstance(task_context_tokens,bool) or task_context_tokens<1:
                raise ValueError("Task-token count must be a positive integer")
            if not (task_context_checkpoint or task_context_config):
                raise ValueError("Task-token count requires a task-context observer")
        if task_context_fusion == 'aci' and (history_size != 1 or head_history_mode != 'mean'
                or visual_token_attention or visual_context_mode != 'none'):
            raise ValueError('ACI requires history_size=1, mean head history, and no additional visual-attention mode')
        self.task_context_fusion = task_context_fusion
        self.task_context_fusion_dim = task_context_fusion_dim
        if task_context_source not in ('student', 'teacher'):
            raise ValueError('Unknown task context source')
        if task_context_source == 'teacher' and not (task_context_checkpoint or task_context_config):
            raise ValueError('Teacher conditioning requires a context observer')
        self.task_context_source = task_context_source
        self.task_context_bag_text = task_context_bag_text
        if task_context_bag_text and (not use_text or text_encoder_type != 'bag' or task_context_source != 'student' or task_context_trainable):
            raise ValueError('Bag context requires bag text, student source, and no student fine-tuning')
        self.task_context_strip_tokens = bool(task_context_strip_tokens)
        if self.task_context_strip_tokens and (task_context_bag_text or task_context_source != 'student'
                or task_context_trainable or task_context_initialization != 'pretrained'
                or task_context_fusion != 'aci'
                or not (task_context_checkpoint or task_context_config)):
            # With policy_temporal_mamba: baseline_*. Without it: bc_* (no context at all).
            raise ValueError('Stripped context needs a frozen pretrained student observer and ACI fusion, '
                             'without bag text')
        self.task_context_dropout = float(task_context_dropout)
        if not 0. <= self.task_context_dropout < 1.:
            raise ValueError('Task-context dropout must be in [0, 1)')
        if self.task_context_dropout and (self.task_context_strip_tokens or task_context_fusion != 'aci'
                or not (task_context_checkpoint or task_context_config)):
            # Condition dropout hides the task/execution slots of an ACI head;
            # baseline_*/bc_* heads never see them, and other fusions cannot mask.
            raise ValueError('Task-context dropout requires ACI fusion with task/execution context slots')
        self.task_context = None
        if task_context_checkpoint or task_context_config:
            if use_intent_tokens or (use_text and not task_context_bag_text) or intent_future_weight or head_type not in ('diffusion', 'flow_matching'):
                raise ValueError('Task context replaces legacy intent/text and requires a diffusion or flow-matching head')
            if memory_intent_query:
                raise ValueError('Task-context memory currently retrieves visual/state evidence only')
            from models.task_context_policy import (TaskContextPolicyBranch, BagContextPolicyBranch,
                StrippedContextPolicyBranch)
            context_class = (StrippedContextPolicyBranch if self.task_context_strip_tokens else
                             BagContextPolicyBranch if task_context_bag_text else TaskContextPolicyBranch)
            # Loading a new branch must not perturb common visual/state initialization.
            with torch.random.fork_rng(devices=[]):
                self.task_context = context_class(task_context_checkpoint, task_context_config,
                    task_context_trainable, task_context_initialization, task_context_summary_trainable)
            actual_tokens=self.task_context.config['encoder_config']['tokens']
            if task_context_tokens is not None and actual_tokens != task_context_tokens:
                raise ValueError(f'Requested {task_context_tokens} task tokens but observer has {actual_tokens}; pretrain a matching teacher/student')
            cfg = self.task_context.config['summary_config']
            if cfg['cameras'] != num_cameras or cfg['raw_dim'] != raw_dim:
                raise ValueError('Pretrained context camera count or DINO width differs')
        self.policy_temporal_mamba = bool(policy_temporal_mamba)
        self.policy_temporal_width = policy_temporal_width
        self.policy_temporal_layers = policy_temporal_layers
        # What the policy temporal Mamba reads per frame: the observer's frozen,
        # teacher-trained summary ('observer_summary', historical default), or a
        # plain projection of the same inputs trained end to end by the policy
        # loss ('plain'), owned by the policy temporal encoder.
        if policy_temporal_input not in ('observer_summary', 'plain'):
            raise ValueError('Unknown policy temporal input')
        if policy_temporal_input == 'plain' and not policy_temporal_mamba:
            raise ValueError('A plain policy temporal input requires the policy temporal Mamba')
        self.policy_temporal_input = policy_temporal_input
        # 'none' replaces the Mamba blocks by per-frame blocks (models/policy_temporal_encoder.PerFrameBlock): the
        # recurrence ablation. The token then depends on the current frame only.
        if policy_temporal_recurrence not in ('mamba', 'none'):
            raise ValueError('Unknown policy temporal recurrence')
        if policy_temporal_recurrence != 'mamba' and not policy_temporal_mamba:
            raise ValueError('A policy temporal recurrence choice requires the policy temporal encoder')
        self.policy_temporal_recurrence = policy_temporal_recurrence
        # False zeroes elapsed time (the DemonstrationSummary clock features) in the policy temporal input only, so a
        # per-frame ('none') token cannot read episode progress from a clock (clock ablation). Native observer slots
        # keep real time.
        if not policy_temporal_time and not policy_temporal_mamba:
            raise ValueError('Removing the policy temporal clock requires the policy temporal encoder')
        self.policy_temporal_time = bool(policy_temporal_time)
        self.policy_temporal_encoder = None
        if policy_temporal_mamba:
            if self.task_context is None or task_context_fusion != 'aci' or task_context_initialization != 'pretrained':
                raise ValueError('Policy temporal Mamba requires ACI with a pretrained context observer')
            from models.policy_temporal_encoder import PolicyTemporalEncoder
            with torch.random.fork_rng(devices=[]):
                self.policy_temporal_encoder = PolicyTemporalEncoder(
                    self.task_context.config['summary_config']['width'],
                    self.task_context.config['encoder_config']['token_dim'],
                    width=policy_temporal_width, layers=policy_temporal_layers,
                    frame_config=(self.task_context.config['summary_config']
                                  if policy_temporal_input == 'plain' else None),
                    recurrence=policy_temporal_recurrence)
        self.memory_temporal_cognitive = bool(memory_temporal_cognitive)
        self.memory_consolidation_key = memory_consolidation_key if use_memory_bank else 'perceptual'
        self.memory_merge_timestamp = memory_merge_timestamp
        if memory_consolidation_key not in ('perceptual', 'temporal'):
            raise ValueError('Unknown memory consolidation key')
        if use_memory_bank and memory_consolidation_key == 'temporal' and (
                not use_memory_bank or memory_mode != 'episodic' or
                not policy_temporal_mamba or not memory_temporal_cognitive):
            raise ValueError('Temporal consolidation requires episodic memory and a policy temporal cognitive stream')
        self.use_memory_bank = use_memory_bank
        self.memory_bank_len = memory_bank_len
        self.memory_mode = memory_mode
        self.memory_detach_writes = memory_detach_writes
        self.memory_write_fused = memory_write_fused
        self.memory_patch_retrieval = memory_patch_retrieval
        if visual_context_mode not in ('none','multiscale'):
            raise ValueError('Unknown visual context mode')
        if visual_context_mode != 'none' and (head_type not in ('diffusion','flow_matching') or visual_token_attention):
            raise ValueError('Explicit visual context requires a generative head and replaces legacy visual attention')
        if visual_context_mode != 'none' and use_memory_bank:
            if memory_mode != 'episodic':
                raise ValueError('Explicit visual memory context requires episodic patch retrieval')
            self.memory_patch_retrieval = memory_patch_retrieval = True
        if not isinstance(memory_retrieval_depth,int) or memory_retrieval_depth < 1:
            raise ValueError('Memory retrieval depth must be a positive integer')
        if use_memory_bank and memory_mode != 'episodic' and (memory_retrieval_depth != 1 or memory_intent_query):
            raise ValueError('Deeper/intention-guided retrieval requires episodic memory')
        self.visual_context_mode = visual_context_mode
        self.memory_retrieval_depth = memory_retrieval_depth
        # The no-intent ablation still retrieves using visual/state features.
        self.memory_intent_query = memory_intent_query and use_memory_bank and use_intent_tokens
        if memory_context_only and memory_mode != "episodic":
            raise ValueError("Context-only retrieval requires episodic memory")
        if memory_patch_temporal and (not memory_patch_retrieval or memory_mode != "episodic"):
            raise ValueError("Temporal patch retrieval requires episodic patch memory")
        self.memory_context_only = memory_context_only
        if memory_value_preserving and (memory_context_only or memory_mode != "episodic" or (memory_patch_retrieval and not memory_patch_temporal)):
            raise ValueError("Value-preserving retrieval requires episodic mode, no context FFN, and temporal alignment for patch banks")
        self.memory_patch_temporal = memory_patch_temporal
        if memory_pre_state_visual and (memory_mode != "episodic" or memory_write_fused):
            raise ValueError("Pre-state visual memory requires episodic raw writes")
        self.memory_value_preserving = memory_value_preserving
        if memory_field_masks and (memory_mode != "episodic" or memory_write_fused):
            raise ValueError("Field validity requires episodic raw writes")
        if memory_perceptual_recency and (memory_mode != "episodic" or not memory_value_preserving):
            raise ValueError("Perceptual recency requires episodic raw-value retrieval")
        self.memory_perceptual_recency = memory_perceptual_recency
        self.memory_field_masks = memory_field_masks
        self.memory_pre_state_visual = memory_pre_state_visual
        self.flow_inference_steps = flow_inference_steps
        self.flow_solver = flow_solver
        self.flow_loss_repeats = flow_loss_repeats
        self.flow_clip_sample = flow_clip_sample
        self.flow_sigma_min = flow_sigma_min
        self.diffusion_train_steps = diffusion_train_steps
        self.diffusion_loss_repeats = diffusion_loss_repeats
        self.visual_token_attention = visual_token_attention
        self.diffusion_clip_sample = diffusion_clip_sample
        if action_backbone not in ("unet", "transformer"):
            raise ValueError("Unknown action backbone")
        if action_backbone == "transformer" and head_type not in ("diffusion", "flow_matching"):
            raise ValueError("Transformer backbone requires diffusion or flow_matching")
        self.action_backbone = action_backbone
        if transformer_two_block_loop and action_backbone != 'transformer':
            raise ValueError('Two-block looping requires the transformer action backbone')
        self.transformer_two_block_loop = transformer_two_block_loop
        self.transformer_layers = transformer_layers
        self.transformer_heads = transformer_heads
        self.head_type = head_type
        if head_history_mode not in ("mean", "full"):
            raise ValueError("Unknown action-head history mode")
        if head_history_mode == "full" and (head_type not in ("diffusion", "flow_matching") or
                                            use_intent_tokens or use_memory_bank or history_size < 1):
            raise ValueError("Full-history action conditioning requires diffusion/flow matching without legacy intent/memory and positive history_size")
        self.head_history_mode = head_history_mode
        self.head_d_model = head_d_model
        self.head_nhead = head_nhead
        self.head_num_layers = head_num_layers
        self.head_dim_ff = head_dim_ff

        # Pool output dim: computed dynamically from first forward pass
        self.pool_out_dim: Optional[int] = None
        self._built = False

        # Vision encoder with configured DINOv2 backbone and raw feature width
        self.vision_encoder = VisionEncoder(
            backbone=vision_backbone,
            embed_dim=raw_dim,
            num_cameras=num_cameras,
            use_patch_tokens=use_patch_tokens,
        )
        # State encoder (one-step 7-D → state_dim)
        self.state_encoder = RobotStateEncoder(
            input_dim=7,
            state_dim=state_dim,
        )
        # History controls the observation window. The Mamba encoder exists
        # only with intent tokens; the disabled-token ablation omits it entirely.
        self.use_history = mamba_output_dim > 0

        # Vision patch encoder: always needed (SE compress + state modulate)
        # Used for head input regardless of whether Mamba history is enabled
        from models.intention_encoder import VisionPatchEncoder
        self.vision_patch_encoder = VisionPatchEncoder(
            compressed_dim=compressed_dim, state_dim=state_dim,
            num_cameras=num_cameras, raw_dim=raw_dim, se_reduction=8,
        )

        if self.use_history and self.use_intent_tokens:
            self.intention_encoder = IntentionEncoder(
                state_dim=state_dim,
                mamba_output_dim=mamba_output_dim,
                num_cameras=num_cameras,
                compressed_dim=compressed_dim,
                raw_dim=raw_dim,
                mamba_d_state=mamba_d_state,
                mamba_d_conv=mamba_d_conv,
                mamba_expand=mamba_expand,
                use_intent_tokens=use_intent_tokens,
                num_intent_tokens=num_intent_tokens,
                intent_dim=intent_dim,
            )
        else:
            self.intention_encoder = None

        # Head and memory bank: built lazily on first forward
        self.intention_head: Optional[nn.Module] = None
        self.memory_module: Optional[nn.Module] = None

        # Text encoder (optional)
        if use_text and text_encoder_type == "bag":
            if not text_vocab:
                raise ValueError("Bag task text requires a saved training vocabulary")
            if head_type not in ("diffusion", "flow_matching"):
                raise ValueError("Bag task text currently supports generative action heads")
            self.text_encoder = TaskWordEncoder(text_vocab, text_dim)
        elif use_text and text_encoder_type == "distilbert":
            from models.task_text_encoder import DistilBertTaskEncoder
            if head_type not in ("diffusion", "flow_matching"):
                raise ValueError("DistilBERT text requires a generative action head")
            self.text_encoder = DistilBertTaskEncoder(text_dim,text_model_name,text_max_length,text_model_revision)
        elif use_text and text_encoder_type == "clip":
            from models.align_model import TextEncoder
            self.text_encoder = TextEncoder(embed_dim=text_dim)
        elif use_text:
            raise ValueError(f"Unknown text encoder type: {text_encoder_type}")
        else:
            self.text_encoder = None
        self.text_condition = None
        self.text_context_projection = None
        if task_context_bag_text:
            if self.task_context is None:raise ValueError('Bag context requires a context observer for the visual summary')
            ec=self.task_context.config['encoder_config']
            self.text_context_projection=nn.Linear(text_dim,(ec['tokens']+1)*ec['token_dim'])

        # Trainable prefixes
        self._trainable_prefixes = {
            "intention_encoder", "intention_head", "policy_temporal_encoder",
        }
        self._encoder_prefixes = {
            "vision_encoder.backbone", "state_encoder",
        }
        self.intention_future_predictor = None
        if intent_future_weight:
            from models.intention_future import IntentionFuturePredictor
            if not intent_future_horizons or min(intent_future_horizons)<1 or len(set(intent_future_horizons))!=len(intent_future_horizons):
                raise ValueError('Future horizons must be unique positive offsets')
            # Auxiliary initialization must not change subsequent policy/head
            # initialization in an otherwise identical objective ablation.
            with torch.random.fork_rng(devices=[]):
                self.intention_future_predictor = IntentionFuturePredictor(
                    intent_dim*num_intent_tokens,num_cameras,raw_dim,
                    intent_future_horizons,intent_future_hidden_dim)
            self._trainable_prefixes.add('intention_future_predictor')

    def train(self, mode: bool = True):
        super().train(mode)
        if mode and getattr(self,'_intent_backbone_frozen',False):
            for module in [self.vision_encoder,self.vision_patch_encoder,self.state_encoder,self.intention_encoder]:
                module.eval()
        return self

    def _build_head_and_bank(self, pool_out_dim: int):
        """Build head and memory bank once pool_out_dim is known."""
        if self._built:
            return
        self.pool_out_dim = pool_out_dim
        self._built = True

        # Determine device from existing parameters
        device = next(self.vision_encoder.parameters()).device

        # Build head
        if self.head_type == "transformer":
            self.intention_head = IntentionTransformerHead(
                pool_out_dim=pool_out_dim,
                state_dim=self.state_dim,
                intent_dim=self.intent_dim * self.num_intent_tokens if self.use_intent_tokens else 0,
                action_dim=self.action_dim,
                chunk_size=self.chunk_size,
                num_intent_tokens=self.num_intent_tokens,
                d_model=self.head_d_model,
                nhead=self.head_nhead,
                num_layers=self.head_num_layers,
                dim_feedforward=self.head_dim_ff,
            )
        elif self.head_type in ("mamba", "hybrid"):
            self.intention_head = MambaActionHead(
                pool_out_dim=pool_out_dim,
                state_dim=self.state_dim,
                intent_dim=self.intent_dim * self.num_intent_tokens if self.use_intent_tokens else 0,
                action_dim=self.action_dim,
                chunk_size=self.chunk_size,
                mamba_d_state=self.mamba_d_state,
                mamba_d_conv=self.mamba_d_conv,
                mamba_expand=self.mamba_expand,
                use_intent=self.use_intent_tokens,
            )
        elif self.head_type in ("diffusion", "flow_matching"):
            cond_dim = pool_out_dim + self.state_dim + (self.intent_dim * self.num_intent_tokens if self.use_intent_tokens else 0)
            head_class = DiffusionPolicyHead if self.head_type == "diffusion" else FlowMatchingPolicyHead
            context_options = {}
            if self.task_context is not None:
                from models.task_context_policy import ContextDiffusionPolicyHead, ContextFlowMatchingPolicyHead
                head_class = ContextDiffusionPolicyHead if self.head_type == "diffusion" else ContextFlowMatchingPolicyHead
                context_options = dict(context_tokens=self.task_context.config['encoder_config']['tokens'],
                    context_dim=self.task_context.config['encoder_config']['token_dim'],
                    context_fusion=self.task_context_fusion,
                    context_fusion_dim=self.task_context_fusion_dim)
            if self.task_context is not None and self.task_context_fusion == 'aci':
                from models.context_aci_head import ACIContextDiffusionPolicyHead, ACIContextFlowMatchingPolicyHead
                head_class = ACIContextDiffusionPolicyHead if self.head_type == 'diffusion' else ACIContextFlowMatchingPolicyHead
                context_options.update(state_dim=self.state_dim, visual_token_dim=self.compressed_dim,
                    num_cameras=self.num_cameras, temporal_tokens=int(self.policy_temporal_mamba),
                    strip_task_context=self.task_context_strip_tokens,
                    task_context_dropout=self.task_context_dropout)
            objective_options = (dict(num_inference_steps=10,
                num_train_timesteps=self.diffusion_train_steps,
                loss_repeats=self.diffusion_loss_repeats,
                clip_denoised=self.diffusion_clip_sample) if self.head_type == "diffusion" else
                dict(num_inference_steps=self.flow_inference_steps, solver=self.flow_solver,
                     loss_repeats=self.flow_loss_repeats, clip_denoised=self.flow_clip_sample,
                     sigma_min=self.flow_sigma_min))
            self.intention_head = head_class(
                cond_dim=cond_dim,
                action_dim=self.action_dim,
                hidden_dim=self.head_d_model,
                time_dim=64,
                chunk_size=self.chunk_size,
                history_size=self.history_size if self.head_history_mode == "full" else 1,
                **context_options, **objective_options,
            )
        else:
            raise ValueError(f"Unknown head_type: {self.head_type}")

        if self.use_text and not self.task_context_bag_text and self.text_encoder_type in ("bag", "distilbert"):
            self.text_condition = nn.Linear(self.text_dim, cond_dim, bias=False).to(device)
            nn.init.zeros_(self.text_condition.weight)

        if self.action_backbone == "transformer":
            from models.action_transformer import ActionTransformer
            head = self.intention_head
            head.unet = ActionTransformer(action_dim=self.action_dim,
                cond_dim=head.cond_dim, time_dim=head.time_dim, width=self.head_d_model,
                layers=self.transformer_layers, heads=self.transformer_heads,
                two_block_loop=self.transformer_two_block_loop,
                aci=head.unet if self.task_context_fusion == 'aci' and self.task_context is not None else None)

        if self.visual_token_attention and hasattr(self.intention_head,"unet"):
            self.intention_head.unet.configure_visual_attention(pool_out_dim,self.compressed_dim)
        if self.visual_context_mode == 'multiscale':
            self.intention_head.unet.configure_visual_context(self.compressed_dim,self.num_cameras)

        # Move head to the same device as the rest of the model
        self.intention_head = self.intention_head.to(device)

        # Build memory bank (2-stream: perceptual, state; cognitive optional)
        if self.use_memory_bank:
            cognitive_dim = self.intent_dim * self.num_intent_tokens if self.use_intent_tokens else 0
            if self.temporal_cognitive_memory:
                cognitive_dim = self.task_context.config['encoder_config']['token_dim']
            memory_class = EpisodicMemoryModule if self.memory_mode == "episodic" else PerceptualCognitiveMemoryModule
            memory_kwargs = dict(consolidation_key='cognitive' if self.memory_consolidation_key == 'temporal' else 'perceptual',
                                 merge_timestamp=self.memory_merge_timestamp,
                                 retrieval_depth=self.memory_retrieval_depth,intent_query=self.memory_intent_query,perceptual_recency_scale=self.memory_perceptual_recency,mask_missing_fields=self.memory_field_masks,value_preserving=self.memory_value_preserving,patch_temporal=self.memory_patch_temporal,context_only=self.memory_context_only,detach_writes=self.memory_detach_writes,write_fused=self.memory_write_fused,
                                 patch_dim=self.compressed_dim if self.memory_patch_retrieval else None) if self.memory_mode == "episodic" else {}
            self.memory_module = memory_class(
                perceptual_dim=pool_out_dim,
                cognitive_dim=cognitive_dim,
                state_dim=self.state_dim,
                bank_len=self.memory_bank_len,
                num_heads=2, **memory_kwargs,
            ).to(device)

    # ----------------------------------------------------------------
    # Vision helpers
    # ----------------------------------------------------------------
    def _V_from_input(self, frames: torch.Tensor) -> int:
        return frames.shape[1] if frames.ndim == 5 else 1

    def _vision_forward(self, frames: torch.Tensor) -> torch.Tensor:
        if frames.ndim == 3:
            if frames.shape[-1] != self.raw_dim:
                raise ValueError("Cached visual feature width differs from configured backbone")
            return frames
        return self.vision_encoder(frames)

    # ----------------------------------------------------------------
    # Batched training forward
    # ----------------------------------------------------------------
    def forward_intent(self, z_v_cls_seq: torch.Tensor, z_s_seq: torch.Tensor) -> dict:
        """Batched T-step encoding (training) with intent tokens.

        Args:
            z_v_cls_seq: (B, T, V, raw_dim=768) — CLS tokens from DINOv2
            z_s_seq:     (B, T, state_dim)
        Returns:
            dict with:
              h_seq:           (B, T, mamba_in_dim)
              intent_emb:      (B, N, intent_dim)

        NOTE: Does NOT trigger the lazy head build. The head should be built
        explicitly by the caller (e.g., train loop) with the correct pool_out_dim
        that matches the memory bank storage shape.
        """
        # Forward through intention encoder
        intent_emb = None
        if self.intention_encoder is not None:
            result = self.intention_encoder(z_v_cls_seq, z_s_seq)
            if self.use_intent_tokens:
                h_seq, intent_emb = result
            else:
                h_seq = result
        else:
            h_seq = z_s_seq.new_zeros(z_s_seq.shape[0], z_s_seq.shape[1], 1)

        return {
            "h_seq": h_seq,
            "intent_emb": intent_emb,
        }
        
    def forward(self, frames_seq: torch.Tensor, state_seq: torch.Tensor
                ) -> dict:
        """Batched T-step encoding (training).

        V3: returns {z_v_pooled_seq, z_s_seq, h_seq}
        V4 (use_intent_tokens): also returns intent_emb

        Args:
            frames_seq: (B, T, H, W, 3) or (B, T, V, H, W, 3)
            state_seq:  (B, T, 7)
        Returns:
            dict with:
              z_v_pooled_seq: (B, T, pool_out_dim)
              z_s_seq:         (B, T, state_dim)
              h_seq:           (B, T, mamba_output_dim) or (B, T, mamba_in_dim)
              intent_emb:      (B, N, intent_dim) or None
        """
        B, T = frames_seq.shape[:2]

        # Batch DINOv2: reshape all frames into one big tensor
        if frames_seq.ndim == 4:
            V = self.num_cameras
            if frames_seq.shape[-2:] != (V * 257, self.raw_dim):
                raise ValueError("Cached sequence does not match configured cameras/backbone")
            z_v_all = frames_seq.reshape(B * T * V, 257, self.raw_dim)
        elif frames_seq.ndim == 6:
            # (B, T, V, H, W, 3) — multi-camera
            V = frames_seq.shape[2]
            z_v_all = self._vision_forward(
                frames_seq.reshape(B * T * V, *frames_seq.shape[3:])
            )  # (B*T*V, P+1, raw_dim=768)
        else:
            # (B, T, H, W, 3) — single camera
            V = 1
            z_v_all = self._vision_forward(
                frames_seq.reshape(B * T, *frames_seq.shape[2:])
            )  # (B*T, P+1, raw_dim=768)

        # Split CLS tokens from patch tokens
        z_v_CLS_all = z_v_all[:, -1]  # (B*T*V, raw_dim=768)
        z_v_CLS_all = z_v_CLS_all.reshape(B, T, V, -1)  # (B, T, V, raw_dim=768)

        z_v_all = z_v_all[:, :-1]  # (B*T*V, P, raw_dim=768)
        _, P, raw_dim = z_v_all.shape
        z_v_all = z_v_all.reshape(B, T, V * P, raw_dim)  # (B, T, V*P, raw_dim=768)

        # Encode states (batched)
        z_s_seq = self.state_encoder(state_seq)  # (B, T, state_dim)

        # Encode patches for head consumption (always — even without history)
        # We need the real pool_out_dim for head and memory bank construction
        # vision_patch_encoder expects (B, VP, raw_dim) and (B, state_dim) per timestep
        # So we flatten B*T together, process, then reshape back
        B, T, N_tok, raw_dim = z_v_all.shape
        z_v_mod_seq = self.encode_visual_features(
            z_v_all.reshape(B * T, N_tok, raw_dim),
            z_s_seq.reshape(B * T, -1),
        )  # (B*T, VP, comp_dim)
        z_v_mod_seq = z_v_mod_seq.reshape(B, T, N_tok, -1)  # (B, T, VP, comp_dim)
        pool_out_dim = N_tok * z_v_mod_seq.shape[-1]
        z_v_pooled_seq = z_v_mod_seq.reshape(B, T, pool_out_dim)  # (B, T, pool_out_dim)

        # Build head and bank on first forward (now we know pool_out_dim)
        self._build_head_and_bank(pool_out_dim)

        # Forward through intention encoder (uses CLS tokens)
        if self.task_context is not None:
            lengths = torch.full((B,), T, device=state_seq.device, dtype=torch.long)
            ticks = torch.arange(T, device=state_seq.device).expand(B, -1)
            context = self.context_sequence(z_v_all, z_v_CLS_all, state_seq, lengths, ticks)
            h_seq, intent_emb = context.flatten(2), context[:, -1]
        elif self.use_history:
            intent = self.forward_intent(z_v_CLS_all, z_s_seq)
            h_seq = intent["h_seq"]
            intent_emb = intent.get("intent_emb", None)
        else:
            # No history: each timestep is independent, no Mamba recurrence
            h_seq = torch.zeros(B, T, 1, device=frames_seq.device)
            intent_emb = None

        return {
            "z_v_pooled_seq": z_v_pooled_seq,
            "z_s_seq": z_s_seq,
            "h_seq": h_seq,
            "intent_emb": intent_emb,
        }
        
    # ----------------------------------------------------------------
    # Single-step inference forward
    # ----------------------------------------------------------------
    def encode_step(self, frames: torch.Tensor, robot_state: torch.Tensor,
                    h_states: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
                    produce_intent: bool = False, camera_mask=None, state_mask=None,
                    observer_state=None):
        """One step of encoding (inference).

        V3: returns (z_v_pooled, z_s, h_new, h_states_new)
        V4 (use_intent_tokens and produce_intent): also returns intent_emb

        Args:
            frames: (B, H, W, 3) or (B, V, H, W, 3)
            robot_state: (B, 7)
            h_states: (conv_state, ssm_state) from previous step, or None
            produce_intent: if True, read tokens on a fork after the observation
            camera_mask: optional (B,V) availability; masked cameras contribute no CLS/patch features
            state_mask: optional (B,) availability; masked state contributes no encoded features
            observer_state: optional (B, 7) frozen-observer state when it differs from robot_state
                (legacy t = 0 gripper); the policy state encoder and plain projection keep robot_state

        Returns:
            (z_v_pooled, z_s, h_new, h_states_new) or
            (z_v_pooled, z_s, h_new, h_states_new, intent_emb)
        """
        # Match batched training: encode raw cameras individually, then restore
        # camera-major patches/CLS. Cached features already have that layout.
        if frames.ndim == 5:
            batch, cameras = frames.shape[:2]
            z_v_all = self._vision_forward(frames.flatten(0, 1))
            z_v_all = z_v_all.reshape(batch, cameras * z_v_all.shape[1], -1)
        else:
            z_v_all = self._vision_forward(frames)
        state_visible = None
        if state_mask is not None:
            state_visible = torch.as_tensor(state_mask,device=robot_state.device,dtype=torch.bool).reshape(-1,1)
            robot_state = torch.where(state_visible,robot_state,torch.zeros_like(robot_state))
            if observer_state is not None:
                observer_state = torch.where(state_visible,observer_state,torch.zeros_like(observer_state))
        z_s = self.state_encoder(robot_state)
        if state_visible is not None:z_s = z_s*state_visible
        V = self.num_cameras
        # Per-camera training/cache layout: [cam0_patches..., cam0_CLS,
        # cam1_patches..., cam1_CLS, ...].
        # Total tokens = V * (P + 1) where each camera has P patches + 1 CLS at the end.
        total_tokens = z_v_all.shape[1]
        P_plus_1 = total_tokens // V  # P + 1 per camera
        P = P_plus_1 - 1
        # Reshape to (B, V, P+1, 768) so we can split into patches and CLS per camera
        z_v_all_reshaped = z_v_all.reshape(z_v_all.shape[0], V, P_plus_1, self.raw_dim)
        camera_visible = None
        if camera_mask is not None:
            camera_visible = torch.as_tensor(camera_mask,device=z_v_all.device,dtype=torch.bool).reshape(z_v_all.shape[0],V)
            z_v_all_reshaped = torch.where(camera_visible[:,:,None,None],z_v_all_reshaped,torch.zeros_like(z_v_all_reshaped))
        # CLS is the last position per camera: (B, V, 768)
        z_v_cls = z_v_all_reshaped[:, :, -1, :]  # (B, V, 768)
        # Patches are all positions except the last per camera: (B, V, P, 768)
        z_v_patches = z_v_all_reshaped[:, :, :-1, :].reshape(z_v_all.shape[0], V * P, self.raw_dim)
        z_v_mod = self.encode_visual_features(z_v_patches, z_s)
        if camera_visible is not None:
            z_v_mod = (z_v_mod.reshape(z_v_mod.shape[0],V,P,-1)*camera_visible[:,:,None,None]).reshape(z_v_mod.shape)
        z_v_pooled = z_v_mod.flatten(1)

        # Build head on first call
        if not self._built:
            self._build_head_and_bank(z_v_pooled.shape[-1])

        if self.intention_encoder is not None:
            result = self.intention_encoder.forward_step(
                z_v_cls, z_s, h_states, produce_intent=produce_intent,
            )
            if self.use_intent_tokens and produce_intent:
                h_new, h_states_new, intent_emb = result
                return z_v_pooled, z_s, h_new, h_states_new, intent_emb
            else:
                h_new, h_states_new = result
        elif self.task_context is not None:
            context, h_states_new = self.task_context.step(
                z_v_patches, z_v_cls, robot_state if observer_state is None else observer_state, h_states)
            h_states_new.last_policy_frame = None if observer_state is None else self.task_context.frame_inputs(
                z_v_patches[:, None], z_v_cls[:, None], robot_state[:, None], h_states_new.last_frame[2])
            if self.policy_temporal_encoder is not None:
                if h_states_new.policy_temporal is None:
                    h_states_new.policy_temporal = self.policy_temporal_encoder.new_stream(len(robot_state))
                temporal = self.policy_temporal_encoder.step(
                    self.policy_temporal_frame(h_states_new), h_states_new.policy_temporal)
                context = torch.cat([context, temporal], -2)
            h_new = context.flatten(1)
            if produce_intent:
                return z_v_pooled, z_s, h_new, h_states_new, context
        else:
            h_new = torch.zeros(z_s.shape[0], 1, device=z_s.device)
            h_states_new = h_states

        return z_v_pooled, z_s, h_new, h_states_new

    # ----------------------------------------------------------------
    # Predict actions from window
    # ----------------------------------------------------------------
    def encode_visual_features(self,patches,states):
        if self.use_memory_bank and self.memory_pre_state_visual:
            return self.vision_patch_encoder.se_compressor(patches)
        return self.vision_patch_encoder(patches,states)

    def prepare_head_inputs(self,visual,states,intent=None,modulation_state=None):
        """Finish visual state conditioning after a read, or on a bank bypass."""
        if not (self.use_memory_bank and self.memory_pre_state_visual):
            return visual,states,intent
        B,H,_=visual.shape
        tokens=visual.reshape(B*H,-1,self.compressed_dim)
        state_for_visual=states if modulation_state is None else modulation_state
        state_for_visual=state_for_visual.reshape(B*H,-1)
        available=tokens.ne(0).any(-1)
        modulated=self.vision_patch_encoder.state_modulator(tokens,state_for_visual,token_mask=available)
        return modulated.reshape(B,H,-1),states,intent

    def encode_patch_sequence(self,patches,states,chunk_size=16):
        """Bound long-episode feature activations; preserve gradients to encoders."""
        from torch.utils.checkpoint import checkpoint
        outputs = []
        with torch.autocast(device_type=patches.device.type,dtype=torch.bfloat16,
                            enabled=patches.device.type=="cuda"):
            for start in range(0,len(patches),chunk_size):
                p,s = patches[start:start+chunk_size],states[start:start+chunk_size]
                if self.training and torch.is_grad_enabled():
                    outputs.append(checkpoint(self.encode_visual_features,p,s,use_reentrant=False))
                else:
                    outputs.append(self.encode_visual_features(p,s))
        return torch.cat(outputs)

    @property
    def temporal_cognitive_memory(self):
        return (self.memory_temporal_cognitive and self.task_context is not None
                and self.policy_temporal_mamba)

    def memory_cognitive_input(self, intent):
        """Extract the live policy token; task/execution slots bypass memory."""
        if self.task_context is None:
            return intent
        if self.temporal_cognitive_memory:
            if intent is None:
                raise ValueError('Temporal cognitive memory requires the policy context payload')
            return intent[:, -1:]
        return None

    def condition_actions(self, z_v_window: torch.Tensor,
                          z_s_window: torch.Tensor,
                          intent_emb: Optional[torch.Tensor] = None,
                          observed_mask: Optional[torch.Tensor] = None,
                          timestamp: Optional[torch.Tensor] = None):
        """Use the same memory conditioning in training and deployment.

        Visual/state retrieval remains active without cognitive intent tokens.
        observed_mask excludes padded observations from memory storage.
        """
        if not self.use_memory_bank:
            return z_v_window, z_s_window, intent_emb
        context = intent_emb if self.task_context is not None else None
        z_v, z_s, intent = self.memory_module(
            z_v_window[:, -1], z_s_window[:, -1], self.memory_cognitive_input(intent_emb),
            observed_mask=observed_mask,
            **({"timestamp":timestamp} if self.memory_mode == "episodic" else {}),
        )
        if self.task_context is not None:
            intent = (torch.cat([context[:, :-1], intent], dim=1)
                      if self.temporal_cognitive_memory else context)
        if self.memory_pre_state_visual:
            current_state=z_s_window[:,-1]
            live_state=torch.where(current_state.ne(0).any(-1,keepdim=True),current_state,z_s)
            return self.prepare_head_inputs(z_v.unsqueeze(1),z_s.unsqueeze(1),intent,live_state.unsqueeze(1))
        return z_v.unsqueeze(1), z_s.unsqueeze(1), intent

    def predict_actions(self, z_v_pooled_window: torch.Tensor,
                        z_s_window: torch.Tensor,
                        intent_emb: torch.Tensor = None) -> torch.Tensor:
        """Predict K future actions from K past states + intent tokens.

        Args:
            z_v_pooled_window: (B, K, pool_out_dim)
            z_s_window:        (B, K, state_dim)
            intent_emb:        (B, N, intent_dim) or None
        Returns:
            actions: (B, K, action_dim)
        """
        return self.intention_head(
            z_v_pooled_window, z_s_window, intent_emb=intent_emb,
        )

    def encode_task_text(self, texts: List[str]) -> torch.Tensor:
        if not self.use_text or self.text_encoder is None:
            raise ValueError("Task text is disabled for this model")
        value=self.text_encoder(texts)
        if self.task_context_bag_text:
            ec=self.task_context.config['encoder_config']
            self.task_context.text_payload=self.text_context_projection(value).reshape(len(texts),ec['tokens']+1,ec['token_dim'])
        return value

    def context_sequence(self, patches, cls, states, lengths, timesteps, observer_states=None):
        """observer_states: frozen-observer states when they differ from the policy states
        (legacy t = 0 gripper); only the policy-owned plain projection reads ``states``."""
        observer_states = states if observer_states is None else observer_states
        if self.policy_temporal_encoder is None:
            return self.task_context.sequence(patches, cls, observer_states, lengths, timesteps)
        inputs = self.task_context.frame_inputs(patches, cls, observer_states,
            timesteps / self.task_context.fps, lengths)
        policy_inputs = None
        if observer_states is not states and self.policy_temporal_input == 'plain':
            policy_inputs = self.task_context.frame_inputs(patches, cls, states,
                timesteps / self.task_context.fps, lengths)
        summaries = self.task_context.summary_from_inputs(*inputs)
        native = self.task_context.sequence_from_summaries(summaries, lengths)
        temporal = self.policy_temporal_encoder(self.policy_temporal_inputs(inputs, summaries, policy_inputs), lengths)
        return torch.cat([native, temporal], -2)

    def policy_temporal_inputs(self, inputs, summaries, policy_inputs=None):
        """Per-frame input of the policy temporal encoder from frame_inputs (slots, geometry, seconds) and the
        observer summaries computed from them. Without the clock, seconds are zero for this input only.
        policy_inputs, when given, are frame_inputs of the policy states for the plain projection."""
        if self.policy_temporal_input == 'plain' and policy_inputs is not None:
            inputs = policy_inputs
        if not self.policy_temporal_time:
            slots, geometry, seconds = inputs
            inputs = (slots, geometry, torch.zeros_like(seconds))
        if self.policy_temporal_input == 'plain':
            return self.policy_temporal_encoder.project(*inputs)
        return summaries if self.policy_temporal_time else self.task_context.summary_from_inputs(*inputs)

    def policy_temporal_frame(self, stream):
        """Streaming counterpart of context_sequence's policy temporal input."""
        if self.policy_temporal_input == 'plain' or not self.policy_temporal_time:
            if stream.last_frame is None:
                raise ValueError('Observe a frame before stepping the policy temporal encoder')
            return self.policy_temporal_inputs(stream.last_frame, None,
                getattr(stream, 'last_policy_frame', None))[:, 0]
        return stream.last_summary

    def action_condition(self, visual, states, intent=None, text_emb=None):
        cond = self.intention_head(visual, states, intent)
        if self.text_condition is not None:
            if text_emb is None:
                raise ValueError("Task text is required by this checkpoint")
            cond = cond + self.text_condition(text_emb).unsqueeze(1)
        return cond

    def action_context(self, visual):
        """Explicit camera-major patches, separate from global/text conditioning.

        Memory returns fused patch features at the current step. Plain history
        keeps its ordered observations in global history attention and supplies
        the current patch grid to this visual-detail pathway.
        """
        if self.visual_context_mode == 'none':
            return {}
        return {'visual_context':visual[:,-1].reshape(visual.shape[0],-1,self.compressed_dim)}

    # ----------------------------------------------------------------
    # Probe / interpretability forward
    # ----------------------------------------------------------------
    @torch.no_grad()
    def forward_with_probe(
        self,
        frames_seq: torch.Tensor,
        state_seq: torch.Tensor,
    ) -> dict:
        """One-shot forward pass that returns intent_emb + surrounding context.

        Used by tools/probe_intent_clustering.py to inspect the structure of the
        learned intent representations on held-out episodes without affecting
        training.

        This method re-uses the same forward path as `forward()` so the probe
        matches training-time behavior exactly. No gradients are computed.

        Args:
            frames_seq: (B, T, V, H, W, 3) raw frames  OR
                        (B, T, V*P+CLS, raw_dim=768) pre-computed DINOv2 features.
                        Detected by ndim / last-dim value; see _vision_forward dispatch.
            state_seq:  (B, T, 7) raw robot state

        Returns:
            dict with keys:
              intent_emb:         (B, N, intent_dim)  or None if use_intent_tokens=False
              z_v_pooled_seq:     (B, T, pool_out_dim)
              z_s_seq:            (B, T, state_dim)
              h_seq:              (B, T, mamba_output_dim)  or (B, T, 1) when no history
              z_v_CLS_seq:        (B, T, V, raw_dim)
        """
        B, T = frames_seq.shape[:2]

        # ---- Vision encoding (handles both raw frames and pre-computed features) ----
        if frames_seq.ndim == 4:
            V = self.num_cameras
            if frames_seq.shape[-2:] != (V * 257, self.raw_dim):
                raise ValueError("Cached sequence does not match configured cameras/backbone")
            z_v_all = frames_seq.reshape(B * T * V, 257, self.raw_dim)
        elif frames_seq.ndim == 6:
            V = frames_seq.shape[2]
            z_v_all = self._vision_forward(
                frames_seq.reshape(B * T * V, *frames_seq.shape[3:])
            )  # (B*T*V, P+1, raw_dim=768)
        else:
            V = 1
            z_v_all = self._vision_forward(
                frames_seq.reshape(B * T, *frames_seq.shape[2:])
            )  # (B*T, P+1, raw_dim=768)

        # Split CLS from patches
        z_v_CLS_all = z_v_all[:, -1]  # (B*T*V, raw_dim)
        z_v_CLS_all = z_v_CLS_all.reshape(B, T, V, -1)  # (B, T, V, raw_dim)

        z_v_patches = z_v_all[:, :-1]  # (B*T*V, P, raw_dim)
        _, P, raw_dim = z_v_patches.shape
        z_v_patches = z_v_patches.reshape(B, T, V * P, raw_dim)

        # ---- State encoding ----
        z_s_seq = self.state_encoder(state_seq)  # (B, T, state_dim)

        # ---- Patch encoding for head consumption ----
        z_v_mod_seq = self.encode_visual_features(
            z_v_patches.reshape(B * T, -1, raw_dim),
            z_s_seq.reshape(B * T, -1),
        )  # (B*T, V*P, comp_dim)
        z_v_mod_seq = z_v_mod_seq.reshape(B, T, -1, z_v_mod_seq.shape[-1])
        pool_out_dim = z_v_mod_seq.shape[2] * z_v_mod_seq.shape[3]
        z_v_pooled_seq = z_v_mod_seq.reshape(B, T, pool_out_dim)

        # Build head / memory bank on first call (same as training forward)
        self._build_head_and_bank(pool_out_dim)

        # ---- Intention encoder (Mamba + intent tokens) ----
        intent_emb = None
        h_seq = None
        if self.task_context is not None:
            lengths = torch.full((B,), T, device=state_seq.device, dtype=torch.long)
            ticks = torch.arange(T, device=state_seq.device).expand(B, -1)
            context = self.context_sequence(z_v_patches, z_v_CLS_all, state_seq, lengths, ticks)
            h_seq, intent_emb = context.flatten(2), context[:, -1]
        elif self.use_history:
            intent = self.forward_intent(z_v_CLS_all, z_s_seq)
            h_seq = intent["h_seq"]
            intent_emb = intent.get("intent_emb", None)
        else:
            h_seq = torch.zeros(B, T, 1, device=frames_seq.device)

        return {
            "intent_emb": intent_emb,
            "z_v_pooled_seq": z_v_pooled_seq,
            "z_s_seq": z_s_seq,
            "h_seq": h_seq,
            "z_v_CLS_seq": z_v_CLS_all,
        }

    @torch.no_grad()
    def sample_actions(self, z_v_pooled_window: torch.Tensor,
                       z_s_window: torch.Tensor,
                       intent_emb: torch.Tensor = None,
                       num_steps: int = None,
                       text_emb: torch.Tensor = None) -> torch.Tensor:
        if isinstance(self.intention_head, (DiffusionPolicyHead, FlowMatchingPolicyHead)):
            cond = self.action_condition(z_v_pooled_window, z_s_window, intent_emb, text_emb)
            return self.intention_head.sample(cond, num_steps=num_steps,
                                              **self.action_context(z_v_pooled_window))
        else:
            return self.intention_head(
                z_v_pooled_window, z_s_window, intent_emb=intent_emb,
            )

    # ----------------------------------------------------------------
    # Encoder freeze helpers
    # ----------------------------------------------------------------
    def freeze_encoders(self):
        for p in self.vision_encoder.backbone.parameters():
            p.requires_grad = False
        for p in self.state_encoder.parameters():
            p.requires_grad = False

    def unfreeze_all(self):
        for p in self.parameters():
            p.requires_grad = True
        if self.text_encoder_type == "distilbert" and self.text_encoder is not None:
            self.text_encoder.backbone.requires_grad_(False)
