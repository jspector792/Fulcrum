"""
Full definition of a GPT Language Model for soccer event prediction.

This model supports learned token-position embeddings and optional
auxiliary time/context features.

References:
1) the official GPT-2 TensorFlow implementation released by OpenAI:
https://github.com/openai/gpt-2/blob/master/src/model.py
2) huggingface/transformers PyTorch implementation:
https://github.com/huggingface/transformers/blob/main/src/transformers/models/gpt2/modeling_gpt2.py
"""

import math
import inspect
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
from torch.nn import functional as F


class LayerNorm(nn.Module):
    """LayerNorm but with an optional bias. PyTorch doesn't support simply bias=False"""

    def __init__(self, ndim, bias):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None

    def forward(self, input):
        return F.layer_norm(input, self.weight.shape, self.weight, self.bias, 1e-5)


class CausalSelfAttention(nn.Module):

    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        # key, query, value projections for all heads, but in a batch
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        # output projection
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        # regularization
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.dropout = config.dropout
        self.use_relative_attention_bias = bool(getattr(config, "use_relative_attention_bias", False))
        self.distance_attention_bias = None
        self.time_attention_bias = None
        if self.use_relative_attention_bias:
            distance_bucket_boundaries = list(
                getattr(config, "relative_attention_distance_buckets", None) or [1, 2, 4, 8, 16, 32, 64, 128]
            )
            time_bucket_boundaries = list(
                getattr(config, "relative_attention_time_buckets", None) or [1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0]
            )
            if distance_bucket_boundaries:
                self.register_buffer(
                    "relative_distance_bucket_boundaries",
                    torch.tensor(distance_bucket_boundaries, dtype=torch.long),
                    persistent=False,
                )
                self.distance_attention_bias = nn.Embedding(len(distance_bucket_boundaries) + 1, self.n_head)
                nn.init.zeros_(self.distance_attention_bias.weight)
            else:
                self.relative_distance_bucket_boundaries = None
            if time_bucket_boundaries:
                self.register_buffer(
                    "relative_time_bucket_boundaries",
                    torch.tensor(time_bucket_boundaries, dtype=torch.float32),
                    persistent=False,
                )
                self.time_attention_bias = nn.Embedding(len(time_bucket_boundaries) + 1, self.n_head)
                nn.init.zeros_(self.time_attention_bias.weight)
            else:
                self.relative_time_bucket_boundaries = None
        # flash attention make GPU go brrrrr but support is only in PyTorch >= 2.0
        self.flash = hasattr(torch.nn.functional, 'scaled_dot_product_attention')
        if not self.flash:
            print("WARNING: using slow attention. Flash Attention requires PyTorch >= 2.0")
            # causal mask to ensure that attention is only applied to the left in the input sequence
            self.register_buffer("bias", torch.tril(torch.ones(config.block_size, config.block_size))
                                        .view(1, 1, config.block_size, config.block_size))

    def _build_relative_attention_bias(
        self,
        seq_len: int,
        device: torch.device,
        dtype: torch.dtype,
        time_values: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        if not self.use_relative_attention_bias:
            return None

        attention_bias = None
        if self.distance_attention_bias is not None:
            positions = torch.arange(seq_len, device=device, dtype=torch.long)
            rel_distance = (positions[:, None] - positions[None, :]).clamp_min(0)
            bucket_ids = torch.bucketize(
                rel_distance,
                self.relative_distance_bucket_boundaries.to(device=device),
                right=False,
            )
            distance_bias = self.distance_attention_bias(bucket_ids)
            distance_bias = distance_bias.permute(2, 0, 1).unsqueeze(0).to(dtype=dtype)
            attention_bias = distance_bias

        if self.time_attention_bias is not None and time_values is not None:
            if time_values.dim() == 3 and time_values.size(-1) == 1:
                time_values = time_values[..., 0]
            if time_values.dim() != 2 or time_values.size(1) != seq_len:
                raise ValueError(
                    "time_values must have shape (batch, seq_len) or (batch, seq_len, 1), "
                    f"got {tuple(time_values.shape)} for seq_len={seq_len}."
                )
            rel_time = (time_values.unsqueeze(-1) - time_values.unsqueeze(-2)).clamp_min(0.0)
            bucket_ids = torch.bucketize(
                rel_time.to(dtype=torch.float32),
                self.relative_time_bucket_boundaries.to(device=device),
                right=False,
            )
            time_bias = self.time_attention_bias(bucket_ids)
            time_bias = time_bias.permute(0, 3, 1, 2).to(dtype=dtype)
            attention_bias = time_bias if attention_bias is None else attention_bias + time_bias

        return attention_bias

    def _build_causal_attention_bias(
        self,
        seq_len: int,
        device: torch.device,
        dtype: torch.dtype,
        time_values: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        attention_bias = self._build_relative_attention_bias(
            seq_len=seq_len,
            device=device,
            dtype=dtype,
            time_values=time_values,
        )
        causal_mask = torch.triu(torch.ones(seq_len, seq_len, device=device, dtype=torch.bool), diagonal=1)
        if attention_bias is None:
            attention_bias = torch.zeros(1, 1, seq_len, seq_len, device=device, dtype=dtype)
        return attention_bias.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0), torch.finfo(dtype).min)

    def forward(self, x, time_values: Optional[torch.Tensor] = None):
        B, T, C = x.size()

        # calculate query, key, values for all heads in batch and move head forward to be the batch dim
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        attn_bias = (
            self._build_causal_attention_bias(
                seq_len=T,
                device=x.device,
                dtype=q.dtype,
                time_values=time_values,
            )
            if self.use_relative_attention_bias
            else None
        )

        # causal self-attention
        if self.flash and attn_bias is None:
            y = torch.nn.functional.scaled_dot_product_attention(
                q, k, v, attn_mask=None,
                dropout_p=self.dropout if self.training else 0,
                is_causal=True
            )
        elif self.flash:
            y = torch.nn.functional.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_bias,
                dropout_p=self.dropout if self.training else 0,
                is_causal=False
            )
        else:
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
            if attn_bias is not None:
                att = att + attn_bias
            else:
                att = att.masked_fill(self.bias[:, :, :T, :T] == 0, float('-inf'))
            att = F.softmax(att, dim=-1)
            att = self.attn_dropout(att)
            y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)

        # output projection
        y = self.resid_dropout(self.c_proj(y))
        return y


class MLP(nn.Module):

    def __init__(self, config, ffn_multiplier=4):
        super().__init__()
        ffn_size = ffn_multiplier * config.n_embd
        self.c_fc = nn.Linear(config.n_embd, ffn_size, bias=config.bias)
        self.gelu = nn.GELU()
        self.c_proj = nn.Linear(ffn_size, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x


class MoE(nn.Module):
    """
    Mixture of Experts (MoE) module.
    Replaces wide FFN with multiple expert FFNs to maintain same parameter count.
    """

    def __init__(self, config, num_experts_per_token, expert_multiplier):
        super().__init__()
        self.num_experts = config.num_moe_experts
        self.num_experts_per_token = num_experts_per_token
        self.n_embd = config.n_embd
        
        self.router = nn.Linear(config.n_embd, config.num_moe_experts, bias=config.bias)
        self.experts = nn.ModuleList([
            MLP(config, ffn_multiplier=expert_multiplier) for _ in range(config.num_moe_experts)
        ])
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        B, T, C = x.size()
        
        router_logits = self.router(x)
        router_probs = F.softmax(router_logits, dim=-1)
        topk_probs, topk_indices = torch.topk(router_probs, self.num_experts_per_token, dim=-1)
        topk_probs = topk_probs / (topk_probs.sum(dim=-1, keepdim=True) + 1e-8)
        
        output = torch.zeros_like(x)
        x_flat = x.view(-1, C)
        topk_indices_flat = topk_indices.view(-1, self.num_experts_per_token)
        topk_probs_flat = topk_probs.view(-1, self.num_experts_per_token)
        output_flat = output.view(-1, C)
        
        for k in range(self.num_experts_per_token):
            expert_idx = topk_indices_flat[:, k]
            expert_weights = topk_probs_flat[:, k]
            
            unique_experts = torch.unique(expert_idx)
            for expert_id in unique_experts:
                expert_id_val = expert_id.item()
                if expert_id_val < 0 or expert_id_val >= self.num_experts:
                    continue
                
                mask = (expert_idx == expert_id)
                if mask.any():
                    expert_input = x_flat[mask]
                    expert_weight = expert_weights[mask]
                    expert_output = self.experts[expert_id_val](expert_input)
                    output_flat[mask] += (expert_weight.unsqueeze(-1) * expert_output)
        
        output = output_flat.view(B, T, C)
        output = self.dropout(output)
        return output


class Block(nn.Module):

    def __init__(self, config, ffn_multiplier=4, use_moe=False, num_experts_per_token=None, expert_multiplier=None):
        super().__init__()
        self.ln_1 = LayerNorm(config.n_embd, bias=config.bias)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = LayerNorm(config.n_embd, bias=config.bias)
        if use_moe:
            assert num_experts_per_token is not None
            assert expert_multiplier is not None
            self.mlp = MoE(config, num_experts_per_token=num_experts_per_token, expert_multiplier=expert_multiplier)
        else:
            self.mlp = MLP(config, ffn_multiplier=ffn_multiplier)

    def forward(self, x, time_values: Optional[torch.Tensor] = None):
        x = x + self.attn(self.ln_1(x), time_values=time_values)
        x = x + self.mlp(self.ln_2(x))
        return x


@dataclass
class GPTConfig:
    block_size: int = 1024  # Maximum sequence length (for attention mask buffer)
    vocab_size: int = 50304
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    dropout: float = 0.0
    bias: bool = True
    use_relative_attention_bias: bool = False
    relative_attention_distance_buckets: Optional[List[int]] = None
    relative_attention_time_buckets: Optional[List[float]] = None
    wide_ffn_layers: Optional[List[int]] = None
    
    # Mixture of Experts (MoE) configuration
    num_moe_experts: int = 8
    num_experts_per_token: Optional[int] = None

    # Continuous features count
    num_cont_features: int = 0

    # Discrete auxiliary vocab sizes
    team_vocab_size: int = 0
    team_season_vocab_size: int = 0
    player_vocab_size: int = 0
    position_vocab_size: int = 0

    # Discrete auxiliary head controls
    discrete_input_heads: Optional[List[str]] = None
    discrete_output_heads: Optional[List[str]] = None
    use_active_lineup_context: bool = False
    use_spatial_context: bool = False
    use_team_season_context: bool = False
    team_season_alpha: float = 0.1

    # Foundation model loss weights
    loss_event_weight: float = 1.0
    loss_delta_t_weight: float = 0.0
    loss_soft_condition_weight: float = 0.0
    loss_team_weight: float = 1.0
    loss_player_weight: float = 1.0
    loss_position_weight: float = 1.0
    loss_loc_weight: float = 0.0
    loss_under_pressure_weight: float = 0.0
    loss_possession_change_weight: float = 0.0
    
    # Delta-t regression parameters
    delta_t_epsilon: float = 1e-3
    delta_t_huber_delta: float = 1.0
    delta_t_tiny_threshold: float = 1e-2
    loss_delta_t_tiny_weight: float = 1.0
    loc_huber_delta: float = 1.0

    # Sequence identification task
    loss_seq_id_weight: float = 0.0
    # Lightweight token embedding for the seq_id discriminator (separate from
    # the main wte so the discriminator does not share weights with the
    # generator). 0 disables the token-embedding channel.
    seq_id_tok_embd_dim: int = 32
    # Token ids that correspond to scoring goals (shot__goal, shot_penalty__goal,
    # own_goal). Used by the seq_id discriminator's goal_rate feature. None
    # disables that channel.
    goal_token_ids: Optional[List[int]] = None

    # Half-end prediction head: weight for the auxiliary loss that asks the
    # model to predict whether the current event is the final one in a half.
    loss_half_end_weight: float = 0.0


class GPT(nn.Module):

    def __init__(self, config):
        super().__init__()
        assert config.vocab_size is not None
        assert config.block_size is not None
        self.config = config

        wide_ffn_layers = config.wide_ffn_layers if config.wide_ffn_layers is not None else []
        
        # MoE configuration
        if len(wide_ffn_layers) > 0 and config.num_moe_experts > 0:
            wide_ffn_hidden = 16 * config.n_embd
            assert wide_ffn_hidden % config.num_moe_experts == 0
            expert_multiplier = wide_ffn_hidden // config.num_moe_experts // config.n_embd
            assert expert_multiplier > 0
            num_experts_per_token = config.num_experts_per_token or 2
        else:
            num_experts_per_token = None
            expert_multiplier = None
        
        # Create blocks
        blocks = []
        for layer_idx in range(config.n_layer):
            if layer_idx in wide_ffn_layers:
                if config.num_moe_experts > 0:
                    blocks.append(Block(config, use_moe=True, num_experts_per_token=num_experts_per_token, expert_multiplier=expert_multiplier))
                else:
                    blocks.append(Block(config, ffn_multiplier=16))
            else:
                blocks.append(Block(config, ffn_multiplier=4))

        # Transformer modules
        self.transformer = nn.ModuleDict({
            'wte': nn.Embedding(config.vocab_size, config.n_embd),
            'drop': nn.Dropout(config.dropout),
            'h': nn.ModuleList(blocks),
            'ln_f': LayerNorm(config.n_embd, bias=config.bias),
        })
        
        # Continuous features -> embedding MLP
        if config.num_cont_features > 0:
            self.cont_mlp = nn.Sequential(
                nn.Linear(config.num_cont_features, config.n_embd),
                nn.ReLU(),
                nn.Linear(config.n_embd, config.n_embd),
            )
        else:
            self.cont_mlp = None

        # Discrete input embeddings (optional)
        input_heads = set(config.discrete_input_heads or [])
        output_heads = set(config.discrete_output_heads or [])
        self.discrete_input_heads = input_heads
        self.discrete_output_heads = output_heads
        self.use_active_lineup_context = bool(getattr(config, "use_active_lineup_context", False))
        self.use_spatial_context = bool(getattr(config, "use_spatial_context", False))
        self.use_team_season_context = bool(getattr(config, "use_team_season_context", False))
        self.team_season_alpha = float(getattr(config, "team_season_alpha", 0.1))

        self.team_embed = (
            nn.Embedding(config.team_vocab_size, config.n_embd)
            if "team" in input_heads and config.team_vocab_size > 0
            else None
        )
        self.home_away_embed = (
            nn.Embedding(3, config.n_embd)
            if "team" in input_heads and config.team_vocab_size > 0
            else None
        )
        self.team_season_embed = (
            nn.Embedding(config.team_season_vocab_size, config.n_embd)
            if self.use_team_season_context and config.team_season_vocab_size > 0
            else None
        )
        self.player_embed = (
            nn.Embedding(config.player_vocab_size, config.n_embd)
            if "player" in input_heads and config.player_vocab_size > 0
            else None
        )
        self.position_embed = (
            nn.Embedding(config.position_vocab_size, config.n_embd)
            if "position" in input_heads and config.position_vocab_size > 0
            else None
        )

        self.active_player_embed = None
        self.active_lineup_context_mlp = None
        if self.use_active_lineup_context and config.player_vocab_size > 0:
            if self.player_embed is not None:
                self.active_player_embed = self.player_embed
            else:
                self.active_player_embed = nn.Embedding(config.player_vocab_size, config.n_embd)
            self.active_lineup_context_mlp = nn.Sequential(
                nn.Linear(3 * config.n_embd, config.n_embd, bias=config.bias),
                nn.ReLU(),
                nn.Linear(config.n_embd, config.n_embd, bias=config.bias),
            )

        self.spatial_point_mlp = None
        self.spatial_context_mlp = None
        if self.use_spatial_context:
            self.spatial_point_mlp = nn.Sequential(
                nn.Linear(2, config.n_embd, bias=config.bias),
                nn.ReLU(),
                nn.Linear(config.n_embd, config.n_embd, bias=config.bias),
            )
            self.spatial_context_mlp = nn.Sequential(
                nn.Linear(3 * config.n_embd + 2, config.n_embd, bias=config.bias),
                nn.ReLU(),
                nn.Linear(config.n_embd, config.n_embd, bias=config.bias),
            )
        
        # Main prediction head
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.transformer.wte.weight = self.lm_head.weight  # Weight tying
        self.event_condition_embed = nn.Embedding(config.vocab_size, config.n_embd)

        # Foundation model prediction heads
        self.delta_t_head = nn.Linear(config.n_embd, 1) if config.loss_delta_t_weight > 0 else None
        self.delta_t_tiny_head = nn.Linear(config.n_embd, 1) if config.loss_delta_t_weight > 0 else None
        self.team_head = (
            nn.Linear(config.n_embd, config.team_vocab_size, bias=False)
            if "team" in output_heads and config.team_vocab_size > 0
            else None
        )
        self.player_head = (
            nn.Linear(config.n_embd, config.player_vocab_size, bias=False)
            if "player" in output_heads and config.player_vocab_size > 0
            else None
        )
        self.position_head = (
            nn.Linear(config.n_embd, config.position_vocab_size, bias=False)
            if "position" in output_heads and config.position_vocab_size > 0
            else None
        )
        self.loc_head = nn.Linear(config.n_embd, 2) if config.loss_loc_weight > 0 else None
        self.under_pressure_head = (
            nn.Linear(config.n_embd, 1) if config.loss_under_pressure_weight > 0 else None
        )
        self.possession_change_head = (
            nn.Linear(config.n_embd, 1) if config.loss_possession_change_weight > 0 else None
        )
        # Lightweight seq_id discriminator — completely separate from the
        # transformer. Per-position features = [delta_t | token_emb] are pooled
        # with a learned attention query, then concatenated with a projected
        # goal-rate scalar before the final logit. Because it has its own
        # token embedding (seq_id_tok_emb), the discriminator does not share
        # weights with the generator and is cheap to train.
        if config.loss_seq_id_weight > 0:
            self.seq_id_tok_emb = (
                nn.Embedding(config.vocab_size, config.seq_id_tok_embd_dim)
                if config.seq_id_tok_embd_dim > 0
                else None
            )
            seq_id_pos_dim = 1 + (config.seq_id_tok_embd_dim if config.seq_id_tok_embd_dim > 0 else 0)
            self.seq_id_attn_query = nn.Linear(seq_id_pos_dim, 1, bias=False)
            self.seq_id_goal_proj = nn.Linear(1, seq_id_pos_dim, bias=True)
            self.seq_id_head = nn.Linear(seq_id_pos_dim * 2, 1, bias=True)
        else:
            self.seq_id_tok_emb = None
            self.seq_id_attn_query = None
            self.seq_id_goal_proj = None
            self.seq_id_head = None

        # Half-end prediction head: given cumulative elapsed time at each
        # position, predict whether the event is the final one in its half.
        # Single scalar input → single logit; intentionally tiny.
        self.half_end_head = (
            nn.Linear(1, 1, bias=True) if config.loss_half_end_weight > 0 else None
        )

        # Initialize weights
        self.apply(self._init_weights)
        # Zero-init new context projections so old checkpoints/behavior are preserved at start.
        if self.active_lineup_context_mlp is not None:
            nn.init.zeros_(self.active_lineup_context_mlp[-1].weight)
            if self.active_lineup_context_mlp[-1].bias is not None:
                nn.init.zeros_(self.active_lineup_context_mlp[-1].bias)
        if self.spatial_context_mlp is not None:
            nn.init.zeros_(self.spatial_context_mlp[-1].weight)
            if self.spatial_context_mlp[-1].bias is not None:
                nn.init.zeros_(self.spatial_context_mlp[-1].bias)
        if self.team_season_embed is not None:
            nn.init.zeros_(self.team_season_embed.weight)
        if self.seq_id_tok_emb is not None:
            nn.init.zeros_(self.seq_id_tok_emb.weight)
        if self.seq_id_attn_query is not None:
            nn.init.zeros_(self.seq_id_attn_query.weight)
        if self.seq_id_goal_proj is not None:
            nn.init.zeros_(self.seq_id_goal_proj.weight)
            nn.init.zeros_(self.seq_id_goal_proj.bias)
        if self.seq_id_head is not None:
            nn.init.zeros_(self.seq_id_head.weight)
            nn.init.zeros_(self.seq_id_head.bias)
        if self.half_end_head is not None:
            nn.init.zeros_(self.half_end_head.weight)
            nn.init.zeros_(self.half_end_head.bias)
        for pn, p in self.named_parameters():
            if pn.endswith('c_proj.weight'):
                torch.nn.init.normal_(p, mean=0.0, std=0.02/math.sqrt(2 * config.n_layer))

        print("number of parameters: %.2fM" % (self.get_num_params()/1e6,))

    def get_num_params(self):
        """Return the number of parameters in the model."""
        return sum(p.numel() for p in self.parameters())

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    @staticmethod
    def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # values: (..., K, D), mask: (..., K)
        weights = mask.to(dtype=values.dtype).unsqueeze(-1)
        denom = weights.sum(dim=-2).clamp(min=1.0)
        return (values * weights).sum(dim=-2) / denom

    @staticmethod
    def _select_own_opp(
        home_vec: torch.Tensor,
        away_vec: torch.Tensor,
        home_away_ids: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if home_away_ids is None:
            zeros = torch.zeros_like(home_vec)
            return zeros, zeros
        home_mask = (home_away_ids == 1).unsqueeze(-1)
        away_mask = (home_away_ids == 2).unsqueeze(-1)
        zeros = torch.zeros_like(home_vec)
        own_vec = torch.where(home_mask, home_vec, torch.where(away_mask, away_vec, zeros))
        opp_vec = torch.where(home_mask, away_vec, torch.where(away_mask, home_vec, zeros))
        return own_vec, opp_vec

    @staticmethod
    def _masked_cross_entropy(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        labels_flat = labels.view(-1)
        valid = labels_flat != -1
        if not valid.any():
            return logits.sum() * 0.0
        return F.cross_entropy(
            logits.view(-1, logits.size(-1)),
            labels_flat,
            ignore_index=-1,
        )

    def _expand_active_team_ids(self, active_team_ids: torch.Tensor, seq_len: int) -> torch.Tensor:
        if active_team_ids.dim() == 2:
            active_team_ids = active_team_ids.unsqueeze(1).expand(-1, seq_len, -1)
        if active_team_ids.dim() != 3 or active_team_ids.size(1) != seq_len or active_team_ids.size(2) != 2:
            raise ValueError(
                "active_team_ids must have shape (batch, 2) or (batch, seq_len, 2), "
                f"got {tuple(active_team_ids.shape)}."
            )
        return torch.clamp(active_team_ids, 0, self.config.team_vocab_size - 1)

    def restrict_team_logits(
        self,
        team_logits: Optional[torch.Tensor],
        active_team_ids: Optional[torch.Tensor],
    ) -> Optional[torch.Tensor]:
        if team_logits is None:
            return None
        if active_team_ids is None:
            raise ValueError("active_team_ids are required when the team head is active.")
        expanded_active_team_ids = self._expand_active_team_ids(
            active_team_ids.to(device=team_logits.device, dtype=torch.long),
            team_logits.size(1),
        )
        return torch.gather(team_logits, dim=-1, index=expanded_active_team_ids)

    def remap_team_labels(
        self,
        labels_team: torch.Tensor,
        active_team_ids: torch.Tensor,
    ) -> torch.Tensor:
        expanded_active_team_ids = self._expand_active_team_ids(
            active_team_ids.to(device=labels_team.device, dtype=torch.long),
            labels_team.size(1),
        )
        remapped_labels = torch.full_like(labels_team, -1)
        first_match = labels_team == expanded_active_team_ids[..., 0]
        second_match = (labels_team == expanded_active_team_ids[..., 1]) & ~first_match
        remapped_labels[first_match] = 0
        remapped_labels[second_match] = 1
        return remapped_labels

    def forward(
        self,
        idx,
        targets=None,
        cont_features=None,
        time_values=None,
        labels_delta_t=None,
        inputs_team=None,
        inputs_team_season=None,
        inputs_home_away=None,
        inputs_player=None,
        inputs_position=None,
        labels_team=None,
        active_team_ids=None,
        labels_player=None,
        labels_position=None,
        labels_loc=None,
        labels_under_pressure=None,
        labels_possession_change=None,
        labels_seq_id=None,
        detach_seq_id: bool = False,
        delta_t_raw=None,
        labels_half_end=None,
        cumulative_delta_t=None,
        lineup_home_player_ids=None,
        lineup_away_player_ids=None,
        lineup_home_mask=None,
        lineup_away_mask=None,
        spatial_home_xy=None,
        spatial_away_xy=None,
        spatial_home_mask=None,
        spatial_away_mask=None,
        attention_mask=None,
        return_aux_predictions: bool = False,
    ):
        device = idx.device
        b, t = idx.size()

        # Validate indices
        if idx.max() >= self.config.vocab_size:
            idx = torch.clamp(idx, 0, self.config.vocab_size - 1)
        
        # Token embeddings
        x = self.transformer.wte(idx)

        # Add continuous features (includes time features for ordering)
        if self.cont_mlp is not None and cont_features is not None:
            x = x + self.cont_mlp(cont_features)
        if time_values is not None:
            time_values = time_values.to(device=device, dtype=torch.float32)

        # Add discrete auxiliary inputs (if enabled)
        if self.team_embed is not None:
            if inputs_team is None:
                inputs_team = torch.zeros_like(idx)
            inputs_team = torch.clamp(inputs_team, 0, self.config.team_vocab_size - 1)
            x = x + self.team_embed(inputs_team)
        if self.team_season_embed is not None:
            if inputs_team_season is None:
                inputs_team_season = torch.zeros_like(idx)
            inputs_team_season = torch.clamp(
                inputs_team_season,
                min=0,
                max=self.config.team_season_vocab_size - 1,
            )
            x = x + self.team_season_alpha * self.team_season_embed(inputs_team_season)
        if self.home_away_embed is not None:
            if inputs_home_away is None:
                inputs_home_away = torch.zeros_like(idx)
            inputs_home_away = torch.clamp(inputs_home_away, 0, 2)
            x = x + self.home_away_embed(inputs_home_away)
        if self.player_embed is not None:
            if inputs_player is None:
                inputs_player = torch.zeros_like(idx)
            inputs_player = torch.clamp(inputs_player, 0, self.config.player_vocab_size - 1)
            x = x + self.player_embed(inputs_player)
        if self.position_embed is not None:
            if inputs_position is None:
                inputs_position = torch.zeros_like(idx)
            inputs_position = torch.clamp(inputs_position, 0, self.config.position_vocab_size - 1)
            x = x + self.position_embed(inputs_position)

        if (
            self.use_active_lineup_context
            and self.active_player_embed is not None
            and self.active_lineup_context_mlp is not None
            and lineup_home_player_ids is not None
            and lineup_away_player_ids is not None
        ):
            home_ids = torch.clamp(
                lineup_home_player_ids.to(device=device, dtype=torch.long),
                min=0,
                max=max(self.config.player_vocab_size - 1, 0),
            )
            away_ids = torch.clamp(
                lineup_away_player_ids.to(device=device, dtype=torch.long),
                min=0,
                max=max(self.config.player_vocab_size - 1, 0),
            )
            home_mask = (
                lineup_home_mask.to(device=device).float()
                if lineup_home_mask is not None
                else torch.ones_like(home_ids, dtype=torch.float32, device=device)
            )
            away_mask = (
                lineup_away_mask.to(device=device).float()
                if lineup_away_mask is not None
                else torch.ones_like(away_ids, dtype=torch.float32, device=device)
            )
            home_player_vec = self._masked_mean(self.active_player_embed(home_ids), home_mask)
            away_player_vec = self._masked_mean(self.active_player_embed(away_ids), away_mask)
            own_player_vec, opp_player_vec = self._select_own_opp(
                home_player_vec,
                away_player_vec,
                inputs_home_away,
            )
            lineup_context = torch.cat(
                [own_player_vec, opp_player_vec, own_player_vec - opp_player_vec],
                dim=-1,
            )
            x = x + self.active_lineup_context_mlp(lineup_context)

        if (
            self.use_spatial_context
            and self.spatial_point_mlp is not None
            and self.spatial_context_mlp is not None
            and spatial_home_xy is not None
            and spatial_away_xy is not None
        ):
            home_xy = spatial_home_xy.to(device=device, dtype=torch.float32)
            away_xy = spatial_away_xy.to(device=device, dtype=torch.float32)
            home_spatial_mask = (
                spatial_home_mask.to(device=device).float()
                if spatial_home_mask is not None
                else torch.ones(home_xy.shape[:-1], device=device, dtype=torch.float32)
            )
            away_spatial_mask = (
                spatial_away_mask.to(device=device).float()
                if spatial_away_mask is not None
                else torch.ones(away_xy.shape[:-1], device=device, dtype=torch.float32)
            )

            home_spatial_vec = self._masked_mean(self.spatial_point_mlp(home_xy), home_spatial_mask)
            away_spatial_vec = self._masked_mean(self.spatial_point_mlp(away_xy), away_spatial_mask)
            own_spatial_vec, opp_spatial_vec = self._select_own_opp(
                home_spatial_vec,
                away_spatial_vec,
                inputs_home_away,
            )
            if inputs_home_away is None:
                own_count = torch.zeros(home_spatial_mask.shape[:2], dtype=torch.float32, device=device)
                opp_count = torch.zeros(home_spatial_mask.shape[:2], dtype=torch.float32, device=device)
            else:
                own_count = torch.where(
                    (inputs_home_away == 1),
                    home_spatial_mask.mean(dim=-1),
                    torch.where(
                        (inputs_home_away == 2),
                        away_spatial_mask.mean(dim=-1),
                        torch.zeros_like(inputs_home_away, dtype=torch.float32),
                    ),
                )
                opp_count = torch.where(
                    (inputs_home_away == 1),
                    away_spatial_mask.mean(dim=-1),
                    torch.where(
                        (inputs_home_away == 2),
                        home_spatial_mask.mean(dim=-1),
                        torch.zeros_like(inputs_home_away, dtype=torch.float32),
                    ),
                )
            spatial_context = torch.cat(
                [
                    own_spatial_vec,
                    opp_spatial_vec,
                    own_spatial_vec - opp_spatial_vec,
                    own_count.unsqueeze(-1),
                    opp_count.unsqueeze(-1),
                ],
                dim=-1,
            )
            has_spatial = ((home_spatial_mask.sum(dim=-1) + away_spatial_mask.sum(dim=-1)) > 0).float().unsqueeze(-1)
            x = x + has_spatial * self.spatial_context_mlp(spatial_context)

        x = self.transformer.drop(x)

        # Forward through transformer blocks
        for block in self.transformer.h:
            x = block(x, time_values=time_values)
        x = self.transformer.ln_f(x)

        # Compute event logits
        logits_event = self.lm_head(x)
        pred_event_ids = logits_event.argmax(dim=-1)

        if targets is not None:
            if targets.max() >= self.config.vocab_size:
                targets = torch.clamp(targets, -1, self.config.vocab_size - 1)
            cond_event_ids = torch.where(targets >= 0, targets, pred_event_ids)
        else:
            cond_event_ids = pred_event_ids
        cond_event_ids = torch.clamp(cond_event_ids, 0, self.config.vocab_size - 1)

        # Hard event conditioning (teacher forcing in training) and soft conditioning
        # (from event probabilities) for auxiliary-head training.
        x_hard = x + self.event_condition_embed(cond_event_ids)
        soft_event_emb = F.softmax(logits_event, dim=-1) @ self.event_condition_embed.weight
        x_soft = x + soft_event_emb

        aux_predictions = {} if return_aux_predictions else None
        pred_log_delta_t = None
        pred_delta_t_tiny_logits = None
        if self.delta_t_head is not None and (labels_delta_t is not None or return_aux_predictions):
            pred_log_delta_t = self.delta_t_head(x_hard)[..., 0]
            pred_delta_t_tiny_logits = self.delta_t_tiny_head(x_hard)[..., 0]
            if return_aux_predictions:
                epsilon = self.config.delta_t_epsilon
                tiny_threshold = self.config.delta_t_tiny_threshold
                tiny_value = tiny_threshold * 0.5
                non_tiny_delta_t = torch.clamp(torch.exp(pred_log_delta_t) - epsilon, min=0.0)
                tiny_prob = torch.sigmoid(pred_delta_t_tiny_logits)
                aux_predictions["delta_t_log"] = pred_log_delta_t
                aux_predictions["delta_t_non_tiny"] = non_tiny_delta_t
                aux_predictions["delta_t_tiny_logit"] = pred_delta_t_tiny_logits
                aux_predictions["delta_t_tiny_prob"] = tiny_prob
                aux_predictions["delta_t"] = torch.where(
                    tiny_prob >= 0.5,
                    torch.full_like(non_tiny_delta_t, tiny_value),
                    torch.clamp(non_tiny_delta_t, min=tiny_threshold),
                )
        pred_under_pressure_logits = None
        if self.under_pressure_head is not None and (labels_under_pressure is not None or return_aux_predictions):
            pred_under_pressure_logits = self.under_pressure_head(x_hard)[..., 0]
            if return_aux_predictions:
                aux_predictions["under_pressure_logit"] = pred_under_pressure_logits
                aux_predictions["under_pressure_prob"] = torch.sigmoid(pred_under_pressure_logits)
        pred_possession_change_logits = None
        if self.possession_change_head is not None and (labels_possession_change is not None or return_aux_predictions):
            pred_possession_change_logits = self.possession_change_head(x_hard)[..., 0]
            if return_aux_predictions:
                aux_predictions["possession_change_logit"] = pred_possession_change_logits
                aux_predictions["possession_change_prob"] = torch.sigmoid(pred_possession_change_logits)

        total_loss = None
        individual_losses = {}

        if targets is not None:
            # Main event loss
            loss_event = self._masked_cross_entropy(logits_event, targets)
            individual_losses["event"] = loss_event
            total_loss = self.config.loss_event_weight * loss_event

            # Delta_t hurdle loss: tiny-vs-not classification plus non-tiny log regression.
            if self.delta_t_head is not None and labels_delta_t is not None:
                mask = labels_delta_t != -1
                if mask.any():
                    epsilon = self.config.delta_t_epsilon
                    tiny_threshold = self.config.delta_t_tiny_threshold
                    target_delta_t = labels_delta_t[mask]
                    target_is_tiny = (target_delta_t <= tiny_threshold).float()
                    loss_delta_t_tiny = F.binary_cross_entropy_with_logits(
                        pred_delta_t_tiny_logits[mask],
                        target_is_tiny,
                    )
                    individual_losses["delta_t_tiny"] = loss_delta_t_tiny

                    non_tiny_mask = mask & (labels_delta_t > tiny_threshold)
                    loss_delta_t_non_tiny = pred_log_delta_t[mask].new_zeros(())
                    if non_tiny_mask.any():
                        target_log_delta_t = torch.log(labels_delta_t[non_tiny_mask] + epsilon)
                        loss_delta_t_non_tiny = F.huber_loss(
                            pred_log_delta_t[non_tiny_mask],
                            target_log_delta_t,
                            delta=self.config.delta_t_huber_delta,
                        )
                        individual_losses["delta_t_non_tiny"] = loss_delta_t_non_tiny

                    total_loss = total_loss + self.config.loss_delta_t_weight * (
                        loss_delta_t_non_tiny
                        + self.config.loss_delta_t_tiny_weight * loss_delta_t_tiny
                    )

                    if self.config.loss_soft_condition_weight > 0:
                        pred_delta_t_tiny_logits_soft = self.delta_t_tiny_head(x_soft)[..., 0]
                        pred_log_delta_t_soft = self.delta_t_head(x_soft)[..., 0]
                        loss_delta_t_tiny_soft = F.binary_cross_entropy_with_logits(
                            pred_delta_t_tiny_logits_soft[mask],
                            target_is_tiny,
                        )
                        individual_losses["delta_t_tiny_soft"] = loss_delta_t_tiny_soft
                        loss_delta_t_non_tiny_soft = pred_log_delta_t_soft[mask].new_zeros(())
                        if non_tiny_mask.any():
                            target_log_delta_t = torch.log(labels_delta_t[non_tiny_mask] + epsilon)
                            loss_delta_t_non_tiny_soft = F.huber_loss(
                                pred_log_delta_t_soft[non_tiny_mask],
                                target_log_delta_t,
                                delta=self.config.delta_t_huber_delta,
                            )
                            individual_losses["delta_t_non_tiny_soft"] = loss_delta_t_non_tiny_soft
                        total_loss = total_loss + self.config.loss_delta_t_weight * self.config.loss_soft_condition_weight * (
                            loss_delta_t_non_tiny_soft
                            + self.config.loss_delta_t_tiny_weight * loss_delta_t_tiny_soft
                        )

            if self.team_head is not None and labels_team is not None:
                restricted_team_logits = self.restrict_team_logits(
                    self.team_head(x_hard),
                    active_team_ids,
                )
                remapped_team_labels = self.remap_team_labels(labels_team, active_team_ids)
                loss_team = self._masked_cross_entropy(restricted_team_logits, remapped_team_labels)
                individual_losses["team"] = loss_team
                total_loss = total_loss + self.config.loss_team_weight * loss_team

            if self.player_head is not None and labels_player is not None:
                loss_player = self._masked_cross_entropy(self.player_head(x_hard), labels_player)
                individual_losses["player"] = loss_player
                total_loss = total_loss + self.config.loss_player_weight * loss_player

            if self.position_head is not None and labels_position is not None:
                loss_position = self._masked_cross_entropy(self.position_head(x_hard), labels_position)
                individual_losses["position"] = loss_position
                total_loss = total_loss + self.config.loss_position_weight * loss_position

            if self.loc_head is not None and labels_loc is not None:
                pred_loc = self.loc_head(x_hard)
                loc_mask = labels_loc[..., 0] != -1
                if loc_mask.any():
                    loss_loc = F.huber_loss(
                        pred_loc[loc_mask],
                        labels_loc[loc_mask],
                        delta=self.config.loc_huber_delta,
                    )
                    individual_losses["loc"] = loss_loc
                    total_loss = total_loss + self.config.loss_loc_weight * loss_loc

            if self.under_pressure_head is not None and labels_under_pressure is not None:
                pressure_mask = labels_under_pressure != -1
                if pressure_mask.any():
                    loss_under_pressure = F.binary_cross_entropy_with_logits(
                        pred_under_pressure_logits[pressure_mask],
                        labels_under_pressure[pressure_mask].float(),
                    )
                    individual_losses["under_pressure"] = loss_under_pressure
                    total_loss = total_loss + self.config.loss_under_pressure_weight * loss_under_pressure

            if self.possession_change_head is not None and labels_possession_change is not None:
                possession_mask = labels_possession_change != -1
                if possession_mask.any():
                    loss_possession_change = F.binary_cross_entropy_with_logits(
                        pred_possession_change_logits[possession_mask],
                        labels_possession_change[possession_mask].float(),
                    )
                    individual_losses["possession_change"] = loss_possession_change
                    total_loss = total_loss + self.config.loss_possession_change_weight * loss_possession_change

            if self.seq_id_head is not None and labels_seq_id is not None:
                seq_mask = (
                    attention_mask if attention_mask is not None
                    else torch.ones(b, t, device=device)
                )
                mask_bool = seq_mask.bool()

                # ── Per-position features: [delta_t | token_embedding] ───────
                if delta_t_raw is not None:
                    dt = delta_t_raw.to(device=device, dtype=x.dtype)
                else:
                    dt = torch.zeros(b, t, device=device, dtype=x.dtype)
                pos_features = dt.unsqueeze(-1)                                # (B, T, 1)

                if self.seq_id_tok_emb is not None:
                    ids_safe = idx.clamp(0, self.config.vocab_size - 1)
                    tok_emb = self.seq_id_tok_emb(ids_safe).to(dtype=x.dtype)  # (B, T, D)
                    pos_features = torch.cat([pos_features, tok_emb], dim=-1)  # (B, T, pos_dim)

                # ── Learned attention pooling ────────────────────────────────
                attn_scores = self.seq_id_attn_query(pos_features).squeeze(-1)  # (B, T)
                neg_large = torch.finfo(attn_scores.dtype).min
                attn_scores = attn_scores.masked_fill(~mask_bool, neg_large)
                attn_weights = torch.softmax(attn_scores, dim=-1)                # (B, T)
                pooled = (pos_features * attn_weights.unsqueeze(-1)).sum(dim=1)  # (B, pos_dim)

                # ── Goal-rate feature ────────────────────────────────────────
                seq_lengths = seq_mask.float().sum(dim=1).clamp(min=1)
                goal_rate = torch.zeros(b, device=device, dtype=x.dtype)
                goal_ids = getattr(self.config, "goal_token_ids", None)
                if goal_ids:
                    goal_ids_t = torch.as_tensor(goal_ids, device=device, dtype=idx.dtype)
                    hits = (idx.unsqueeze(-1) == goal_ids_t.view(1, 1, -1)).any(dim=-1)
                    goal_count = (hits & mask_bool).float().sum(dim=1)
                    goal_rate = (goal_count / seq_lengths).to(dtype=x.dtype)
                goal_proj = self.seq_id_goal_proj(goal_rate.unsqueeze(-1))      # (B, pos_dim)

                combined = torch.cat([pooled, goal_proj], dim=-1)               # (B, 2*pos_dim)

                # Detach during discriminator warmup so no gradient flows back
                # to seq_id_tok_emb or the attention query.
                if detach_seq_id:
                    combined = combined.detach()

                seq_id_logits = self.seq_id_head(combined).squeeze(-1)          # (B,)
                labels_float = labels_seq_id.float().to(device=device)

                # Discriminator loss: standard BCE on all rows.
                loss_seq_id_disc = F.binary_cross_entropy_with_logits(seq_id_logits, labels_float)
                individual_losses["seq_id"] = loss_seq_id_disc
                total_loss = total_loss + self.config.loss_seq_id_weight * loss_seq_id_disc

                # Generator loss: non-saturating BCE on fake rows only.
                if not detach_seq_id:
                    fake_mask = (labels_seq_id.to(device=device) == 0)
                    if fake_mask.any():
                        loss_seq_id_gen = F.binary_cross_entropy_with_logits(
                            seq_id_logits[fake_mask],
                            torch.ones(fake_mask.sum(), device=device),
                        )
                        individual_losses["seq_id_gen"] = loss_seq_id_gen
                        total_loss = total_loss + self.config.loss_seq_id_weight * loss_seq_id_gen

                # Step-level accuracy for training-time GAN phase control.
                with torch.no_grad():
                    preds = (seq_id_logits > 0).long()
                    individual_losses["seq_id_step_acc"] = (
                        preds == labels_seq_id.to(device=device)
                    ).float().mean()

                if return_aux_predictions:
                    aux_predictions["seq_id_logit"] = seq_id_logits
                    aux_predictions["seq_id_prob"] = torch.sigmoid(seq_id_logits)

            if self.half_end_head is not None and labels_half_end is not None:
                if cumulative_delta_t is not None:
                    cum_dt = cumulative_delta_t.to(device=device, dtype=x.dtype)
                elif delta_t_raw is not None:
                    cum_dt = delta_t_raw.to(device=device, dtype=x.dtype).cumsum(dim=1)
                else:
                    cum_dt = torch.zeros(b, t, device=device, dtype=x.dtype)

                half_end_logits = self.half_end_head(cum_dt.unsqueeze(-1)).squeeze(-1)  # (B, T)
                labels_he = labels_half_end.to(device=device)
                he_mask = labels_he != -1
                if he_mask.any():
                    loss_half_end = F.binary_cross_entropy_with_logits(
                        half_end_logits[he_mask],
                        labels_he.to(dtype=x.dtype)[he_mask],
                    )
                    individual_losses["half_end"] = loss_half_end
                    total_loss = total_loss + self.config.loss_half_end_weight * loss_half_end

                if return_aux_predictions:
                    aux_predictions["half_end_logit"] = half_end_logits
                    aux_predictions["half_end_prob"] = torch.sigmoid(half_end_logits)

        else:
            # inference-time: only return last-step event logits
            logits_event = self.lm_head(x[:, [-1], :])

        if return_aux_predictions:
            return logits_event, total_loss, individual_losses, aux_predictions
        return logits_event, total_loss, individual_losses

    def masked_mean_pool(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        Compute masked mean over sequence dimension for match-level representation.
        
        Args:
            x: (batch, seq_len, embed_dim)
            mask: (batch, seq_len) - 1 for valid tokens, 0 for padding
        
        Returns:
            (batch, embed_dim)
        """
        mask = mask.unsqueeze(-1).float()
        sum_embeddings = (x * mask).sum(dim=1)
        count = mask.sum(dim=1).clamp(min=1)
        return sum_embeddings / count

    def get_match_representation(
        self,
        idx,
        attention_mask=None,
        cont_features=None,
        time_values=None,
        inputs_team=None,
        inputs_home_away=None,
        inputs_player=None,
        inputs_position=None,
        inputs_team_season=None,
    ) -> torch.Tensor:
        """
        Get match-level representation via masked mean pooling.
        
        Returns:
            (batch, embed_dim) - match-level representation for downstream tasks
        """
        device = idx.device
        b, t = idx.size()
        
        if idx.max() >= self.config.vocab_size:
            idx = torch.clamp(idx, 0, self.config.vocab_size - 1)
        
        x = self.transformer.wte(idx)
        
        if self.cont_mlp is not None and cont_features is not None:
            x = x + self.cont_mlp(cont_features)
        if time_values is not None:
            time_values = time_values.to(device=device, dtype=torch.float32)

        if self.team_embed is not None:
            if inputs_team is None:
                inputs_team = torch.zeros_like(idx)
            inputs_team = torch.clamp(inputs_team, 0, self.config.team_vocab_size - 1)
            x = x + self.team_embed(inputs_team)
        if self.team_season_embed is not None:
            if inputs_team_season is None:
                inputs_team_season = torch.zeros_like(idx)
            x = x + self.team_season_alpha * self.team_season_embed(
                torch.clamp(inputs_team_season, 0, self.config.team_season_vocab_size - 1)
            )
        if self.home_away_embed is not None:
            if inputs_home_away is None:
                inputs_home_away = torch.zeros_like(idx)
            inputs_home_away = torch.clamp(inputs_home_away, 0, 2)
            x = x + self.home_away_embed(inputs_home_away)
        if self.player_embed is not None:
            if inputs_player is None:
                inputs_player = torch.zeros_like(idx)
            inputs_player = torch.clamp(inputs_player, 0, self.config.player_vocab_size - 1)
            x = x + self.player_embed(inputs_player)
        if self.position_embed is not None:
            if inputs_position is None:
                inputs_position = torch.zeros_like(idx)
            inputs_position = torch.clamp(inputs_position, 0, self.config.position_vocab_size - 1)
            x = x + self.position_embed(inputs_position)
        
        x = self.transformer.drop(x)
        
        for block in self.transformer.h:
            x = block(x, time_values=time_values)
        x = self.transformer.ln_f(x)
        
        if attention_mask is None:
            attention_mask = torch.ones(b, t, dtype=torch.long, device=device)
        
        return self.masked_mean_pool(x, attention_mask)
        
    def get_layer_embeddings(
        self,
        idx: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        cont_features: Optional[torch.Tensor] = None,
        time_values: Optional[torch.Tensor] = None,
        inputs_team: Optional[torch.Tensor] = None,
        inputs_home_away: Optional[torch.Tensor] = None,
        inputs_player: Optional[torch.Tensor] = None,
        inputs_position: Optional[torch.Tensor] = None,
        inputs_team_season: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Extract hidden states after every transformer block.
    
        Returns:
            Tensor of shape (batch, seq_len, n_layer + 1, n_embd).
            Layer 0 is the input embedding (post-dropout, pre-attention),
            layers 1..n_layer are the outputs of each transformer block.
            The final LayerNorm is applied only to the last layer slot,
            matching what the prediction heads actually see.
        """
        device = idx.device
        b, t = idx.size()
    
        if idx.max() >= self.config.vocab_size:
            idx = torch.clamp(idx, 0, self.config.vocab_size - 1)
    
        x = self.transformer.wte(idx)
    
        if self.cont_mlp is not None and cont_features is not None:
            x = x + self.cont_mlp(cont_features)
        if time_values is not None:
            time_values = time_values.to(device=device, dtype=torch.float32)
    
        if self.team_embed is not None:
            if inputs_team is None:
                inputs_team = torch.zeros_like(idx)
            x = x + self.team_embed(torch.clamp(inputs_team, 0, self.config.team_vocab_size - 1))
        if self.team_season_embed is not None:
            if inputs_team_season is None:
                inputs_team_season = torch.zeros_like(idx)
            x = x + self.team_season_alpha * self.team_season_embed(
                torch.clamp(inputs_team_season, 0, self.config.team_season_vocab_size - 1)
            )
        if self.home_away_embed is not None:
            if inputs_home_away is None:
                inputs_home_away = torch.zeros_like(idx)
            x = x + self.home_away_embed(torch.clamp(inputs_home_away, 0, 2))
        if self.player_embed is not None:
            if inputs_player is None:
                inputs_player = torch.zeros_like(idx)
            x = x + self.player_embed(torch.clamp(inputs_player, 0, self.config.player_vocab_size - 1))
        if self.position_embed is not None:
            if inputs_position is None:
                inputs_position = torch.zeros_like(idx)
            x = x + self.position_embed(torch.clamp(inputs_position, 0, self.config.position_vocab_size - 1))
    
        x = self.transformer.drop(x)
    
        # Collect layer outputs: index 0 = input embedding
        layers = [x]
        for i, block in enumerate(self.transformer.h):
            x = block(x, time_values=time_values)
            # Apply final LayerNorm only on the last block output
            layers.append(self.transformer.ln_f(x) if i == len(self.transformer.h) - 1 else x)
    
        # Stack -> (batch, seq_len, n_layer + 1, n_embd)
        return torch.stack(layers, dim=2)

    def configure_optimizers(self, weight_decay, learning_rate, betas, device_type):
        param_dict = {pn: p for pn, p in self.named_parameters() if p.requires_grad}
        decay_params = [p for n, p in param_dict.items() if p.dim() >= 2]
        nodecay_params = [p for n, p in param_dict.items() if p.dim() < 2]
        optim_groups = [
            {'params': decay_params, 'weight_decay': weight_decay},
            {'params': nodecay_params, 'weight_decay': 0.0}
        ]
        num_decay_params = sum(p.numel() for p in decay_params)
        num_nodecay_params = sum(p.numel() for p in nodecay_params)
        print(f"num decayed parameter tensors: {len(decay_params)}, with {num_decay_params:,} parameters")
        print(f"num non-decayed parameter tensors: {len(nodecay_params)}, with {num_nodecay_params:,} parameters")
        
        fused_available = 'fused' in inspect.signature(torch.optim.AdamW).parameters
        use_fused = fused_available and device_type == 'cuda'
        extra_args = dict(fused=True) if use_fused else dict()
        optimizer = torch.optim.AdamW(optim_groups, lr=learning_rate, betas=betas, **extra_args)
        print(f"using fused AdamW: {use_fused}")
        return optimizer

    def estimate_mfu(self, fwdbwd_per_iter, dt):
        """Estimate model flops utilization (MFU) in units of A100 bfloat16 peak FLOPS."""
        N = self.get_num_params()
        cfg = self.config
        L, H, Q, T = cfg.n_layer, cfg.n_head, cfg.n_embd//cfg.n_head, cfg.block_size
        flops_per_token = 6*N + 12*L*H*Q*T
        flops_per_fwdbwd = flops_per_token * T
        flops_per_iter = flops_per_fwdbwd * fwdbwd_per_iter
        flops_achieved = flops_per_iter * (1.0/dt)
        flops_promised = 312e12
        mfu = flops_achieved / flops_promised
        return mfu

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        """
        Take a conditioning sequence and complete it max_new_tokens times.
        """
        for _ in range(max_new_tokens):
            idx_cond = idx if idx.size(1) <= self.config.block_size else idx[:, -self.config.block_size:]
            logits, _, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('Inf')
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx
