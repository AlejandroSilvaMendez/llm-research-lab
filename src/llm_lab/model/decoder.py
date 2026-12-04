"""Causal decoder-only Transformer with a tied vocabulary projection."""

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from .config import DecoderConfig


@dataclass(frozen=True, slots=True)
class DecoderOutput:
    logits: Tensor
    loss: Tensor | None = None
    target_count: Tensor | None = None


def apply_rope(values: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Rotate adjacent feature pairs in FP32 and return the input dtype."""
    even, odd = values[..., ::2].float(), values[..., 1::2].float()
    cos, sin = cos.float(), sin.float()
    rotated = torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1)
    return rotated.flatten(-2).to(values.dtype)


class CausalAttention(nn.Module):
    def __init__(self, config: DecoderConfig):
        super().__init__()
        self.heads = config.heads
        self.head_dim = config.head_dim
        self.dropout = config.dropout
        self.backend = SDPBackend.MATH
        self.qkv = nn.Linear(config.d_model, 3 * config.d_model, bias=False)
        self.out = nn.Linear(config.d_model, config.d_model, bias=False)

    def forward(self, hidden, cos, sin, mask):
        batch, length, width = hidden.shape
        projected = self.qkv(hidden).view(batch, length, 3, self.heads, self.head_dim)
        query, key, value = projected.permute(2, 0, 3, 1, 4).unbind(0)
        # MATH is the only SDPA kernel that runs on the validated HIP build, and pinning it
        # keeps CPU and GPU on the same documented path.
        with sdpa_kernel(self.backend):
            attended = F.scaled_dot_product_attention(
                apply_rope(query, cos, sin),
                apply_rope(key, cos, sin),
                value,
                attn_mask=mask,
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=mask is None,
            )
        return self.out(attended.transpose(1, 2).reshape(batch, length, width))


class SwiGLU(nn.Module):
    def __init__(self, config: DecoderConfig):
        super().__init__()
        self.gate = nn.Linear(config.d_model, config.d_ff, bias=False)
        self.up = nn.Linear(config.d_model, config.d_ff, bias=False)
        self.down = nn.Linear(config.d_ff, config.d_model, bias=False)

    def forward(self, hidden):
        return self.down(F.silu(self.gate(hidden)) * self.up(hidden))


class Block(nn.Module):
    def __init__(self, config: DecoderConfig):
        super().__init__()
        self.attention_norm = nn.RMSNorm(config.d_model, eps=config.rms_epsilon)
        self.feedforward_norm = nn.RMSNorm(config.d_model, eps=config.rms_epsilon)
        self.attention = CausalAttention(config)
        self.feedforward = SwiGLU(config)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, hidden, cos, sin, mask):
        hidden = hidden + self.dropout(self.attention(self.attention_norm(hidden), cos, sin, mask))
        return hidden + self.dropout(self.feedforward(self.feedforward_norm(hidden)))


class Decoder(nn.Module):
    def __init__(
        self, config: DecoderConfig, *, device=None, dtype: torch.dtype = torch.float32,
        causal_padding: bool = False, attention_backend=SDPBackend.MATH,
    ):
        super().__init__()
        if not dtype.is_floating_point:
            raise ValueError("Decoder parameters require a floating-point dtype")
        self.config = config
        self.causal_padding = causal_padding
        if attention_backend != SDPBackend.MATH and not causal_padding:
            raise ValueError("An experimental attention backend requires causal trailing padding")
        # Constructor defaults are overwritten below, and do not consume caller RNG state.
        with torch.random.fork_rng(devices=[]):
            self.embedding = nn.Embedding(
                config.vocab_size, config.d_model, padding_idx=config.pad_id
            )
            self.blocks = nn.ModuleList(Block(config) for _ in range(config.layers))
            self.final_norm = nn.RMSNorm(config.d_model, eps=config.rms_epsilon)
        for block in self.blocks:
            block.attention.backend = attention_backend
        self._initialize()
        self.to(device=device, dtype=dtype)
        frequency = config.rope_theta ** (
            -torch.arange(0, config.head_dim, 2, dtype=torch.float32, device=device)
            / config.head_dim
        )
        phase = torch.arange(config.max_context, dtype=torch.float32, device=device)
        phase = phase[:, None] * frequency
        self.register_buffer("rope_cos", phase.cos(), persistent=False)
        self.register_buffer("rope_sin", phase.sin(), persistent=False)
        diagonal = torch.eye(config.max_context, dtype=torch.bool, device=device)
        self.register_buffer("diagonal", diagonal, persistent=False)
        self.register_buffer("causal", torch.ones_like(diagonal).tril(), persistent=False)

    @torch.no_grad()
    def _initialize(self):
        generator = torch.Generator(device="cpu").manual_seed(self.config.seed)
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, std=self.config.init_std, generator=generator)
            elif isinstance(module, nn.RMSNorm):
                nn.init.ones_(module.weight)
        residual_std = self.config.init_std / math.sqrt(2 * self.config.layers)
        for block in self.blocks:
            nn.init.normal_(block.attention.out.weight, std=residual_std, generator=generator)
            nn.init.normal_(block.feedforward.down.weight, std=residual_std, generator=generator)
        self.embedding.weight[self.config.pad_id].zero_()

    @property
    def output_weight(self):
        return self.embedding.weight

    def _padding(self, input_ids):
        config = self.config
        valid = input_ids.ne(config.pad_id)
        left, right = input_ids[:, :-1], input_ids[:, 1:]
        flags = torch.stack(
            (
                ((input_ids < 0) | (input_ids >= config.vocab_size)).any(),
                input_ids.eq(config.reserved_id).any(),
                (right.eq(config.bos_id) | (left.eq(config.eos_id) & valid[:, 1:])).any(),
                ((~valid[:, :-1]) & valid[:, 1:]).any(),
                (~valid).any(),
            )
        ).tolist()
        invalid, reserved, boundary, non_trailing_pad, has_padding = flags
        if invalid:
            raise ValueError("Input ID outside the configured vocabulary")
        if reserved:
            raise ValueError("Reserved ID is not allowed as input")
        if boundary:
            raise ValueError("Only one document segment per row; BOS/EOS must delimit it")
        if non_trailing_pad:
            raise ValueError("PAD must be trailing")
        return valid, has_padding

    def forward(
        self, input_ids: Tensor, *, compute_loss: bool = False, position_offset: int = 0
    ) -> DecoderOutput:
        if input_ids.ndim != 2 or min(input_ids.shape) == 0 or input_ids.dtype != torch.long:
            raise ValueError("input_ids must be a nonempty [B,T] torch.long tensor")
        length = input_ids.shape[1]
        if (
            type(position_offset) is not int or position_offset < 0
            or position_offset + length > self.config.max_context
        ):
            raise ValueError("Positions exceed the configured context")
        if input_ids.device != self.embedding.weight.device:
            raise ValueError("Inputs and decoder must be on the same device")
        valid, has_padding = self._padding(input_ids)
        mask = None
        if has_padding and not self.causal_padding:
            causal_keys = self.causal[:length, :length] & valid[:, None, None, :]
            # Padded queries attend to their own dummy position. Their logits are masked below.
            mask = torch.where(
                valid[:, None, :, None], causal_keys, self.diagonal[:length, :length]
            )
        positions = slice(position_offset, position_offset + length)
        cos, sin = self.rope_cos[positions], self.rope_sin[positions]
        hidden = self.embedding(input_ids)
        if has_padding:
            hidden = hidden.masked_fill(~valid[..., None], 0)
        for block in self.blocks:
            hidden = block(hidden, cos, sin, mask)
        logits = F.linear(self.final_norm(hidden), self.output_weight)
        if has_padding:
            logits = logits.masked_fill(~valid[..., None], 0)
        if not compute_loss:
            return DecoderOutput(logits=logits)

        targets = input_ids[:, 1:]
        count = targets.ne(self.config.pad_id).sum()
        if length == 1:
            loss = logits[..., 0].float().sum() * 0
        else:
            loss = F.cross_entropy(
                logits[:, :-1].float().reshape(-1, self.config.vocab_size),
                targets.reshape(-1),
                ignore_index=self.config.pad_id,
                reduction="sum",
            ) / count.clamp_min(1)
        return DecoderOutput(logits=logits, loss=loss, target_count=count)
