#!/usr/bin/env python3
"""Pure NumPy autoregressive Transformer (GPT-style) with manual backprop."""

from __future__ import annotations

import argparse
import math
import pickle
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np


class Parameter:
    def __init__(self, data: np.ndarray, name: str, decay: bool = True) -> None:
        self.data = data.astype(np.float32, copy=False)
        self.grad = np.zeros_like(self.data)
        self.name = name
        self.decay = decay

    def zero_grad(self) -> None:
        self.grad.fill(0.0)


class CharTokenizer:
    UNK_TOKEN = "<unk>"

    def __init__(self, vocab: Sequence[str] | None = None) -> None:
        self.vocab: List[str] = []
        self.stoi: Dict[str, int] = {}
        if vocab is not None:
            self._set_vocab(vocab)

    @classmethod
    def from_text(cls, text: str) -> "CharTokenizer":
        chars = sorted(set(text))
        vocab = [cls.UNK_TOKEN] + chars
        return cls(vocab=vocab)

    def _set_vocab(self, vocab: Sequence[str]) -> None:
        self.vocab = list(vocab)
        self.stoi = {ch: i for i, ch in enumerate(self.vocab)}
        if self.UNK_TOKEN not in self.stoi:
            raise ValueError("Tokenizer vocab must contain <unk> token.")

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def encode(self, text: str) -> List[int]:
        unk = self.stoi[self.UNK_TOKEN]
        return [self.stoi.get(ch, unk) for ch in text]

    def decode(self, ids: Sequence[int]) -> str:
        out: List[str] = []
        for token_id in ids:
            if token_id < 0 or token_id >= len(self.vocab):
                out.append("?")
                continue
            ch = self.vocab[token_id]
            out.append("?" if ch == self.UNK_TOKEN else ch)
        return "".join(out)


class Embedding:
    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        name: str,
        rng: np.random.Generator,
        init_std: float = 0.02,
        decay: bool = True,
    ) -> None:
        weight = rng.normal(
            loc=0.0, scale=init_std, size=(num_embeddings, embedding_dim)
        ).astype(np.float32)
        self.weight = Parameter(weight, f"{name}.weight", decay=decay)
        self._last_idx: np.ndarray | None = None

    def forward(self, idx: np.ndarray) -> np.ndarray:
        self._last_idx = idx.astype(np.int64, copy=False)
        return self.weight.data[self._last_idx]

    def backward(self, grad_out: np.ndarray) -> None:
        if self._last_idx is None:
            raise RuntimeError("Embedding.backward called before forward.")
        np.add.at(self.weight.grad, self._last_idx, grad_out)

    def parameters(self) -> List[Parameter]:
        return [self.weight]


class Linear:
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        name: str,
        rng: np.random.Generator,
        bias: bool = True,
        init_std: float = 0.02,
    ) -> None:
        w = rng.normal(loc=0.0, scale=init_std, size=(in_dim, out_dim)).astype(
            np.float32
        )
        self.weight = Parameter(w, f"{name}.weight", decay=True)
        self.bias = (
            Parameter(np.zeros(out_dim, dtype=np.float32), f"{name}.bias", decay=False)
            if bias
            else None
        )
        self._last_x: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._last_x = x
        y = x @ self.weight.data
        if self.bias is not None:
            y = y + self.bias.data
        return y

    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        if self._last_x is None:
            raise RuntimeError("Linear.backward called before forward.")

        x = self._last_x
        x_2d = x.reshape(-1, x.shape[-1])
        grad_2d = grad_out.reshape(-1, grad_out.shape[-1])

        self.weight.grad += x_2d.T @ grad_2d
        if self.bias is not None:
            self.bias.grad += np.sum(grad_2d, axis=0)

        grad_x = grad_2d @ self.weight.data.T
        return grad_x.reshape(x.shape)

    def parameters(self) -> List[Parameter]:
        params = [self.weight]
        if self.bias is not None:
            params.append(self.bias)
        return params


class LayerNorm:
    def __init__(self, dim: int, name: str, eps: float = 1e-5) -> None:
        self.gamma = Parameter(np.ones(dim, dtype=np.float32), f"{name}.gamma", decay=False)
        self.beta = Parameter(np.zeros(dim, dtype=np.float32), f"{name}.beta", decay=False)
        self.eps = eps
        self._cache: Tuple[np.ndarray, np.ndarray, np.ndarray, int] | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        mean = np.mean(x, axis=-1, keepdims=True)
        x_centered = x - mean
        var = np.mean(x_centered * x_centered, axis=-1, keepdims=True)
        inv_std = 1.0 / np.sqrt(var + self.eps)
        x_hat = x_centered * inv_std
        out = x_hat * self.gamma.data + self.beta.data
        self._cache = (x_hat, inv_std, x_centered, x.shape[-1])
        return out

    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        if self._cache is None:
            raise RuntimeError("LayerNorm.backward called before forward.")

        x_hat, inv_std, x_centered, n = self._cache
        reduce_axes = tuple(range(grad_out.ndim - 1))

        self.gamma.grad += np.sum(grad_out * x_hat, axis=reduce_axes)
        self.beta.grad += np.sum(grad_out, axis=reduce_axes)

        grad_x_hat = grad_out * self.gamma.data
        grad_var = np.sum(
            grad_x_hat * x_centered * (-0.5) * (inv_std**3), axis=-1, keepdims=True
        )
        grad_mean = np.sum(grad_x_hat * (-inv_std), axis=-1, keepdims=True)
        grad_mean += grad_var * np.mean(-2.0 * x_centered, axis=-1, keepdims=True)

        grad_x = grad_x_hat * inv_std
        grad_x += grad_var * (2.0 / n) * x_centered
        grad_x += grad_mean / n
        return grad_x

    def parameters(self) -> List[Parameter]:
        return [self.gamma, self.beta]


class GELU:
    def __init__(self) -> None:
        self._last_x: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._last_x = x
        c = math.sqrt(2.0 / math.pi)
        u = c * (x + 0.044715 * (x**3))
        return 0.5 * x * (1.0 + np.tanh(u))

    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        if self._last_x is None:
            raise RuntimeError("GELU.backward called before forward.")
        x = self._last_x
        c = math.sqrt(2.0 / math.pi)
        u = c * (x + 0.044715 * (x**3))
        t = np.tanh(u)
        du_dx = c * (1.0 + 3.0 * 0.044715 * (x**2))
        grad = 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t**2) * du_dx
        return grad_out * grad


class MLP:
    def __init__(self, embed_dim: int, name: str, rng: np.random.Generator) -> None:
        hidden = 4 * embed_dim
        self.fc1 = Linear(embed_dim, hidden, f"{name}.fc1", rng)
        self.gelu = GELU()
        self.fc2 = Linear(hidden, embed_dim, f"{name}.fc2", rng)

    def forward(self, x: np.ndarray) -> np.ndarray:
        x = self.fc1.forward(x)
        x = self.gelu.forward(x)
        x = self.fc2.forward(x)
        return x

    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        grad = self.fc2.backward(grad_out)
        grad = self.gelu.backward(grad)
        grad = self.fc1.backward(grad)
        return grad

    def parameters(self) -> List[Parameter]:
        return self.fc1.parameters() + self.fc2.parameters()


# ============================================================================
# Rotary Position Embeddings (RoPE) — Su et al., arXiv:2104.09864
#
# RoPE encodes position by rotating Q and K vectors in 2D subspaces:
#   q_rot = q * cos(m·θ) + rotate_half(q) * sin(m·θ)
# where m is the position index and θ_i = 1 / 10000^(2i/d).
#
# Advantages over learned absolute positions:
#   - Better length generalisation
#   - No parameters to learn
#   - Relative position information is preserved in QK dot products
#   - Used in LLaMA, Mistral, Gemma, and all modern open-weight LLMs
# ============================================================================

def _rope_freqs(seq_len: int, head_dim: int) -> np.ndarray:
    """Precompute cos/sin tables for RoPE.

    Returns:
        freqs: float32 array of shape (seq_len, head_dim) where the first
               head_dim//2 columns are cos values and the rest are sin values.
               (Stored interleaved as cos0, cos0, cos1, cos1, ... sin0, sin0, ...)
    """
    half = head_dim // 2
    theta = 1.0 / (10000.0 ** (np.arange(0, half, dtype=np.float32) / half))
    positions = np.arange(seq_len, dtype=np.float32)[:, None]  # (T, 1)
    freqs = positions * theta[None, :]                          # (T, half)
    cos = np.cos(freqs)  # (T, half)
    sin = np.sin(freqs)  # (T, half)
    # Interleave: each pair (x_{2i}, x_{2i+1}) rotated together
    cos_full = np.repeat(cos, 2, axis=-1)  # (T, head_dim)
    sin_full = np.repeat(sin, 2, axis=-1)  # (T, head_dim)
    return cos_full.astype(np.float32), sin_full.astype(np.float32)


def _rotate_half(x: np.ndarray) -> np.ndarray:
    """Rotate each pair (x1, x2) → (-x2, x1), applied element-wise."""
    # x shape: (..., head_dim); head_dim must be even
    x1 = x[..., ::2]   # even indices
    x2 = x[..., 1::2]  # odd indices
    out = np.empty_like(x)
    out[..., ::2] = -x2
    out[..., 1::2] = x1
    return out


def apply_rope(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    """Apply RoPE rotation to a Q or K tensor.

    Args:
        x:   float32 array (B, n_heads, T, head_dim)
        cos: float32 array (T, head_dim) — from _rope_freqs
        sin: float32 array (T, head_dim) — from _rope_freqs

    Returns:
        Rotated tensor, same shape as x.

    Backward: RoPE is an orthogonal linear transform, so
        grad_x = apply_rope(grad_out, cos, -sin)   (inverse rotation)
    """
    # Broadcast cos/sin to (1, 1, T, head_dim)
    c = cos[None, None, :, :]
    s = sin[None, None, :, :]
    return x * c + _rotate_half(x) * s


class MultiHeadCausalSelfAttention:
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        block_size: int,
        name: str,
        rng: np.random.Generator,
        use_rope: bool = False,
    ) -> None:
        if embed_dim % num_heads != 0:
            raise ValueError("embed_dim must be divisible by num_heads.")

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.block_size = block_size
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.use_rope = use_rope

        # Precompute RoPE tables if requested (no learned parameters)
        if use_rope:
            self._rope_cos, self._rope_sin = _rope_freqs(block_size, self.head_dim)

        self.q_proj = Linear(embed_dim, embed_dim, f"{name}.q_proj", rng)
        self.k_proj = Linear(embed_dim, embed_dim, f"{name}.k_proj", rng)
        self.v_proj = Linear(embed_dim, embed_dim, f"{name}.v_proj", rng)
        self.out_proj = Linear(embed_dim, embed_dim, f"{name}.out_proj", rng)

        self._cache: Dict[str, np.ndarray] = {}

    def forward(self, x: np.ndarray) -> np.ndarray:
        bsz, seq_len, channels = x.shape
        if seq_len > self.block_size:
            raise ValueError(
                f"Sequence length {seq_len} exceeds block_size {self.block_size}."
            )
        if channels != self.embed_dim:
            raise ValueError("Input channel dimension does not match embed_dim.")

        q = self.q_proj.forward(x)
        k = self.k_proj.forward(x)
        v = self.v_proj.forward(x)

        q = q.reshape(bsz, seq_len, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(bsz, seq_len, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(bsz, seq_len, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)

        # Apply RoPE to Q and K (position-dependent rotation; V is unrotated)
        if self.use_rope:
            cos = self._rope_cos[:seq_len]  # (T, head_dim)
            sin = self._rope_sin[:seq_len]
            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)

        scores = np.matmul(q, k.transpose(0, 1, 3, 2)) * self.scale
        mask = np.tril(np.ones((seq_len, seq_len), dtype=np.float32))
        scores = scores * mask[None, None, :, :] + (-1e10) * (1.0 - mask[None, None, :, :])

        scores = scores - np.max(scores, axis=-1, keepdims=True)
        attn = np.exp(scores)
        attn = attn / np.sum(attn, axis=-1, keepdims=True)

        context = np.matmul(attn, v)
        context_merged = context.transpose(0, 2, 1, 3).reshape(bsz, seq_len, channels)
        out = self.out_proj.forward(context_merged)

        self._cache = {
            "q": q,
            "k": k,
            "v": v,
            "attn": attn,
            "mask": mask,
            "shape": np.array([bsz, seq_len, channels], dtype=np.int64),
            "rope_cos": self._rope_cos[:seq_len] if self.use_rope else None,
            "rope_sin": self._rope_sin[:seq_len] if self.use_rope else None,
        }
        return out

    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        if not self._cache:
            raise RuntimeError("Attention.backward called before forward.")

        q = self._cache["q"]
        k = self._cache["k"]
        v = self._cache["v"]
        attn = self._cache["attn"]
        mask = self._cache["mask"]
        bsz, seq_len, channels = self._cache["shape"].tolist()

        grad_context_merged = self.out_proj.backward(grad_out)
        grad_context = grad_context_merged.reshape(
            bsz, seq_len, self.num_heads, self.head_dim
        ).transpose(0, 2, 1, 3)

        grad_attn = np.matmul(grad_context, v.transpose(0, 1, 3, 2))
        grad_v = np.matmul(attn.transpose(0, 1, 3, 2), grad_context)

        grad_scores = attn * (
            grad_attn - np.sum(grad_attn * attn, axis=-1, keepdims=True)
        )
        grad_scores = grad_scores * mask[None, None, :, :]
        grad_raw = grad_scores * self.scale

        grad_q = np.matmul(grad_raw, k)
        grad_k = np.matmul(grad_raw.transpose(0, 1, 3, 2), q)

        # Backward through RoPE: inverse rotation = apply_rope with -sin
        if self.use_rope:
            cos = self._cache["rope_cos"]
            sin = self._cache["rope_sin"]
            grad_q = apply_rope(grad_q, cos, -sin)
            grad_k = apply_rope(grad_k, cos, -sin)

        grad_q = grad_q.transpose(0, 2, 1, 3).reshape(bsz, seq_len, channels)
        grad_k = grad_k.transpose(0, 2, 1, 3).reshape(bsz, seq_len, channels)
        grad_v = grad_v.transpose(0, 2, 1, 3).reshape(bsz, seq_len, channels)

        grad_x = self.q_proj.backward(grad_q)
        grad_x += self.k_proj.backward(grad_k)
        grad_x += self.v_proj.backward(grad_v)
        return grad_x

    def parameters(self) -> List[Parameter]:
        return (
            self.q_proj.parameters()
            + self.k_proj.parameters()
            + self.v_proj.parameters()
            + self.out_proj.parameters()
        )


class TransformerBlock:
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        block_size: int,
        name: str,
        rng: np.random.Generator,
        use_rope: bool = False,
    ) -> None:
        self.ln1 = LayerNorm(embed_dim, f"{name}.ln1")
        self.attn = MultiHeadCausalSelfAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            block_size=block_size,
            name=f"{name}.attn",
            rng=rng,
            use_rope=use_rope,
        )
        self.ln2 = LayerNorm(embed_dim, f"{name}.ln2")
        self.mlp = MLP(embed_dim, f"{name}.mlp", rng)

    def forward(self, x: np.ndarray) -> np.ndarray:
        attn_out = self.attn.forward(self.ln1.forward(x))
        x = x + attn_out
        mlp_out = self.mlp.forward(self.ln2.forward(x))
        x = x + mlp_out
        return x

    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        grad_x = grad_out.copy()

        grad_mlp = self.mlp.backward(grad_out)
        grad_x += self.ln2.backward(grad_mlp)

        grad_attn = self.attn.backward(grad_x)
        grad_input = grad_x + self.ln1.backward(grad_attn)
        return grad_input

    def parameters(self) -> List[Parameter]:
        return (
            self.ln1.parameters()
            + self.attn.parameters()
            + self.ln2.parameters()
            + self.mlp.parameters()
        )


@dataclass
class GPTConfig:
    vocab_size: int
    block_size: int = 64
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128
    use_rope: bool = False  # Use Rotary Position Embeddings (Su et al. 2023)


class GPT:
    def __init__(self, config: GPTConfig, rng: np.random.Generator) -> None:
        if config.n_embd % config.n_head != 0:
            raise ValueError("n_embd must be divisible by n_head.")

        self.config = config
        self.token_embedding = Embedding(
            num_embeddings=config.vocab_size,
            embedding_dim=config.n_embd,
            name="token_embedding",
            rng=rng,
            decay=True,
        )
        # Learned absolute positional embedding (used when use_rope=False)
        self.pos_embedding = Embedding(
            num_embeddings=config.block_size,
            embedding_dim=config.n_embd,
            name="position_embedding",
            rng=rng,
            decay=True,
        )
        self.blocks = [
            TransformerBlock(
                embed_dim=config.n_embd,
                num_heads=config.n_head,
                block_size=config.block_size,
                name=f"blocks.{i}",
                rng=rng,
                use_rope=config.use_rope,
            )
            for i in range(config.n_layer)
        ]
        self.ln_f = LayerNorm(config.n_embd, "ln_f")
        self.lm_head = Linear(config.n_embd, config.vocab_size, "lm_head", rng, bias=False)

        self._last_token_idx: np.ndarray | None = None
        self._last_pos_idx: np.ndarray | None = None

    def forward(self, token_idx: np.ndarray) -> np.ndarray:
        token_idx = token_idx.astype(np.int64, copy=False)
        bsz, seq_len = token_idx.shape
        if seq_len > self.config.block_size:
            raise ValueError(
                f"Sequence length {seq_len} exceeds block_size {self.config.block_size}."
            )

        pos_idx = np.arange(seq_len, dtype=np.int64)
        tok = self.token_embedding.forward(token_idx)
        if self.config.use_rope:
            # RoPE encodes position inside each attention head — no additive embedding needed
            x = tok
            self._last_pos_idx = pos_idx  # still track for backward compatibility
        else:
            pos = self.pos_embedding.forward(pos_idx)
            x = tok + pos[None, :, :]

        for block in self.blocks:
            x = block.forward(x)
        x = self.ln_f.forward(x)
        logits = self.lm_head.forward(x)

        self._last_token_idx = token_idx
        self._last_pos_idx = pos_idx
        return logits

    def backward(self, grad_logits: np.ndarray) -> None:
        if self._last_token_idx is None or self._last_pos_idx is None:
            raise RuntimeError("GPT.backward called before forward.")

        grad_x = self.lm_head.backward(grad_logits)
        grad_x = self.ln_f.backward(grad_x)
        for block in reversed(self.blocks):
            grad_x = block.backward(grad_x)

        self.token_embedding.backward(grad_x)
        if not self.config.use_rope:
            # With RoPE, there is no additive positional embedding to update
            self.pos_embedding.backward(np.sum(grad_x, axis=0))

    def parameters(self) -> List[Parameter]:
        params: List[Parameter] = []
        params += self.token_embedding.parameters()
        params += self.pos_embedding.parameters()
        for block in self.blocks:
            params += block.parameters()
        params += self.ln_f.parameters()
        params += self.lm_head.parameters()
        return params

    def named_parameters(self) -> List[Tuple[str, Parameter]]:
        return [(p.name, p) for p in self.parameters()]

    def zero_grad(self) -> None:
        for param in self.parameters():
            param.zero_grad()

    def state_dict(self) -> Dict[str, np.ndarray]:
        return {name: param.data.copy() for name, param in self.named_parameters()}

    def load_state_dict(self, state: Dict[str, np.ndarray]) -> None:
        params = dict(self.named_parameters())
        for name, value in state.items():
            if name not in params:
                raise KeyError(f"Unexpected parameter in state_dict: {name}")
            if params[name].data.shape != value.shape:
                raise ValueError(
                    f"Shape mismatch for {name}: expected {params[name].data.shape}, got {value.shape}"
                )
            params[name].data[...] = value.astype(np.float32, copy=False)


class AdamW:
    def __init__(
        self,
        params: Iterable[Parameter],
        betas: Tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.1,
    ) -> None:
        self.params = list(params)
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.m = [np.zeros_like(p.data) for p in self.params]
        self.v = [np.zeros_like(p.data) for p in self.params]
        self.t = 0

    def step(self, lr: float) -> None:
        self.t += 1
        b1t = 1.0 - self.beta1**self.t
        b2t = 1.0 - self.beta2**self.t
        for i, param in enumerate(self.params):
            grad = param.grad

            self.m[i] = self.beta1 * self.m[i] + (1.0 - self.beta1) * grad
            self.v[i] = self.beta2 * self.v[i] + (1.0 - self.beta2) * (grad * grad)

            m_hat = self.m[i] / b1t
            v_hat = self.v[i] / b2t

            update = m_hat / (np.sqrt(v_hat) + self.eps)
            if self.weight_decay > 0.0 and param.decay:
                update = update + self.weight_decay * param.data

            param.data -= lr * update


def cross_entropy_loss(logits: np.ndarray, targets: np.ndarray) -> Tuple[float, np.ndarray]:
    bsz, seq_len, vocab_size = logits.shape
    flat_logits = logits.reshape(bsz * seq_len, vocab_size)
    flat_targets = targets.reshape(bsz * seq_len)

    shifted = flat_logits - np.max(flat_logits, axis=1, keepdims=True)
    exp_scores = np.exp(shifted)
    probs = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)

    n = flat_logits.shape[0]
    loss = -np.log(probs[np.arange(n), flat_targets] + 1e-12).mean()

    grad_logits = probs
    grad_logits[np.arange(n), flat_targets] -= 1.0
    grad_logits /= n

    return float(loss), grad_logits.reshape(logits.shape)


def clip_grad_norm(params: Sequence[Parameter], max_norm: float) -> float:
    total_sq_norm = 0.0
    for param in params:
        total_sq_norm += float(np.sum(param.grad * param.grad))
    total_norm = math.sqrt(total_sq_norm)

    if max_norm > 0.0 and total_norm > max_norm:
        scale = max_norm / (total_norm + 1e-6)
        for param in params:
            param.grad *= scale
    return total_norm


def lr_for_step(
    step: int,
    max_steps: int,
    max_lr: float,
    min_lr: float,
    warmup_steps: int,
) -> float:
    if step < warmup_steps:
        return max_lr * float(step + 1) / max(1, warmup_steps)
    if step >= max_steps:
        return min_lr
    decay_steps = max(1, max_steps - warmup_steps)
    progress = (step - warmup_steps) / decay_steps
    progress = min(max(progress, 0.0), 1.0)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + coeff * (max_lr - min_lr)


def get_batch(
    token_data: np.ndarray,
    batch_size: int,
    block_size: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    max_start = len(token_data) - block_size - 1
    if max_start < 1:
        raise ValueError("Tokenized dataset is too small for the configured block_size.")

    starts = rng.integers(0, max_start, size=batch_size)
    x = np.stack([token_data[i : i + block_size] for i in starts]).astype(np.int64)
    y = np.stack([token_data[i + 1 : i + block_size + 1] for i in starts]).astype(np.int64)
    return x, y


def estimate_loss(
    model: GPT,
    token_data: np.ndarray,
    batch_size: int,
    block_size: int,
    eval_iters: int,
    rng: np.random.Generator,
) -> float:
    losses = []
    for _ in range(eval_iters):
        xb, yb = get_batch(token_data, batch_size, block_size, rng)
        logits = model.forward(xb)
        loss, _ = cross_entropy_loss(logits, yb)
        losses.append(loss)
    return float(np.mean(losses))


def sample_next_token(
    logits: np.ndarray,
    rng: np.random.Generator,
    temperature: float,
    top_k: int | None,
    do_sample: bool,
) -> int:
    if temperature <= 0.0:
        raise ValueError("temperature must be > 0.")

    token_logits = logits.astype(np.float64) / temperature

    if top_k is not None and top_k > 0 and top_k < token_logits.size:
        top_idx = np.argpartition(token_logits, -top_k)[-top_k:]
        filtered = np.full_like(token_logits, -1e10)
        filtered[top_idx] = token_logits[top_idx]
        token_logits = filtered

    token_logits = token_logits - np.max(token_logits)
    probs = np.exp(token_logits)
    probs = probs / np.sum(probs)

    if do_sample:
        return int(rng.choice(np.arange(probs.size), p=probs))
    return int(np.argmax(probs))


def generate_text(
    model: GPT,
    tokenizer: CharTokenizer,
    prompt: str,
    max_new_tokens: int,
    temperature: float,
    top_k: int | None,
    do_sample: bool,
    rng: np.random.Generator,
) -> str:
    token_ids = tokenizer.encode(prompt)
    if not token_ids:
        token_ids = [tokenizer.stoi[CharTokenizer.UNK_TOKEN]]

    for _ in range(max_new_tokens):
        context = np.array(token_ids[-model.config.block_size :], dtype=np.int64)[None, :]
        logits = model.forward(context)
        next_logits = logits[0, -1]
        next_id = sample_next_token(
            next_logits, rng=rng, temperature=temperature, top_k=top_k, do_sample=do_sample
        )
        token_ids.append(next_id)

    return tokenizer.decode(token_ids)


def save_checkpoint(path: Path, model: GPT, tokenizer: CharTokenizer) -> None:
    payload = {
        "config": asdict(model.config),
        "tokenizer_vocab": tokenizer.vocab,
        "state_dict": model.state_dict(),
    }
    with path.open("wb") as f:
        pickle.dump(payload, f)


def load_checkpoint(path: Path) -> Tuple[GPT, CharTokenizer]:
    with path.open("rb") as f:
        payload = pickle.load(f)

    config = GPTConfig(**payload["config"])
    tokenizer = CharTokenizer(vocab=payload["tokenizer_vocab"])
    model = GPT(config, rng=np.random.default_rng(0))
    model.load_state_dict(payload["state_dict"])
    return model, tokenizer


def run_train(args: argparse.Namespace) -> None:
    text = args.text_file.read_text(encoding="utf-8")
    if not text.strip():
        raise ValueError(f"Training text file is empty: {args.text_file}")

    tokenizer = CharTokenizer.from_text(text)
    tokens = np.array(tokenizer.encode(text), dtype=np.int64)
    if len(tokens) < args.block_size + 2:
        raise ValueError(
            f"Not enough tokens ({len(tokens)}) for block_size={args.block_size}. "
            "Use a longer text corpus or reduce block_size."
        )

    split_idx = int(0.9 * len(tokens))
    split_idx = max(split_idx, args.block_size + 2)
    split_idx = min(split_idx, len(tokens) - 2)
    train_tokens = tokens[:split_idx]
    val_tokens = tokens[split_idx:]
    if len(val_tokens) < args.block_size + 2:
        val_tokens = train_tokens

    model_config = GPTConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=args.block_size,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        use_rope=args.use_rope,
    )
    rng = np.random.default_rng(args.seed)
    model = GPT(model_config, rng=rng)
    params = model.parameters()
    optimizer = AdamW(
        params=params,
        betas=(args.beta1, args.beta2),
        eps=args.eps,
        weight_decay=args.weight_decay,
    )

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "scratch_gpt.ckpt"

    print("Starting training...")
    print(
        f"vocab={tokenizer.vocab_size} block={args.block_size} layers={args.n_layer} "
        f"heads={args.n_head} embd={args.n_embd}"
    )
    start_time = time.time()

    for step in range(args.max_steps):
        lr = lr_for_step(
            step=step,
            max_steps=args.max_steps,
            max_lr=args.learning_rate,
            min_lr=args.min_lr,
            warmup_steps=args.warmup_steps,
        )

        xb, yb = get_batch(train_tokens, args.batch_size, args.block_size, rng)
        logits = model.forward(xb)
        loss, grad_logits = cross_entropy_loss(logits, yb)

        model.zero_grad()
        model.backward(grad_logits)
        grad_norm = clip_grad_norm(params, args.grad_clip)
        optimizer.step(lr=lr)

        if step % args.log_interval == 0 or step == args.max_steps - 1:
            print(
                f"step={step:5d} lr={lr:.6f} train_loss={loss:.4f} grad_norm={grad_norm:.4f}"
            )

        if step % args.eval_interval == 0 or step == args.max_steps - 1:
            train_eval = estimate_loss(
                model=model,
                token_data=train_tokens,
                batch_size=args.batch_size,
                block_size=args.block_size,
                eval_iters=args.eval_iters,
                rng=rng,
            )
            val_eval = estimate_loss(
                model=model,
                token_data=val_tokens,
                batch_size=args.batch_size,
                block_size=args.block_size,
                eval_iters=args.eval_iters,
                rng=rng,
            )
            print(
                f"eval step={step:5d} train_loss={train_eval:.4f} val_loss={val_eval:.4f}"
            )

        if args.sample_interval > 0 and (
            step % args.sample_interval == 0 or step == args.max_steps - 1
        ):
            sample = generate_text(
                model=model,
                tokenizer=tokenizer,
                prompt=args.sample_prompt,
                max_new_tokens=args.sample_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
                do_sample=not args.argmax,
                rng=rng,
            )
            print("---- sample ----")
            print(sample)
            print("---------------")

    save_checkpoint(ckpt_path, model, tokenizer)
    elapsed = time.time() - start_time
    print(f"Training complete in {elapsed:.1f}s")
    print(f"Checkpoint written to {ckpt_path}")


def run_generate(args: argparse.Namespace) -> None:
    model, tokenizer = load_checkpoint(args.checkpoint)
    rng = np.random.default_rng(args.seed)
    output = generate_text(
        model=model,
        tokenizer=tokenizer,
        prompt=args.prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        do_sample=not args.argmax,
        rng=rng,
    )
    print(output)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train and sample a GPT-style character model implemented from scratch in NumPy."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    train = sub.add_parser("train", help="Train a new model")
    train.add_argument(
        "--text-file",
        type=Path,
        default=Path("resume.txt"),
        help="Plain text training corpus.",
    )
    train.add_argument("--out-dir", type=Path, default=Path("backend/checkpoints"))
    train.add_argument("--seed", type=int, default=1337)
    train.add_argument("--max-steps", type=int, default=500)
    train.add_argument("--batch-size", type=int, default=16)
    train.add_argument("--block-size", type=int, default=64)
    train.add_argument("--n-layer", type=int, default=4)
    train.add_argument("--n-head", type=int, default=4)
    train.add_argument("--n-embd", type=int, default=128)
    train.add_argument(
        "--use-rope",
        action="store_true",
        help="Use Rotary Position Embeddings (Su et al. 2023) instead of learned absolute positions.",
    )
    train.add_argument("--learning-rate", type=float, default=3e-4)
    train.add_argument("--min-lr", type=float, default=3e-5)
    train.add_argument("--warmup-steps", type=int, default=50)
    train.add_argument("--weight-decay", type=float, default=0.1)
    train.add_argument("--beta1", type=float, default=0.9)
    train.add_argument("--beta2", type=float, default=0.95)
    train.add_argument("--eps", type=float, default=1e-8)
    train.add_argument("--grad-clip", type=float, default=1.0)
    train.add_argument("--eval-interval", type=int, default=100)
    train.add_argument("--eval-iters", type=int, default=10)
    train.add_argument("--log-interval", type=int, default=25)
    train.add_argument("--sample-interval", type=int, default=250)
    train.add_argument("--sample-prompt", type=str, default="")
    train.add_argument("--sample-tokens", type=int, default=200)
    train.add_argument("--temperature", type=float, default=1.0)
    train.add_argument("--top-k", type=int, default=0)
    train.add_argument(
        "--argmax",
        action="store_true",
        help="Use greedy decoding instead of probabilistic sampling.",
    )

    generate = sub.add_parser("generate", help="Generate text from a checkpoint")
    generate.add_argument("--checkpoint", type=Path, required=True)
    generate.add_argument("--prompt", type=str, default="")
    generate.add_argument("--max-new-tokens", type=int, default=200)
    generate.add_argument("--temperature", type=float, default=1.0)
    generate.add_argument("--top-k", type=int, default=0)
    generate.add_argument("--seed", type=int, default=1337)
    generate.add_argument(
        "--argmax",
        action="store_true",
        help="Use greedy decoding instead of probabilistic sampling.",
    )

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.top_k = args.top_k if args.top_k and args.top_k > 0 else None

    if args.command == "train":
        run_train(args)
    elif args.command == "generate":
        run_generate(args)
    else:
        raise ValueError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    main()

