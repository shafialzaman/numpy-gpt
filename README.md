# GPT-Style Transformer from Scratch — Pure NumPy, Manual Backprop

A complete autoregressive language model (GPT-2 architecture) implemented **entirely in NumPy** — no PyTorch, no TensorFlow, no automatic differentiation. Every gradient is derived and implemented by hand.

---

## Why?

Understanding deep learning requires understanding what the library does for you. This implementation makes every operation explicit:

- **Forward pass**: token embedding lookup, rotary positional encoding, N × TransformerBlock, final layer norm, language model head
- **Backward pass**: chain rule applied manually through every layer — attention softmax gradients, layer norm gradients, GELU derivative, AdamW parameter updates
- **No abstractions**: you can read every matrix multiply, every gradient accumulation

---

## Architecture

```
Input tokens (B, T)
       ↓
Token Embedding  [vocab_size → n_embd]
       ↓
+ Position Encoding  [block_size → n_embd] (learned) or RoPE
       ↓
TransformerBlock × n_layer:
  ├─ LayerNorm → MultiHeadCausalSelfAttention → residual
  └─ LayerNorm → MLP (GELU) → residual
       ↓
Final LayerNorm
       ↓
LM Head  [n_embd → vocab_size]  (tied weights with token embedding)
       ↓
Cross-entropy loss (manual softmax + log)
```

**Attention**: scaled dot-product with causal (lower-triangular) mask. Supports both learned absolute positional embeddings and **Rotary Position Embeddings (RoPE)**.

**Optimizer**: AdamW from scratch — momentum + adaptive learning rate + decoupled weight decay + cosine LR schedule with warmup.

---

## Quickstart

```bash
# No dependencies beyond NumPy
pip install numpy

# Train on any plain text file
python scratch_transformer.py train \
    --data-file my_text.txt \
    --max-steps 2000 \
    --n-layer 4 --n-head 4 --n-embd 128 \
    --checkpoint ckpt.pkl

# Generate text
python scratch_transformer.py generate \
    --checkpoint ckpt.pkl \
    --prompt "Once upon a time" \
    --max-new-tokens 200
```

---

## Key Implementation Details

| Component | Implementation |
|-----------|----------------|
| `Parameter` | Weight tensor + gradient buffer + AdamW state (m, v) |
| `CharTokenizer` | Character-level vocabulary with `<unk>` fallback |
| `Embedding` | Lookup + scatter-add backward |
| `Linear` | `x @ W + b`, full backward for W, b, and x |
| `LayerNorm` | Stable forward; backward via chain rule through normalization |
| `GELU` | Approximation `x · Φ(x)`; backward through CDF derivative |
| `MultiHeadCausalSelfAttention` | Q/K/V projections, scaled dot-product, causal mask; manual attention backward |
| `TransformerBlock` | Pre-norm residual (GPT-2 style) |
| `GPT` | Full forward + backward + parameter gathering |
| `AdamW` | From-scratch: β₁=0.9, β₂=0.95, bias correction, cosine LR + warmup |

---

## RoPE (Rotary Position Embeddings)

Modern LLMs (LLaMA, Mistral, Gemma) use Rotary Position Embeddings instead of learned
absolute positions. RoPE encodes position by rotating Q and K vectors in 2D subspaces —
this gives better length generalization and is theoretically elegant.

Enable with `--use-rope` flag:

```bash
python scratch_transformer.py train \
    --data-file my_text.txt \
    --use-rope \
    --max-steps 2000
```

The implementation applies complex rotations in NumPy using precomputed frequency tables,
with the backward pass derived from the orthogonality of rotation matrices.

**Reference:** Su et al. (2023). "RoFormer: Enhanced Transformer with Rotary Position Embedding."
*arXiv:2104.09864.*

---

## Training Tips

| Setting | Small (debug) | Medium | Full |
|---------|------------|--------|------|
| `--n-layer` | 2 | 4 | 6 |
| `--n-head` | 2 | 4 | 8 |
| `--n-embd` | 64 | 128 | 256 |
| `--block-size` | 32 | 64 | 128 |
| `--max-steps` | 200 | 1000 | 5000 |
| Dataset | Any `.txt` ≥ 10KB | 100KB+ | 1MB+ |

---

## References

1. Radford, A. et al. (2019). "Language Models are Unsupervised Multitask Learners." OpenAI.
2. Su, J. et al. (2023). "RoFormer: Enhanced Transformer with Rotary Position Embedding." *arXiv:2104.09864.*
3. Loshchilov, I. & Hutter, F. (2019). "Decoupled Weight Decay Regularization." *ICLR 2019.*
4. Karpathy, A. (2022). "nanoGPT." [github.com/karpathy/nanoGPT](https://github.com/karpathy/nanoGPT) — inspiration for architecture; this project implements everything from scratch without PyTorch.
