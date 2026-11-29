import math

import torch
import torch.nn.functional as F

from model import GPT, GPTConfig

CFG = dict(vocab_size=100, block_size=16, n_layer=2, n_head=4, n_embd=32, dropout=0.0)


def test_output_shapes():
    model = GPT(GPTConfig(**CFG))
    token_ids = torch.randint(0, 100, (3, 16))
    logits, loss = model(token_ids, token_ids)
    assert logits.shape == (3, 16, 100)
    assert loss.shape == ()


def test_initial_loss_is_about_ln_vocab():
    torch.manual_seed(0)
    model = GPT(GPTConfig(**CFG))
    token_ids = torch.randint(0, 100, (8, 16))
    _, loss = model(token_ids, token_ids)
    assert abs(loss.item() - math.log(100)) < 0.3


def test_one_tensor_multihead_equals_video_style_concat():
    """nanoGPT's (B, n_head, T, head_size) trick gives exactly the video's per-head + torch.cat result."""
    torch.manual_seed(0)
    attn = GPT(GPTConfig(**CFG)).blocks[0].attn
    x = torch.randn(2, 16, 32)
    out = attn(x)

    q, k, v = attn.c_attn(x).split(32, dim=2)          # same weights, but one head at a time
    head_size, T = 32 // 4, 16
    mask = torch.tril(torch.ones(T, T)).bool()
    heads = []
    for h in range(4):
        sl = slice(h * head_size, (h + 1) * head_size)
        wei = q[..., sl] @ k[..., sl].transpose(-2, -1) * head_size ** -0.5
        wei = F.softmax(wei.masked_fill(~mask, float("-inf")), dim=-1)
        heads.append(wei @ v[..., sl])
    video_style = attn.c_proj(torch.cat(heads, dim=-1))

    assert torch.allclose(out, video_style, atol=1e-5)


def test_weight_tying_saves_vocab_times_embd_params():
    untied = GPT(GPTConfig(**CFG, tie_weights=False))
    tied = GPT(GPTConfig(**CFG, tie_weights=True))
    n = lambda m: sum(p.numel() for p in m.parameters())
    assert n(untied) - n(tied) == 100 * 32
    assert tied.lm_head.weight is tied.wte.weight


def test_generate_appends_tokens():
    model = GPT(GPTConfig(**CFG)).eval()
    out = model.generate(torch.zeros((1, 1), dtype=torch.long), max_new_tokens=10)
    assert out.shape == (1, 11)


def manual_causal_attention(q, k, v):
    """The five steps that F.scaled_dot_product_attention(is_causal=True) does, written out (no dropout)."""
    T = q.size(-2)
    att = q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))          # 1. scores (..., T, T)
    mask = torch.tril(torch.ones(T, T, dtype=torch.bool))
    att = att.masked_fill(~mask, float("-inf"))                     # 2. hide the future
    att = F.softmax(att, dim=-1)                                    # 3. rows sum to 1
    return att @ v                                                  # 5. weighted mix of values (4 = dropout, off)


def test_manual_attention_equals_fused_sdpa():
    torch.manual_seed(0)
    q, k, v = (torch.randn(2, 6, 8, 64) for _ in range(3))         # (B, n_head, T, head_size)
    fused = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    assert torch.allclose(manual_causal_attention(q, k, v), fused, atol=1e-5)
