"""T3: the GPT from "Let's build GPT", refined with nanoGPT's choices.

Differences from the video:
1. Multi-head attention as one tensor: one Linear makes q, k, v for all heads; heads become a
   batch dimension (B, n_head, T, head_size), so one matmul covers every head. Reshaping back
   to (B, T, C) is the concatenation. (tests/test_model.py proves it equals per-head + torch.cat.)
2. F.scaled_dot_product_attention(is_causal=True): fused attention instead of mask + softmax.
3. Optional weight tying: the output layer reuses the token-embedding matrix.
4. nanoGPT init: normal(0, 0.02).
"""
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int
    block_size: int = 128
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384
    dropout: float = 0.2
    tie_weights: bool = False


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.dropout = cfg.dropout
        self.c_attn = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=False)   # q, k, v for all heads at once
        self.c_proj = nn.Linear(cfg.n_embd, cfg.n_embd)
        self.resid_drop = nn.Dropout(cfg.dropout)

    def forward(self, x, attn_mask=None):
        B, T, C = x.shape
        q, k, v = self.c_attn(x).split(C, dim=2)
        # (B, T, C) -> (B, T, n_head, head_size) -> (B, n_head, T, head_size): heads become a batch dimension
        q, k, v = (t.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) for t in (q, k, v))
        drop = self.dropout if self.training else 0.0
        if attn_mask is None:      # plain causal: look at earlier positions only
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=drop)
        else:                      # custom mask (B, 1, T, T), True = may look (e.g. causal AND same poem)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=drop)
        y = y.transpose(1, 2).contiguous().view(B, T, C)   # back to (B, T, C) = concatenating the heads
        return self.resid_drop(self.c_proj(y))


class MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(cfg.n_embd, 4 * cfg.n_embd), nn.GELU(),
                                 nn.Linear(4 * cfg.n_embd, cfg.n_embd), nn.Dropout(cfg.dropout))

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln1, self.attn = nn.LayerNorm(cfg.n_embd), CausalSelfAttention(cfg)
        self.ln2, self.mlp = nn.LayerNorm(cfg.n_embd), MLP(cfg)

    def forward(self, x, attn_mask=None):
        x = x + self.attn(self.ln1(x), attn_mask)   # "communication": tokens look at earlier tokens
        x = x + self.mlp(self.ln2(x))    # "computation": each token thinks on its own
        return x


class GPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)   # token embedding
        self.wpe = nn.Embedding(cfg.block_size, cfg.n_embd)   # position embedding
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        if cfg.tie_weights:
            self.lm_head.weight = self.wte.weight
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    def forward(self, token_ids, targets=None, attn_mask=None, pos=None):
        # token_ids: (B, T) character ids = B windows of T characters; targets: the same, shifted by one
        # attn_mask (B, 1, T, T) and pos (B, T): optional, for document masking (default: causal, 0…T-1)
        B, T = token_ids.shape
        if pos is None:
            pos = torch.arange(T, device=token_ids.device)
        x = self.drop(self.wte(token_ids) + self.wpe(pos))
        for block in self.blocks:
            x = block(x, attn_mask)
        logits = self.lm_head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, token_ids, max_new_tokens, temperature=1.0, stop_token=None):
        for _ in range(max_new_tokens):
            logits, _ = self(token_ids[:, -self.cfg.block_size:])
            probs = F.softmax(logits[:, -1, :] / temperature, dim=-1)
            nxt = torch.multinomial(probs, num_samples=1)
            token_ids = torch.cat((token_ids, nxt), dim=1)
            if stop_token is not None and (nxt == stop_token).all():
                break
        return token_ids
