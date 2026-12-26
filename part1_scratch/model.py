"""A tiny GPT: every step from your architecture notes, in plain PyTorch.

  STEP 3  token embedding        -> GPT.tok_emb
  STEP 4  + positional info      -> GPT.pos_emb (learned positions)
  STEP 5  transformer blocks     -> Block  (LayerNorm -> Attention -> +  ->  LayerNorm -> MLP -> +)
  STEP 6  Q, K, V, causal mask   -> CausalSelfAttention
  STEP 7  LM head -> logits      -> GPT.lm_head, then softmax + sampling (sample_next)
  STEP 8  autoregressive loop    -> GPT.generate, with KV cache
"""
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    vocab_size: int
    block_size: int = 128    # max context length (tokens the model can see)
    n_layer: int = 4         # number of stacked transformer blocks
    n_head: int = 4          # attention heads per block
    n_embd: int = 128        # embedding size (d_model)
    dropout: float = 0.1


class CausalSelfAttention(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        assert c.n_embd % c.n_head == 0
        self.n_head, self.hd = c.n_head, c.n_embd // c.n_head
        self.qkv = nn.Linear(c.n_embd, 3 * c.n_embd, bias=False)  # Wq, Wk, Wv in one matrix
        self.out = nn.Linear(c.n_embd, c.n_embd, bias=False)      # W_O (mixes the heads)
        self.drop = nn.Dropout(c.dropout)
        self.last_weights = None                                   # saved so we can look at it

    def forward(self, x, cache=None):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)                      # Query, Key, Value
        shape = (B, T, self.n_head, self.hd)
        q, k, v = (t.view(*shape).transpose(1, 2) for t in (q, k, v))  # (B, heads, T, head_dim)

        if cache is not None:                                      # KV CACHE: reuse old K and V
            k = torch.cat([cache[0], k], dim=2)
            v = torch.cat([cache[1], v], dim=2)
        new_cache = (k, v)

        S = k.size(2)                                              # total keys so far
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.hd)      # Q.K^T / sqrt(d_k)
        # CAUSAL MASK: a token may look at itself and the past, never the future
        mask = torch.ones(T, S, dtype=torch.bool, device=x.device).tril(diagonal=S - T)
        scores = scores.masked_fill(~mask, float("-inf"))
        w = F.softmax(scores, dim=-1)                              # attention weights (rows sum to 1)
        self.last_weights = w.detach()
        y = self.drop(w) @ v                                       # weighted sum of Values
        y = y.transpose(1, 2).contiguous().view(B, T, C)           # concat heads
        return self.out(y), new_cache


class Block(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.ln1 = nn.LayerNorm(c.n_embd)
        self.attn = CausalSelfAttention(c)
        self.ln2 = nn.LayerNorm(c.n_embd)
        self.mlp = nn.Sequential(                                  # feed-forward: expand 4x, compress back
            nn.Linear(c.n_embd, 4 * c.n_embd), nn.GELU(),
            nn.Linear(4 * c.n_embd, c.n_embd), nn.Dropout(c.dropout),
        )

    def forward(self, x, cache=None):
        a, cache = self.attn(self.ln1(x), cache)
        x = x + a                       # residual connection (the circle-plus is ADD, not XOR)
        x = x + self.mlp(self.ln2(x))   # residual connection again
        return x, cache


def sample_next(logits, temperature=1.0, top_k=None, top_p=None):
    """STEP 7: logits (one score per vocab entry) -> pick ONE token id."""
    if temperature == 0:                                           # greedy
        return int(logits.argmax())
    logits = logits / temperature                                  # temperature reshapes the distribution
    if top_k:                                                      # keep only the k best
        kth = torch.topk(logits, min(top_k, logits.size(-1))).values[-1]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if top_p:                                                      # keep the smallest set with cumulative prob >= p
        s_logits, s_idx = torch.sort(logits, descending=True)
        s_probs = F.softmax(s_logits, dim=-1)
        drop = (s_probs.cumsum(-1) - s_probs) > top_p
        s_logits = s_logits.masked_fill(drop, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(0, s_idx, s_logits)
    probs = F.softmax(logits, dim=-1)                              # softmax -> probabilities
    return int(torch.multinomial(probs, 1))                        # roll the dice


class GPT(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.c = c
        self.tok_emb = nn.Embedding(c.vocab_size, c.n_embd)        # STEP 3
        self.pos_emb = nn.Embedding(c.block_size, c.n_embd)        # STEP 4
        self.drop = nn.Dropout(c.dropout)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.n_layer))  # STEP 5
        self.ln_f = nn.LayerNorm(c.n_embd)                         # final norm
        self.lm_head = nn.Linear(c.n_embd, c.vocab_size, bias=False)     # STEP 7
        self.lm_head.weight = self.tok_emb.weight                  # weight tying (saves params)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if getattr(m, "bias", None) is not None:
                nn.init.zeros_(m.bias)

    def forward(self, idx, targets=None, caches=None, start_pos=0):
        B, T = idx.shape
        pos = torch.arange(start_pos, start_pos + T, device=idx.device)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))       # embedding + position
        new_caches = []
        for i, blk in enumerate(self.blocks):
            x, kv = blk(x, None if caches is None else caches[i])
            new_caches.append(kv)
        logits = self.lm_head(self.ln_f(x))                        # (B, T, vocab_size)
        loss = None
        if targets is not None:                                    # TRAINING: next-token prediction
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss, new_caches

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, top_p=None, use_cache=True):
        """STEP 8: autoregressive loop. Append the new token, repeat."""
        self.eval()
        idx = idx.clone()
        if use_cache:
            assert idx.size(1) < self.c.block_size, "prompt too long"
            max_new_tokens = min(max_new_tokens, self.c.block_size - idx.size(1))
            logits, _, caches = self(idx)                          # PREFILL: whole prompt in one pass
            for _ in range(max_new_tokens):                        # DECODE: one token at a time
                nxt = sample_next(logits[0, -1], temperature, top_k, top_p)
                idx = torch.cat([idx, torch.tensor([[nxt]], device=idx.device)], dim=1)
                logits, _, caches = self(idx[:, -1:], caches=caches, start_pos=idx.size(1) - 1)
        else:                                                      # slow way: recompute everything each step
            for _ in range(max_new_tokens):
                logits, _, _ = self(idx[:, -self.c.block_size:])
                nxt = sample_next(logits[0, -1], temperature, top_k, top_p)
                idx = torch.cat([idx, torch.tensor([[nxt]], device=idx.device)], dim=1)
        return idx


def load_checkpoint(path="ckpt.pt", device="cpu"):
    from tokenizer import CharTokenizer
    ck = torch.load(path, map_location=device)
    model = GPT(Config(**ck["config"])).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, CharTokenizer(ck["chars"])


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"
