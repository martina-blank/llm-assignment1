"""Small decoder: pre-RMSNorm, RoPE, SwiGLU, tied embeddings and causal attention.

An educational PyTorch implementation, inspired by Karpathy's micro/nanoGPT and
CS336's component-based approach; not compatible with pretrained model weights.
"""
from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

from components import RMSNorm, rotate


@dataclass(frozen=True)
class Config:
    vocab_size: int
    context: int = 128
    layers: int = 4
    heads: int = 4
    width: int = 128
    activation: str = "silu"
    head_mlp_ratio: int = 0     # ablation: per-head MLP hidden size r*D; 0 = off (baseline)

    def __post_init__(self):
        if min(self.vocab_size, self.context, self.layers, self.heads, self.width) < 1:
            raise ValueError("All model dimensions must be positive")
        if self.head_mlp_ratio < 0:
            raise ValueError("head_mlp_ratio must be >= 0 (0 disables the per-head MLP)")
        if self.width % self.heads or (self.width // self.heads) % 2:
            raise ValueError("width must divide into heads with even head dimensions for RoPE")
        if self.activation not in ("silu", "gelu"):
            raise ValueError("Supported activations: silu, gelu")


class Attention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.heads = config.heads
        self.qkv = nn.Linear(config.width, 3 * config.width, bias=False)
        self.out = nn.Linear(config.width, config.width, bias=False)
        self.activation = config.activation
        self.head_mlp_ratio = config.head_mlp_ratio
        if config.head_mlp_ratio:
            # Ablation: per-head MLP D -> r*D -> D, weights [H, D, r*D] and [H, r*D, D] (x @ W).
            # torch.zeros draws no random numbers, so the baseline weights keep their draws;
            # GPT.__init__ fills head_mlp_in last. head_mlp_out stays 0: the branch starts as identity.
            head_dim, hidden = config.width // config.heads, config.head_mlp_ratio * config.width // config.heads
            self.head_mlp_in = nn.Parameter(torch.zeros(config.heads, head_dim, hidden))
            self.head_mlp_out = nn.Parameter(torch.zeros(config.heads, hidden, head_dim))

    def forward(self, x, cos, sin):
        """TODO 1: causal attention. x is [B, T, C]; return [B, T, C].

        Project Q/K/V, split C into heads, apply rotate to Q and K,
        calculate scaled attention scores, mask future positions, normalize
        with softmax, combine values, merge heads and apply self.out.
        cos/sin contain positions up to the configured maximum context.
        See assignment.md for exact shapes, scaling and mask direction.
        """
        B, T, C = x.shape
        H = self.heads
        D = C // H
        # 1. Project to [B, T, 3C]; split into three [B, T, C] views (q | k | v).
        q, k, v = self.qkv(x).split(C, dim=-1)
        # 2. Split channels into heads: [B, T, H, D] -> [B, H, T, D].
        q = q.view(B, T, H, D).transpose(1, 2)
        k = k.view(B, T, H, D).transpose(1, 2)
        v = v.view(B, T, H, D).transpose(1, 2)
        # 3. Rotary positions on queries and keys (first T rows of [context, D/2] tables).
        q = rotate(q, cos[:T], sin[:T])
        k = rotate(k, cos[:T], sin[:T])
        # 4. Scaled scores [B, H, T, T]: row i = query position, column j = key position.
        scores = q @ k.transpose(-2, -1) / math.sqrt(D)
        # 5. Causal mask: block j > i (strictly above the diagonal).
        future = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=1)
        scores = scores.masked_fill(future, float("-inf"))
        # 6. Softmax over keys in float32, then back to the values' dtype.
        weights = scores.float().softmax(dim=-1).to(v.dtype)
        # 7. Weighted sum of values: [B, H, T, T] @ [B, H, T, D] -> [B, H, T, D].
        y = weights @ v
        # 7b. Ablation (head_mlp_ratio > 0): per-head MLP with residual, per position (no mixing
        #     across T): y' = y + W2_h act(W1_h y). The h index is shared, not summed: own weights per head.
        if self.head_mlp_ratio:
            hidden = torch.einsum("bhtd,hdf->bhtf", y, self.head_mlp_in)
            hidden = F.silu(hidden) if self.activation == "silu" else F.gelu(hidden)
            y = y + torch.einsum("bhtf,hfd->bhtd", hidden, self.head_mlp_out)
        # 8. Merge heads back to [B, T, C] and project.
        y = y.transpose(1, 2).reshape(B, T, C)
        return self.out(y)


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.activation = config.activation
        self.attn_norm, self.ffn_norm = RMSNorm(config.width), RMSNorm(config.width)
        self.attn = Attention(config)
        hidden = 64 * math.ceil((8 * config.width / 3) / 64)
        self.gate = nn.Linear(config.width, hidden, bias=False)
        self.up = nn.Linear(config.width, hidden, bias=False)
        self.down = nn.Linear(hidden, config.width, bias=False)

    def forward(self, x, cos, sin):
        """TODO 2: connect the supplied layers into a transformer block.

        Normalize before each sublayer. Keep both residual connections.
        Use self.activation to select silu (baseline) or gelu (easy variant).
        See assignment.md for the gated feed-forward equation.
        """
        # Attention sublayer: pre-norm, residual added out-of-place (autograd needs the old x).
        x = x + self.attn(self.attn_norm(x), cos, sin)
        # Gated feed-forward sublayer on the normalized stream; activation on the gate branch.
        h = self.ffn_norm(x)
        g = self.gate(h)
        g = F.silu(g) if self.activation == "silu" else F.gelu(g)
        return x + self.down(g * self.up(h))


class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(config.vocab_size, config.width)
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.layers))
        self.norm = RMSNorm(config.width)
        head_dim = config.width // config.heads
        angles = torch.outer(torch.arange(config.context).float(),
                             10000.0 ** (-torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, std=0.02)
        # Scale residual projections to keep initial residual updates small at depth.
        for block in self.blocks:
            for projection in (block.attn.out, block.down):
                nn.init.normal_(projection.weight, std=0.02 / math.sqrt(2 * config.layers))
        # Ablation weights are drawn last, so every baseline weight above gets the same values
        # as without the per-head MLP (same seed). head_mlp_out stays zero.
        if config.head_mlp_ratio:
            for block in self.blocks:
                nn.init.normal_(block.attn.head_mlp_in, std=0.02)

    def forward(self, ids, targets=None):
        """TODO 3: token IDs -> logits and optional next-token loss.

        ids: integer [B, T], 1 <= T <= context.
        targets: optional integer [B, T]; -100 means ignore this target.
        Return (logits [B, T, vocab_size], scalar loss or None).
        Use the blocks, final RMSNorm and tied embedding/output weights.
        The caller already shifts the targets; do not shift them again.
        """
        if ids.ndim != 2 or not 1 <= ids.shape[1] <= self.config.context:
            raise ValueError(f"ids must be [B, T] with 1 <= T <= {self.config.context}, "
                             f"got shape {tuple(ids.shape)}")
        if targets is not None and targets.shape != ids.shape:
            raise ValueError(f"targets shape {tuple(targets.shape)} must match ids {tuple(ids.shape)}")
        # 1. Token IDs [B, T] -> vectors [B, T, C] (row lookup in the embedding matrix E [V, C]).
        x = self.embedding(ids)
        # 2. Transformer blocks (each slices the RoPE tables to T), then the final RMSNorm.
        for block in self.blocks:
            x = block(x, self.cos, self.sin)
        x = self.norm(x)
        # 3. Tied output projection: logits[b, t, v] = <x[b, t], E[v]> -> [B, T, V].
        logits = F.linear(x, self.embedding.weight)
        if targets is None:
            return logits, None
        # 4. Mean cross-entropy over targets != -100, from float32 logits.
        #    flatten (not view): targets may be a non-contiguous slice of the token windows.
        loss = F.cross_entropy(logits.float().flatten(0, 1), targets.flatten(), ignore_index=-100)
        return logits, loss

    @torch.no_grad()
    def generate(self, ids, count, temperature=0.8, top_k=40, stop=None):
        if not ids or count < 0 or temperature < 0 or top_k < 0:
            raise ValueError("Need a nonempty prompt and nonnegative sampling arguments")
        self.eval()
        tokens = torch.tensor([ids], device=self.embedding.weight.device)
        for _ in range(count):
            logits = self(tokens[:, -self.config.context:])[0][:, -1].float()
            if temperature == 0:
                next_id = logits.argmax(-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k:
                    cutoff = logits.topk(min(top_k, logits.shape[-1])).values[:, -1:]
                    logits = logits.masked_fill(logits < cutoff, float("-inf"))
                next_id = torch.multinomial(logits.softmax(-1), 1)
            tokens = torch.cat((tokens, next_id), dim=1)
            if next_id.item() == stop:
                break
        return tokens[0].tolist()
