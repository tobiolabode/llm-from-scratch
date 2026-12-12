from dataclasses import dataclass

import torch
import torch.nn as nn


POSITION_ENCODINGS = ("learned", "sinusoidal", "rope")


@dataclass
class GPTConfig:
    vocab_size: int
    block_size: int
    n_layer: int
    n_head: int
    n_embd: int
    position_encoding: str = "learned"


def position_angles(length, width):
    positions = torch.arange(length, dtype=torch.float32)[:, None]
    columns = torch.arange(0, width, 2, dtype=torch.float32)
    return positions / (10_000 ** (columns / width))


class RotaryEmbedding(nn.Module):
    def __init__(self, length, head_dim):
        super().__init__()
        if head_dim % 2:
            raise ValueError("RoPE needs an even number of dimensions per head.")
        angles = position_angles(length, head_dim)
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

    def forward(self, x):
        # Rotate each adjacent pair in every head at its own frequency.
        time = x.size(-2)
        cos, sin = self.cos[:time].to(x.dtype), self.sin[:time].to(x.dtype)
        a, b = x[..., 0::2], x[..., 1::2]
        return torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(-2)


class GPT(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        if config.position_encoding not in POSITION_ENCODINGS:
            raise ValueError(f"Unknown position encoding: {config.position_encoding}")
        self.transformer = nn.ModuleDict(dict(
            wte=nn.Embedding(config.vocab_size, config.n_embd), # Token embedding
            wpe=nn.Embedding(config.block_size, config.n_embd), # Position embedding
            h=nn.ModuleList([Block(config) for _ in range(config.n_layer)]), # Transformer blocks
            ln_f=nn.LayerNorm(config.n_embd), # layer norm at the end of the transformer
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.transformer.wte.weight = self.lm_head.weight

        # Initialize in the baseline order so identical seeds match all shared weights.
        if config.position_encoding == "sinusoidal":
            angles = position_angles(config.block_size, config.n_embd)
            table = torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(1)
            self.transformer.wpe = nn.Embedding.from_pretrained(
                table[:, :config.n_embd], freeze=True
            )
        elif config.position_encoding == "rope":
            del self.transformer.wpe


###### FORWARD PASS ######
    def forward(self, idx, targets=None):
        T = idx.size(1)
        if T > self.config.block_size:
            raise ValueError("Input exceeds the configured block size.")
        x = self.transformer.wte(idx)
        if "wpe" in self.transformer:
            pos = torch.arange(T, device=idx.device)
            x = x + self.transformer.wpe(pos)

        for block in self.transformer.h:
            x = block(x)

        x = self.transformer.ln_f(x)
        logits = self.lm_head(x) # (B, T, vocab_size)

        loss = None
        if targets is not None:
            loss = nn.functional.cross_entropy(logits.view(-1, logits.size(-1)), targets.reshape(-1))

        return logits, loss


##### SELF-ATTENTION BLOCK #####
class CausalSelfAttention(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd) # Q, K, V
        self.c_proj = nn.Linear(config.n_embd, config.n_embd) # output projection
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.rope = None
        if config.position_encoding == "rope":
            self.rope = RotaryEmbedding(config.block_size, config.n_embd // config.n_head)

    def forward(self, x):
        B, T, C = x.shape
        qkv = self.c_attn(x)
        q, k, v = qkv.split(self.n_embd, dim=2)

        #reshape for muti-head attention: (B, T, C) -> (B, n_head, T, head_dim)
        head_dim = C // self.n_head
        q = q.view(B, T, self.n_head, head_dim).transpose(1, 2) # (B, n_head, T, head_dim)
        k = k.view(B, T, self.n_head, head_dim).transpose(1, 2) # (B, n_head, T, head_dim)
        v = v.view(B, T, self.n_head, head_dim).transpose(1, 2)

        if self.rope is not None:
            q = self.rope(q)
            k = self.rope(k)

        # attention with causal masking (each token can only attend to previous tokens)
        y = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, is_causal=True
        )

        y = y.transpose(1, 2).contiguous().view(B, T, C) # (B, T, C)
        return self.c_proj(y)


###### MULTI-LAYER PERCEPTRON ######
class MLP(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd)
        self.gelu = nn.GELU(approximate='tanh')
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd)
    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        return self.c_proj(x)



###### TRANSFORMER BLOCK #####
class Block(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp = MLP(config)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x)) # attention with residual connection
        x = x + self.mlp(self.ln_2(x)) # MLP with residual connection
        return x



