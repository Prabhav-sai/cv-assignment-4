import torch
import torch.nn as nn

class ScaledDotProductAttention(nn.Module):
    def __init__(self, d_k):
        super().__init__()
        self.scale = d_k ** -0.5 # 1/sqrt(d_k) 
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, q, k, v, mask=None):
        # q: (B, N, D), k: (B, N, D), v: (B, N, D)
        # scores = (Q * K^T) / sqrt(d_k)
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale

        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)

        attn = self.softmax(scores)
        output = torch.matmul(attn, v)

        return output, attn
    
class MultiHeadAttention(nn.Module):
    def __init__(self, embed_dim, num_heads, dropout=0.0):
        super().__init__()

        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        self.qkv = nn.Linear(embed_dim, embed_dim * 3) # query, key, value projections in one layer for efficiency
        self.attn = ScaledDotProductAttention(self.head_dim)

        self.proj = nn.Linear(embed_dim, embed_dim) # output projection to combine the heads
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        B, N, D = x.shape # Batch size, sequence length, embedding dimension

        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)

        qkv = qkv.permute(2, 0, 3, 1, 4) # (3, B, num_heads, N, head_dim) - separate the query, key, value projections and rearrange for multi-head attention

        q, k, v = qkv[0], qkv[1], qkv[2] # (B, num_heads, N, head_dim) - split into query, key, value tensors for each head

        out, attn = self.attn(q, k, v, mask) # (B, num_heads, N, head_dim) - compute attention for each head

        out = out.transpose(1, 2).reshape(B, N, D) # (B, N, D) - concatenate the heads and reshape back to original embedding dimension
        out = self.proj(out) # (B, N, D) - apply output projection to combine the heads into a single representation
        out = self.dropout(out) # (B, N, D) - apply dropout for regularization

        return out, attn
    

class MLP(nn.Module):
    def __init__(self, dim, hidden_dim, dropout=0.0):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.network(x)

class TransformerEncoderLayer(nn.Module):
    def __init__(self, embed_dim, num_heads, mlp_hidden_dim, dropout=0.0):
        super().__init__()

        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadAttention(embed_dim, num_heads, dropout)

        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = MLP(embed_dim, mlp_hidden_dim, dropout)

        self.attention_map = None

    def forward(self, x, mask=None):
        attn_out, attn_weights = self.attn(self.norm1(x), mask) # (B, N, D) - apply multi-head attention with layer normalization
        
        self.attention_map = attn_weights # Store the attention weights for visualization later.

        x = x + attn_out # (B, N, D) - add the attention output to the input (residual connection)

        mlp_out = self.mlp(self.norm2(x)) # (B, N, D) - apply MLP with layer normalization
        x = x + mlp_out # (B, N, D) - add the MLP output to the input (residual connection)

        return x