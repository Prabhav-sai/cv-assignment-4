import torch
import torch.nn as nn

from embedding import PatchEmbedding, CLSToken, PositionalEmbedding
from attention import TransformerEncoderLayer

class ViT(nn.Module):
    def __init__(
        self,
        img_size=32,
        patch_size=4,
        in_channels=3,
        embed_dim=96,
        num_layers=6,
        num_heads=4,
        mlp_hidden_dim=192,
        num_classes=10,
        pos_embed_type='1D',
        dropout=0.1
    ):
        super().__init__()

        self.patch_embed = PatchEmbedding(img_size, patch_size, in_channels, embed_dim)
        self.cls_token = CLSToken(embed_dim)
        self.pos_embed = PositionalEmbedding(embed_dim, self.patch_embed.num_patches, pos_embed_type, self.patch_embed.grid_size)

        self.encoder = nn.ModuleList([
            TransformerEncoderLayer(embed_dim, num_heads, mlp_hidden_dim, dropout)
            for _ in range(num_layers)
        ])

        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        x = self.patch_embed(x) # (B, N, D)
        x = self.cls_token(x)   # (B, N+1, D)
        x = self.pos_embed(x)   # (B, N+1, D)

        for layer in self.encoder:
            x = layer(x)

        x = x[:, 0] # (B, D) - take the CLS token representation for the task
        x = self.norm(x) # (B, D) - apply layer normalization to the CLS token representation
        x = self.head(x) # (B, num_classes) - apply the classification head to get the final class logits

        return x