import torch
import torch.nn as nn
import torch.nn.functional as F

# -----------------------------
# Conv Token Embedding
# -----------------------------
class ConvTokenEmbedding(nn.Module):
    def __init__(self, in_ch, out_ch, kernel=3, stride=2, padding=1):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel, stride, padding)
        self.norm = nn.LayerNorm(out_ch)

    def forward(self, x):
        x = self.conv(x)
        B, C, H, W = x.shape
        tokens = x.flatten(2).transpose(1, 2)
        tokens = self.norm(tokens)
        return tokens, x, H, W


# -----------------------------
# Depthwise Separable Conv
# -----------------------------
class SepConv(nn.Module):
    def __init__(self, dim, stride=1):
        super().__init__()
        self.dw = nn.Conv2d(dim, dim, 3, stride=stride, padding=1, groups=dim)
        self.pw = nn.Conv2d(dim, dim, 1)
        self.norm = nn.BatchNorm2d(dim)

    def forward(self, x):
        return self.pw(self.dw(self.norm(x)))


# -----------------------------
# Attention
# -----------------------------
class CvTAttention(nn.Module):
    def __init__(self, dim, heads=4, kv_stride=2, dropout=0.1, use_conv_proj=True):
        super().__init__()
        self.heads = heads
        self.scale = (dim // heads) ** -0.5
        self.use_conv_proj = use_conv_proj

        if use_conv_proj:
            self.q = SepConv(dim, stride=1)
            self.k = SepConv(dim, stride=kv_stride)
            self.v = SepConv(dim, stride=kv_stride)
        else:
            self.q_lin = nn.Linear(dim, dim)
            self.k_lin = nn.Linear(dim, dim)
            self.v_lin = nn.Linear(dim, dim)

        self.proj = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(dropout)

    def reshape_heads(self, x):
        B, N, C = x.shape
        return x.view(B, N, self.heads, C // self.heads).transpose(1, 2)

    def forward(self, x, H, W, cls_token=None):
        B, N, C = x.shape

        if self.use_conv_proj:
            x_2d = x.transpose(1, 2).reshape(B, C, H, W)

            q = self.q(x_2d).flatten(2).transpose(1, 2)
            k = self.k(x_2d).flatten(2).transpose(1, 2)
            v = self.v(x_2d).flatten(2).transpose(1, 2)

            if cls_token is not None:
                q = torch.cat([cls_token, q], dim=1)
                k = torch.cat([cls_token, k], dim=1)
                v = torch.cat([cls_token, v], dim=1)
        else:
            full = x if cls_token is None else torch.cat([cls_token, x], dim=1)
            q = self.q_lin(full)
            k = self.k_lin(full)
            v = self.v_lin(full)

        q, k, v = map(self.reshape_heads, (q, k, v))

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        out = (attn @ v).transpose(1, 2).reshape(B, -1, C)
        return self.proj(out), attn


# -----------------------------
# Transformer Block
# -----------------------------
class CvTBlock(nn.Module):
    def __init__(self, dim, heads=4, kv_stride=2, dropout=0.1, use_conv_proj=True):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)

        self.attn = CvTAttention(dim, heads, kv_stride, dropout, use_conv_proj)

        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x, H, W, cls_token=None):
        if cls_token is not None:
            out, attn = self.attn(self.norm1(x), H, W, cls_token=self.norm1(cls_token))

            cls_token = cls_token + out[:, :1]
            x = x + out[:, 1:]

            cls_token = cls_token + self.mlp(self.norm2(cls_token))
            x = x + self.mlp(self.norm2(x))

            return cls_token, x, attn
        else:
            out, attn = self.attn(self.norm1(x), H, W)
            x = x + out
            x = x + self.mlp(self.norm2(x))
            return x, attn


# -----------------------------
# Stage
# -----------------------------
class CvTStage(nn.Module):
    def __init__(self, in_ch, out_ch, depth, stride,
                 heads=4, dropout=0.1,
                 use_conv_proj=True, add_cls=False,
                 use_pos_embed=False):   # NEW
        super().__init__()

        self.embed = ConvTokenEmbedding(in_ch, out_ch, stride=1 if add_cls else stride)

        self.blocks = nn.ModuleList([
            CvTBlock(out_ch, heads, dropout=dropout, use_conv_proj=use_conv_proj, kv_stride= 1 if add_cls else 2)
            for _ in range(depth)
        ])

        self.add_cls = add_cls
        self.use_pos_embed = use_pos_embed

        if add_cls:
            self.cls_token = nn.Parameter(torch.randn(1, 1, out_ch))

        # positional embedding ONLY if enabled AND final stage
        if self.use_pos_embed:
            self.pos_embed = nn.Parameter(torch.randn(1, 16, out_ch))  # 4x4 tokens

    def forward(self, x):
        tokens, x_2d, H, W = self.embed(x)
        B = tokens.size(0)

        # ✅ Correct placement
        if self.use_pos_embed:
            tokens = tokens + self.pos_embed[:, :tokens.size(1)]

        cls_token = None
        if self.add_cls:
            cls_token = self.cls_token.expand(B, -1, -1)

        last_attn = None
        for blk in self.blocks:
            if cls_token is not None:
                cls_token, tokens, attn = blk(tokens, H, W, cls_token)
            else:
                tokens, attn = blk(tokens, H, W)
            last_attn = attn

        x_out = tokens.transpose(1, 2).reshape(B, -1, H, W)
        return cls_token, x_out, last_attn, H, W


# -----------------------------
# Full Model
# -----------------------------
class CvT(nn.Module):
    def __init__(
        self,
        in_channels=3,
        num_classes=10,
        stage_dims=(64, 128, 256),
        stage_depths=(1, 2, 4),
        stage_heads=(1, 2, 4),
        dropout=0.1,
        use_conv_proj=True,
        use_pos_embed=False,
    ):
        super().__init__()

        self.stages = nn.ModuleList()
        in_ch = in_channels

        for i in range(3):
            is_last = (i == 2)

            self.stages.append(
                CvTStage(
                    in_ch,
                    stage_dims[i],
                    depth=stage_depths[i],
                    stride=2,
                    heads=stage_heads[i],
                    dropout=dropout,
                    use_conv_proj=use_conv_proj,
                    add_cls=is_last,
                    use_pos_embed=(use_pos_embed and is_last),  # KEY
                )
            )
            in_ch = stage_dims[i]

        self.norm = nn.LayerNorm(stage_dims[-1])
        self.head = nn.Linear(stage_dims[-1], num_classes)

        self._last_attn = None
        self._last_hw = None

    def forward(self, x):
        for stage in self.stages:
            cls, x, attn, H, W = stage(x)

        self._last_attn = attn
        self._last_hw = (H, W)

        cls = self.norm(cls.squeeze(1))
        return self.head(cls)

    def get_attention(self):
        return self._last_attn, self._last_hw

    def n_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)