import torch
import torch.nn as nn

class PatchEmbedding(nn.Module):
    def __init__(self, img_size=32, patch_size=4, in_channels=3, embed_dim=96):
        super().__init__()
        self.patch_size = patch_size
        self.grid_size = img_size // patch_size
        self.num_patches = self.grid_size ** 2

        self.proj = nn.Conv2d(
            in_channels,
            embed_dim,
            kernel_size=patch_size,
            stride=patch_size
        )

    def forward(self, x):
        x = self.proj(x)            # (B, D, H, W)
        x = x.flatten(2)           # (B, D, N)
        x = x.transpose(1, 2)      # (B, N, D)
        return x

class CLSToken(nn.Module):
    def __init__(self, embed_dim):
        super().__init__()
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim))

    def forward(self, x): # x: (B, N, D)
        B = x.size(0) # Batch size
        cls = self.cls_token.expand(B, -1, -1) # (B, 1, D)
        return torch.cat([cls, x], dim=1) # (B, N+1, D)

class PositionalEmbedding(nn.Module):
    def __init__(self, embed_dim, num_patches, type='1D', grid_size=None):
        super().__init__()
        self.type = type
        self.embed_dim = embed_dim
        self.num_patches = num_patches
        self.grid_size = grid_size

        if type == '1D':
            self.pos = nn.Parameter(torch.randn(1, num_patches + 1, embed_dim))

        elif type == '2D':
            self.pos_x = nn.Parameter(torch.randn(grid_size, embed_dim // 2))
            self.pos_y = nn.Parameter(torch.randn(grid_size, embed_dim // 2))

        elif type == 'sin':
            self.pos = self.build_sinusoidal()

        elif type == 'none':
            self.pos = None

    def build_sinusoidal(self):
        seq_len = self.num_patches + 1 # +1 for CLS token
        pos = torch.arange(seq_len)[:, None] # (N, 1), pos is the position of each patch in the sequence, arranged from 0 to N-1 according to the order of the patches in the input image. The CLS token is at position 0, and the patches are at positions 1 to N-1.
        i = torch.arange(self.embed_dim // 2)[None, :] # (1, D/2), i is the dimension index, arranged from 0 to D/2-1. The even dimensions (0, 2, 4, ...) will use sine functions, and the odd dimensions (1, 3, 5, ...) will use cosine functions.

        angle_rates = 1 / (10000 ** (2 * i / self.embed_dim)) # (1, D/2) , angle_rates is the scaling factor for the position, which determines how much the position affects the embedding. The formula is derived from the original Transformer paper, where the wavelength of the sine and cosine functions increases exponentially with the dimension index. This allows the model to capture positional information at different scales.
        angle_rads = pos * angle_rates  # (N, D/2), angle_rads is the product of the position and the angle rates, which gives the actual angles for the sine and cosine functions. Each position will have a unique combination of angles across the dimensions, allowing the model to distinguish between different positions in the sequence.

        pe = torch.zeros(seq_len, self.embed_dim) # (N, D), pe is the positional embedding matrix, initialized to zeros. It will be filled with sine and cosine values based on the angles calculated above.
        pe[:, 0::2] = torch.sin(angle_rads) # Even indices
        pe[:, 1::2] = torch.cos(angle_rads) # Odd indices

        return nn.Parameter(pe.unsqueeze(0), requires_grad=False)

    def forward(self, x):
        if self.type == 'none':
            return x

        if self.type in ['1D', 'sin']:
            return x + self.pos.to(x.device)

        elif self.type == '2D':
            B = x.size(0)

            y, x_coord = torch.meshgrid( # Create a grid of coordinates for the patches. 
                torch.arange(self.grid_size),
                torch.arange(self.grid_size),
                indexing='ij' # 
            )

            pos = torch.cat( # Concatenate the x and y positional embeddings for each patch. The x and y coordinates are used to index into the pos_x and pos_y matrices, respectively, to get the corresponding positional embeddings. 
                [self.pos_x[x_coord], self.pos_y[y]],
                dim=-1
            ).reshape(1, self.num_patches, self.embed_dim).to(x.device) # Reshape the pos tensor to have shape (1, N, D) and move it to the same device as the input x.

            cls_pos = torch.zeros(1, 1, self.embed_dim).to(x.device) # Create a positional embedding for the CLS token, which is initialized to zeros. This ensures that the CLS token does not have any positional bias and can learn its own representation based on the input patches.
            pos = torch.cat([cls_pos, pos], dim=1)

            return x + pos # Add the positional embeddings to the input x, which has shape (B, N+1, D). The positional embeddings are added element-wise to the input embeddings, allowing the model to incorporate positional information into the patch representations.
