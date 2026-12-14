import torch
from torch import nn
from einops import repeat

from .module import PreNorm, FeedForward, Attention, GradientReversalLayer, Projector


class Transformer(nn.Module):
    def __init__(self, dim, depth, heads, dim_head, mlp_dim, dropout= 0.0):
        super().__init__()
        self.layers = nn.ModuleList([])
        self.norm = nn.LayerNorm(dim)
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                PreNorm(dim, Attention(dim, heads= heads, dim_head= dim_head, dropout= dropout)),
                PreNorm(dim, FeedForward(dim, mlp_dim, dropout= dropout))
            ]))

    def forward(self, x, padding_mask= None, tap_at= None):
        z = None
        for layer, (attn, ff) in enumerate(self.layers):
            x = attn(x, padding_mask= padding_mask) + x
            x = ff(x) + x
            if tap_at is not None and layer + 1 == tap_at:
                z = x
        x = self.norm(x)
        
        return x, z


class TSViT(nn.Module):
    """Temporal-Spatial ViT for parcel classification."""
    def __init__(self, model_config):
        super().__init__()
        self.image_size = model_config['img_res']
        self.patch_size = model_config['patch_size']
        self.n_patches_1d = self.image_size // self.patch_size
        self.n_patches = self.n_patches_1d**2
        self.n_channels = model_config['n_channels']
        self.n_time_channels = model_config['n_time_channels']
        self.n_frames = model_config['n_frames']
        self.n_classes = model_config['n_classes']
        self.dim = model_config['dim']
        self.temporal_depth = model_config.get('temporal_depth', model_config.get('depth', 4))
        self.spatial_depth = model_config.get('spatial_depth', model_config.get('depth', 4))
        self.heads = model_config['heads']
        self.dim_head = model_config['dim_head']
        self.dropout = model_config['dropout']
        self.scale_dim = model_config['scale_dim']
        self.adversarial_head = model_config.get('adversarial_head', False)
        self.tap_layer = model_config.get('tap_layer', max(1, self.temporal_depth // 2))
        self.f_dim = model_config.get('f_dim', 64)
        
        # patch encoder
        kernel_size = (1, self.patch_size, self.patch_size)
        stride = (1, self.patch_size, self.patch_size)
        self.to_patch_embedding = nn.Conv3d(self.n_channels, self.dim, kernel_size= kernel_size, stride= stride)

        if self.n_time_channels > 0:
            self.to_temporal_embedding = nn.Linear(self.n_time_channels, self.dim)
            nn.init.xavier_uniform_(self.to_temporal_embedding.weight)
            nn.init.zeros_(self.to_temporal_embedding.bias)

        # temporal encoder
        if self.n_time_channels == 0:
            self.temporal_pos_embedding = nn.Parameter(torch.randn(1, 1, self.n_frames, self.dim))
            nn.init.normal_(self.temporal_pos_embedding, std= 0.02)
        self.temporal_token = nn.Parameter(torch.randn(1, self.n_classes, self.dim))
        nn.init.normal_(self.temporal_token, std= 0.02)
        self.temporal_transformer = Transformer(self.dim, self.temporal_depth, self.heads, self.dim_head,
                                                self.dim * self.scale_dim, self.dropout)
        
        # spatial encoder
        if self.spatial_depth > 0:
            self.spatial_pos_embedding = nn.Parameter(torch.randn(1, self.n_patches, self.dim))
            nn.init.normal_(self.spatial_pos_embedding, std= 0.02)
            self.spatial_token = nn.Parameter(torch.randn(1, 1, self.dim))
            nn.init.normal_(self.spatial_token, std= 0.02)
            self.spatial_transformer = Transformer(self.dim, self.spatial_depth, self.heads, self.dim_head, 
                                                   self.dim * self.scale_dim, self.dropout)

        # classification head
        self.mlp_head = nn.Linear(self.dim, 1)

        # projector
        if self.adversarial_head:
            self.adv_norm = nn.LayerNorm(self.dim)
            self.grl = GradientReversalLayer()
            self.projector = Projector(self.dim, 256, 128, self.f_dim)
        

    def forward(self, x, padding_mask= None):
        B, T, H, W, _ = x.shape
        assert (T == self.n_frames) and (H == self.image_size) and (W == self.image_size)

        pad_bt = padding_mask

        if padding_mask is not None:                                                                      # (B, T)
            pad_patch = repeat(padding_mask, 'B T -> (B N) T', N= self.n_patches)                         # (B*N, T)
            pad_cls = torch.zeros(B*self.n_patches, self.n_classes, dtype= torch.bool, device= x.device)  # (B*N, K)
            padding_mask = torch.cat((pad_cls, pad_patch), dim= 1)[:, None, None, :]                      # (B*N, 1, 1, K+T)

        
        # --- Preprocessing --------- #

        x = x.permute(0, 4, 1, 2, 3)                    # (B, C+P, T, H, W)
        if self.n_time_channels > 0:
            xt = x[:, -self.n_time_channels:, :, 0, 0]  # (B, P, T)        temporal features
            x  = x[:, :-self.n_time_channels, :]        # (B, C, T, H, W)  spectral features
        else:
            xt = None
        
        # apply 3D convolution to get patch embeddings from spectral features
        x = (self.to_patch_embedding(x)                     # (B, d, T, h, w)
                 .permute(0, 3, 4, 2, 1)                    # (B, h, w, T, d) 
                 .reshape(B, self.n_patches, T, self.dim))  # (B, N, T, d)
        # project temporal features into embedding space
        if xt is not None:
            xt = xt.permute(0, 2, 1)                    # (B, T, P)
            xt = self.to_temporal_embedding(xt)         # (B, T, d)
            xt = xt.unsqueeze(1)                        # (B, 1, T, d)
        
        if not getattr(self, '_norm_printed', False):
            xn  = x.norm(dim= -1)                                  # (B, N, T)
            xtn = xt.norm(dim= -1).expand_as(xn)                   # (B, N, T)
            real = (~pad_bt)[:, None, :].expand_as(xn) if pad_bt is not None else torch.ones_like(xn, dtype= torch.bool)
            print(f'patch emb norm {xn[real].mean().item():.3f} | PE norm {xtn[real].mean().item():.3f}', flush= True)
            self._norm_printed = True
            raise SystemExit

        
        # --- Temporal Transformer --------- #

        # temporal cls tokens
        Lt = repeat(self.temporal_token, '1 K d -> b K d', b= B*self.n_patches)

        # build temporal transformer input
        zt = (x + self.temporal_pos_embedding) if xt is None else (x + xt)  # (B, N, T, d)
        zt = zt.reshape(B*self.n_patches, T, self.dim)                      # (B*N, T, d)
        zt = torch.cat((Lt, zt), dim= 1)                                    # (B*N, K+T, d)

        # apply temporal transformer, returning feature representations for adversarial head if needed
        tap_layer = self.tap_layer if (self.adversarial_head and self.training) else None
        zt, z = self.temporal_transformer(zt, padding_mask, tap_layer)  # (B*N, K+T, d), (B*N, K+T, d)

        # retain temporally aware cls tokens
        zt = zt[:, :self.n_classes]  # (B*N, K, d)


        # --- Adversarial Head --------- #

        f = None
        if z is not None:
            z = z[:, :self.n_classes]                                   # (B*N, K, d)
            z = z.reshape(B, self.n_patches, self.n_classes, self.dim)  # (B, N, K, d)
            z = z.mean(dim= 1)                                          # (B, K, d)
            z = self.adv_norm(self.grl(z))
            z = z.mean(dim= 1)                                          # (B, d)
            f = self.projector(z)                                       # (B, f)


        # --- Spatial Transformer --------- #

        # class-wise patch features
        zs = (zt.reshape(B, self.n_patches, self.n_classes, self.dim)  # (B, N, K, d)
                .permute(0, 2, 1, 3)                                   # (B, K, N, d)
                .reshape(B*self.n_classes, self.n_patches, self.dim))  # (B*K, N, d)

        if self.spatial_depth == 0:
            zs = zs.mean(dim= 1)
        else:
            # spatial cls tokens
            Ls = repeat(self.spatial_token, '1 1 d -> b 1 d', b= B*self.n_classes)

            # build spatial transformer input
            zs = zs + self.spatial_pos_embedding
            zs = torch.cat([Ls, zs], dim= 1)  # (B*K, 1+N, d)

            # apply spatial transformer
            zs, _ = self.spatial_transformer(zs)

            # retain global cls tokens for parcel classification
            zs = zs[:, 0]  # (B*K, d)


        # --- Classification Head --------- #

        # make class predictions
        y = self.mlp_head(zs)             # (B*K, 1)
        y = y.reshape(B, self.n_classes)  # (B, K)
        
        return y, f
