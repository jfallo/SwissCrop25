import torch
from torch import nn
from einops import repeat
from einops.layers.torch import Rearrange
from .module import Attention, PreNorm, FeedForward, GradientReversalLayer, Discriminator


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

    def forward(self, x, key_padding_mask= None, tap_at= None):
        mid_features = None
        for layer, (attn, ff) in enumerate(self.layers):
            x = attn(x, key_padding_mask= key_padding_mask) * 0.1 + x
            x = ff(x) * 0.1 + x
            if tap_at is not None and layer + 1 == tap_at:
                mid_features = x
        x = self.norm(x)
        
        return (x, mid_features) if tap_at is not None else x


class TSViT(nn.Module):
    """Temporal-Spatial ViT for object classification."""
    def __init__(self, model_config):
        super().__init__()
        self.image_size = model_config['img_res']
        self.patch_size = model_config['patch_size']
        self.num_patches_1d = self.image_size//self.patch_size
        self.num_time_channels = model_config['num_time_channels']
        self.num_classes = model_config['num_classes']
        self.num_frames = model_config['max_seq_len']
        self.dim = model_config['dim']
        self.temporal_depth = model_config.get('temporal_depth', model_config.get('depth', 4))
        self.spatial_depth = model_config.get('spatial_depth', model_config.get('depth', 4))
        self.heads = model_config['heads']
        self.dim_head = model_config['dim_head']
        self.dropout = model_config['dropout']
        self.emb_dropout = model_config['emb_dropout']
        self.pool = model_config['pool']
        self.scale_dim = model_config['scale_dim']
        assert self.pool in {'cls', 'mean'}, 'pool type must be either cls (cls token) or mean (mean pooling)'
        num_patches = self.num_patches_1d ** 2
        patch_dim = (model_config['num_channels'] - model_config['num_time_channels']) * self.patch_size ** 2
        self.adversarial_head = model_config.get('adversarial_head', False)
        self.mid_features_layer = model_config.get('mid_features_layer', self.temporal_depth // 2)
        self.f_dim = model_config.get('f_dim', 64)
        
        # patch encoder
        self.to_patch_embedding = nn.Sequential(
            Rearrange('b t c (h p1) (w p2) -> (b h w) t (p1 p2 c)', p1= self.patch_size, p2= self.patch_size),
            nn.Linear(patch_dim, self.dim)
        )
        
        # temporal encoder
        if self.num_time_channels > 0:
            self.to_temporal_embedding_input = nn.Linear(self.num_time_channels, self.dim)
            nn.init.xavier_uniform_(self.to_temporal_embedding_input.weight)
            nn.init.zeros_(self.to_temporal_embedding_input.bias)
        self.temporal_token = nn.Parameter(torch.randn(1, self.num_classes, self.dim))
        nn.init.normal_(self.temporal_token, std= 0.02)
        self.temporal_transformer = Transformer(self.dim, self.temporal_depth, self.heads, self.dim_head,
                                                self.dim * self.scale_dim, self.dropout)
        
        # spatial encoder
        self.space_pos_embedding = nn.Parameter(torch.randn(1, num_patches, self.dim))
        nn.init.normal_(self.space_pos_embedding, std= 0.02)
        self.space_token = nn.Parameter(torch.randn(1, 1, self.dim))
        nn.init.normal_(self.space_token, std= 0.02)
        self.space_transformer = Transformer(self.dim, self.spatial_depth, self.heads, self.dim_head, 
                                             self.dim * self.scale_dim, self.dropout)

        # classification head
        self.emb_drop = nn.Dropout(self.emb_dropout)
        self.mlp_head = nn.Sequential(nn.LayerNorm(self.dim),
                                      nn.Linear(self.dim, 1))

        # projector
        if self.adversarial_head:
            self.mid_features_norm = nn.LayerNorm(self.dim)
            self.grl = GradientReversalLayer()
            self.projector = Discriminator(self.num_classes * self.dim, 256, 128, self.f_dim)
        

    def forward(self, x):
        B, T, H, W, C = x.shape

        # --- Preprocessing --------- #
        
        x = x.permute(0, 1, 4, 2, 3)  # [B, T, C+P, H, W]
        
        # separate spectral and temporal features
        if self.num_time_channels > 0:
            xt = x[:, :, -self.num_time_channels:, 0, 0]  # [B, T, P]        temporal features
            x  = x[:, :, :-self.num_time_channels]        # [B, T, C, H, W]  spectral features
        else:
            xt = None
        
        # detect zero-padded timesteps before patch embedding
        is_real = x.abs().sum(dim= (2,3,4)) > 0  # (B, T)
        
        # divide images into patches and project into embedding space
        x = self.to_patch_embedding(x).reshape(B, -1, T, self.dim)  # [B, num_patches, T, dim]

        
        # --- Temporal Transformer --------- #
        
        # project temporal features into embedding space and add to patch embeddings
        if xt is not None:
            xt = self.to_temporal_embedding_input(xt).unsqueeze(1)   # [B, 1, T, dim]
            x  = x + xt
        
        # prepend global class tokens to each patch
        x = x.reshape(-1, T, self.dim)
        cls_temporal_tokens = repeat(self.temporal_token, '() N d -> b N d', b= B * self.num_patches_1d**2)
        x = torch.cat((cls_temporal_tokens, x), dim= 1)
        
        # build key_padding_mask: False for class tokens, True where timestep is empty
        B_flat = B * self.num_patches_1d ** 2
        is_real_flat = is_real.unsqueeze(1).expand(B, self.num_patches_1d**2, T).reshape(B_flat, T)
        cls_visible = torch.zeros(B_flat, self.num_classes, dtype= torch.bool, device= x.device)
        key_padding_mask = torch.cat([cls_visible, ~is_real_flat], dim= 1).view(B_flat, 1, 1, -1)

        tap_layer = self.mid_features_layer if (self.adversarial_head and self.training) else None
        # apply temporal transformer and retain class token representations
        out = self.temporal_transformer(x, key_padding_mask= key_padding_mask, tap_at= tap_layer)
        x, z = out if tap_layer is not None else (out, None)
        x = x[:, :self.num_classes]


        # --- Adversarial Head --------- #

        f = None
        if z is not None:
            z = z[:, :self.num_classes]
            z = z.reshape(B, self.num_patches_1d**2, self.num_classes, self.dim).mean(dim= 1)
            z = self.mid_features_norm(self.grl(z)).flatten(1)
            f = self.projector(z)


        # --- Spatial Transformer --------- #
                
        # rearrange for class-wise patch features ([B*num_patches, num_classes, dim] -> [num_classes, B*num_patches, dim])
        x = (x.reshape(B, self.num_patches_1d**2, self.num_classes, self.dim)
              .permute(0, 2, 1, 3)
              .reshape(B*self.num_classes, self.num_patches_1d**2, self.dim))
        
        # add spatial embeddings
        x = x + self.space_pos_embedding  #[:, :, :(n + 1)]
        # apply dropout
        x = self.emb_drop(x)

        # prepend local class tokens to each output class
        #cls_space_tokens = repeat(self.space_token, '() N d -> b N d', b= B * self.num_classes)
        #x = torch.cat((cls_space_tokens, x), dim= 1)
        
        # apply spatial transformer and extract class token representations
        x = self.space_transformer(x)[:, 0]


        # --- Classification Head --------- #

        # make class predictions
        y = self.mlp_head(x.reshape(-1, self.dim))
        y = y.reshape(B, self.num_classes)
        
        return y, f
