import math
import copy
import time
import torch
import torch.nn as nn
import math
from einops import rearrange
from itertools import repeat
import warnings
from collections import abc
import torch.nn.functional as F


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x

class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0., with_qkv=True):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5
        self.with_qkv = with_qkv
        if self.with_qkv:
           self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
           self.proj = nn.Linear(dim, dim)
           self.proj_drop = nn.Dropout(proj_drop)
        self.attn_drop = nn.Dropout(attn_drop)

    def forward(self, x):
        B, N, C = x.shape
        if self.with_qkv:
           qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
           q, k, v = qkv[0], qkv[1], qkv[2]
        else:
           qkv = x.reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
           q, k, v  = qkv, qkv, qkv

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        if self.with_qkv:
           x = self.proj(x)
           x = self.proj_drop(x)
        return x

def drop_path(x, drop_prob: float = 0., training: bool = False):
    if drop_prob == 0. or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1) 
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()  
    output = x.div(keep_prob) * random_tensor
    return output

class DropPath(nn.Module):
    def __init__(self, drop_prob=None):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)


def _ntuple(n):
    def parse(x):
        if isinstance(x, abc.Iterable):
            return x
        return tuple(repeat(x, n))
    return parse
to_2tuple = _ntuple(2)

def _no_grad_trunc_normal_(tensor, mean, std, a, b):
    def norm_cdf(x):
        
        return (1. + math.erf(x / math.sqrt(2.))) / 2.

    if (mean < a - 2 * std) or (mean > b + 2 * std):
        warnings.warn("mean is more than 2 std from [a, b] in nn.init.trunc_normal_. "
                      "The distribution of values may be incorrect.",
                      stacklevel=2)

    with torch.no_grad():
        l = norm_cdf((a - mean) / std)
        u = norm_cdf((b - mean) / std)
        
        tensor.uniform_(2 * l - 1, 2 * u - 1)
        
        tensor.erfinv_()

        tensor.mul_(std * math.sqrt(2.))
        tensor.add_(mean)

        tensor.clamp_(min=a, max=b)
        return tensor
    
def trunc_normal_(tensor, mean=0., std=1., a=-2., b=2.):
    return _no_grad_trunc_normal_(tensor, mean, std, a, b)

def clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for _ in range(N)])
    
#
class MultiHeadedAttention(nn.Module):
    def __init__(self, head, embed_size, dropout=0.1):
        super().__init__()
        
        assert embed_size % head == 0

        self.embed_size_each_head = embed_size // head

        self.head = head
        
        self.linears = clones(nn.Linear(embed_size, embed_size), 4)

        self.attn = None 

        self.dropout = nn.Dropout(p=dropout)

    def attention(self, query, key, value, mask=None, dropout=None):
        embed_size = query.size(-1) 
        scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(embed_size) 

        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        
        p_attn = F.softmax(scores, dim=-1)

        if dropout is not None:
            p_attn = dropout(p_attn)
        
        return torch.matmul(p_attn, value), p_attn
    
    def forward(self, query, key, value, mask=None):
        if mask is not None: 
            mask = mask.unsqueeze(1)
        
        batch_size = query.size(0)
        query, key, value = [
            model(x).view(batch_size, -1, self.head, self.embed_size_each_head).transpose(1, 2)
            for model, x in zip(self.linears, (query, key, value))
        ]
        
        x, self.attn = self.attention(query, key, value, mask, self.dropout)
        x = x.transpose(1, 2).contiguous().view(batch_size, -1, self.head * self.embed_size_each_head)

        return self.linears[-1](x)


class PatchEmbed(nn.Module):
    def __init__(self, size=96, surface_patch_size=(4, 4), 
                 isobar_patch_size=(3, 4, 4), surface_embed_dim=32, isobar_embed_dim=64,
                 surface_in_channels=5, isobar_in_channels=5):
        super().__init__()
        self.surface_proj = nn.Conv2d(surface_in_channels, surface_embed_dim, kernel_size=surface_patch_size, stride=surface_patch_size)
        self.isobar_proj = nn.Conv3d(isobar_in_channels, isobar_embed_dim, kernel_size=isobar_patch_size, stride=isobar_patch_size)
        self.num_patches = (size // surface_patch_size[0])**2

    def forward(self, x):            
        surface_x, isobar_x = x
        B, C, T, H, W = surface_x.shape
        surface_x = rearrange(surface_x, 'b c t h w -> (b t) c h w')
        surface_x = self.surface_proj(surface_x)
        W = surface_x.size(-1)
        surface_x = surface_x.flatten(2).transpose(1, 2)
        
        B, C, T, L, H, W = isobar_x.shape
        isobar_x = rearrange(isobar_x, 'b c t l h w -> (b t) c l h w')
        isobar_x = self.isobar_proj(isobar_x)
        W = isobar_x.size(-1)
        isobar_x = isobar_x.flatten(2).transpose(1, 2)
        x = torch.cat([surface_x, isobar_x], dim=2)
        return x, T, W

class Divided_Space_Time_Attention_Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop=0., attn_drop=0.,
                 drop_path=0.1, act_layer=nn.GELU, norm_layer=nn.LayerNorm, n_token=1):
        super().__init__()
        self.n_token = n_token

        self.norm1 = norm_layer(dim)
        self.attn = Attention(
           dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)

        self.temporal_norm1 = norm_layer(dim)
        self.temporal_attn = Attention(
            dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)

        ## drop path
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

    def forward(self, x, B, T, W):
        num_spatial_tokens = x.size(1) - self.n_token 
        H = num_spatial_tokens // W
        
        xt = rearrange(x, '(b t) n m -> (b n) t m',b=B,n=H*W+self.n_token,t=T) 
        res_temporal = self.drop_path(self.temporal_attn(self.temporal_norm1(xt))) 
        res_temporal = rearrange(res_temporal, '(b n) t m -> (b t) n m',b=B,n=H*W+self.n_token,t=T) 
        x = x + res_temporal 
        xs = x 
        res_spatial = self.drop_path(self.attn(self.norm1(xs))) 
        x = x + res_spatial 

        x = x + self.drop_path(self.mlp(self.norm2(x)))
        
        return x

class Cross_Attention_Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4., drop=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.attn_norm = norm_layer(dim)
        self.mlp_norm = norm_layer(dim)
        self.attn = MultiHeadedAttention(num_heads, dim, dropout=drop)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

    def forward(self, encoder_x, decoder_x):
        """
        encoder_x: (B, T1, embed_dim)
        decoder_x: (B, T2, embed_dim)
        """
        # 1. Self attention 
        residual = decoder_x
        decoder_x = self.attn_norm(decoder_x)
        decoder_x = residual + self.attn(decoder_x, decoder_x, decoder_x)

        # 2. Cross attention
        residual = decoder_x
        decoder_x = self.attn_norm(decoder_x)
        decoder_x = residual + self.attn(decoder_x, encoder_x, encoder_x)

        # 3. MLP
        decoder_x = decoder_x + self.mlp(self.mlp_norm(decoder_x))
        return decoder_x


def get_sinusoidal_time_encoding(T, D, device):
    position = torch.arange(T, dtype=torch.float32, device=device).unsqueeze(1)  
    div_term = torch.exp(torch.arange(0, D, 2, device=device).float() * (-math.log(10000.0) / D))  
    pe = torch.zeros(T, D, device=device)
    pe[:, 0::2] = torch.sin(position * div_term)  
    pe[:, 1::2] = torch.cos(position * div_term)  
    return pe.unsqueeze(0)

class EncoderDecoder(nn.Module):
    def __init__(self, input_size=96, surface_patch_size=(4, 4), isobar_patch_size=(2, 4, 4), 
                 surface_in_channels=7, isobar_in_channels=5, 
                 surface_embed_dim=32, isobar_embed_dim=64, 
                 embed_dim=768,
                 num_heads=12, depth=12,
                 drop_rate=0., attn_drop_rate=0., drop_path_rate=0.1, dropout=0., 
                 norm_layer=nn.LayerNorm, 
                 qkv_bias=False, qk_scale=None, mlp_ratio=4.,
                 n_artificial_variables=1,
                 ):
        super().__init__()
        self.n_artificial_variables = n_artificial_variables
        self.depth = depth
        self.dropout = nn.Dropout(dropout)
        self.embed_dim = embed_dim  # num_features for consistency with other models
        self.patch_embed = PatchEmbed(
            input_size, surface_patch_size, isobar_patch_size,
            surface_embed_dim, isobar_embed_dim, surface_in_channels, isobar_in_channels,
            )
        num_patches = self.patch_embed.num_patches

        # tokens
        self.n_token = 1
        self.token = nn.Parameter(torch.zeros(1, self.n_token, embed_dim))
        trunc_normal_(self.token, std=.02)
        
        # Positional Embeddings
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches+self.n_token, embed_dim))
        trunc_normal_(self.pos_embed, std=.02)
        self.pos_drop = nn.Dropout(p=drop_rate)
        
        # Time Embeddings, use sinusoidal_time_encoding instead of learnable.
        self.time_embed = nn.Parameter(torch.zeros(1, 100, embed_dim))
        trunc_normal_(self.time_embed, std=.02)
        self.time_drop = nn.Dropout(p=drop_rate)

        # Attention Blocks
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, self.depth)]  # stochastic depth decay rule
        self.blocks = nn.ModuleList([
            Divided_Space_Time_Attention_Block(
                dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, qk_scale=qk_scale,
                drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[i], norm_layer=norm_layer,
                n_token=self.n_token)
            for i in range(self.depth)])
        
        # norm
        self.norm = norm_layer(embed_dim)
        
        self.fuse = nn.Sequential(
            nn.Linear(embed_dim+n_artificial_variables, 2*embed_dim),
            nn.GELU(),
            nn.Linear(2*embed_dim, embed_dim),
        )
        
        # initial weights
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward_non1d_features(self, x):
        """
        x(X_surface, X_isobar)
        X_surface: (B, C, T, H, W)
        X_isobar: (B, C, T, L, H, W)
        """
        B = x[0].shape[0]
        x, T, W = self.patch_embed(x) 
        token = self.token.expand(x.size(0), -1, -1) 
        x = torch.cat((token, x), dim=1) 

        # positional embeddings
        x = x + self.pos_embed 
        x = self.pos_drop(x) 

        x = rearrange(x, '(b t) n d -> b t n d', b=B, t=T)
        x = x + get_sinusoidal_time_encoding(T, self.embed_dim, x.device)[:, :T].unsqueeze(2)
        x = rearrange(x, 'b t n d -> (b t) n d')

        # Attention blocks 
        for blk in self.blocks:
            x = blk(x, B, T, W)

        x = self.norm(x) 
        return x[:, :self.n_token] 

    def forward(self, x):
        """
        x(X_surface, X_isobar, X_artificial)
        X_surface: (B, C, T, H, W)
        X_isobar: (B, C, T, L, H, W)
        X_artificial: (B, T, n_artificial_variables)
        """
        B, C, T, H, W = x[0].shape 
        feature = self.forward_non1d_features(x[:2]) 
        feature = rearrange(feature, '(b t) n m -> b t n m', b=B, t=T) 
        feature = feature[:, :, 0, :] 
        
        if self.n_artificial_variables > 0:
            x_artificial = x[-1] 
            feature = torch.cat([feature, x_artificial], dim=-1) 
            feature = self.fuse(feature) 
        
        return feature

class CrossAttention(nn.Module):
    def __init__(self, dim, num_heads, depth):
        super().__init__()
        self.blocks = nn.ModuleList([Cross_Attention_Block(dim, num_heads) for i in range(depth)])
    
    def forward(self, encoder_x, decoder_x):
        for blk in self.blocks:
            decoder_x = blk(encoder_x, decoder_x)
        return decoder_x

class TIFNet(nn.Module):
    def __init__(self, 
                 input_size=72, 
                 surface_patch_size=(8, 8), 
                 isobar_patch_size=(3, 8, 8),
                 surface_in_channels=6,
                 isobar_in_channels=4,
                 surface_embed_dim=32,
                 isobar_embed_dim=64,
                 dropout=0.1,
                 num_heads = 2,
                 depth=2,
                 n_artificial_variables=1,
                 ):
        super().__init__()
        self.embed_dim = surface_embed_dim + isobar_embed_dim
        self.num_patches = (input_size // surface_patch_size[-1]) * (input_size // surface_patch_size[-1])
        
        self.pretrained=False
        self.encoder = EncoderDecoder(
            input_size=input_size, 
            surface_patch_size=surface_patch_size, 
            isobar_patch_size=isobar_patch_size, 
            surface_in_channels=surface_in_channels, 
            isobar_in_channels=isobar_in_channels, 
            surface_embed_dim=surface_embed_dim, 
            isobar_embed_dim=isobar_embed_dim, 
            embed_dim=self.embed_dim, 
            num_heads=num_heads, 
            depth=depth, 
            drop_rate=dropout,
            attn_drop_rate=dropout, 
            drop_path_rate=dropout, 
            dropout=dropout, 
            n_artificial_variables=n_artificial_variables,
        )
        self.decoder = EncoderDecoder(
            input_size=input_size, 
            surface_patch_size=surface_patch_size, 
            isobar_patch_size=isobar_patch_size, 
            surface_in_channels=surface_in_channels, 
            isobar_in_channels=isobar_in_channels, 
            surface_embed_dim=surface_embed_dim, 
            isobar_embed_dim=isobar_embed_dim, 
            embed_dim=self.embed_dim, 
            num_heads=num_heads, 
            depth=depth, 
            drop_rate=dropout,
            attn_drop_rate=dropout, 
            drop_path_rate=dropout, 
            dropout=dropout, 
            n_artificial_variables=0,   
        )
        self.head = nn.Linear(self.embed_dim, 1)
        self.cross_attn = CrossAttention(self.embed_dim, num_heads//2, depth//2)

    def forward(self, encoder_x_surface, encoder_x_isobar, encoder_x_artificial, decoder_x_surface, decoder_x_isobar):
        """
        encoder_x(X_surface, X_isobar, X_artificial)
        X_surface: (B, C, T, H, W)
        X_isobar: (B, C, T, L, H, W)
        X_artificial: (B, n_artificial_variables, T)
        decoder_x(X_surface, X_isobar)
        X_surface: (B, C, T, H, W)
        X_isobar: (B, C, T, L, H, W)
        """
        encoder_x = (encoder_x_surface, encoder_x_isobar, encoder_x_artificial)
        decoder_x = (decoder_x_surface, decoder_x_isobar)
        encoder_x = self.encoder(encoder_x)
        decoder_x = self.decoder(decoder_x)
        decoder_x = self.cross_attn(encoder_x, decoder_x) # (B, T2, embed_dim)
        pred = self.head(decoder_x).squeeze(-1) # (B, T2)
        return pred
