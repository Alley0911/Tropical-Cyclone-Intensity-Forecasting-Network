'''
Author: Alley
Date: 2025-08-27 21:14:22
LastEditors: Alley
LastEditTime: 2025-08-27 21:20:51
Description: 文件描述
'''
from .TIFNet import TIFNet
from .Normalize import X_1d_Normalize_Z_Score, X_surface_Normalize_Z_Score, X_isobar_Normalize_Z_Score, Y_Normalize_Z_Score


def create_model(config):
    n_artificial_variables = len(config.get('artificial_variables', 0))
    input_size = config.selected_latlon_dim
    surface_patch_size = config.get('surface_patch_size', (4, 4))
    isobar_patch_size = config.get('isobar_patch_size', (2, 4, 4))
    surface_in_channels = config.get('n_surface_variables', 6)
    isobar_in_channels = config.get('n_isobar_variables', 5)
    surface_embed_dim = config.get('surface_embed_dim', 32)
    isobar_embed_dim = config.get('isobar_embed_dim', 64)
    dropout = config.get('dropout', 0.1)
    num_heads = config.get('num_heads', 12)     
    depth = config.get('depth', 12)
    
    return TIFNet(
        input_size=input_size,
        surface_patch_size=surface_patch_size,
        isobar_patch_size=isobar_patch_size,
        surface_in_channels=surface_in_channels,
        isobar_in_channels=isobar_in_channels,
        surface_embed_dim=surface_embed_dim,
        isobar_embed_dim=isobar_embed_dim,
        dropout=dropout,
        num_heads=num_heads,
        depth=depth,
        n_artificial_variables=n_artificial_variables,
    )

def create_normalizer():
    return X_1d_Normalize_Z_Score(), X_surface_Normalize_Z_Score(), X_isobar_Normalize_Z_Score(), Y_Normalize_Z_Score()
        