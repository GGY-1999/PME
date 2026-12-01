"""
Module: voxel_utils / 体素化工具
Description: Utility functions for voxel-based point cloud downsampling.
             基于体素的点云下采样工具函数。
"""
import numpy as np


def voxel_downsample(xyz_np, features_np, sigma_np, voxel_size):
    """
    Downsample point cloud using voxel grid averaging / 使用体素网格平均法对点云进行下采样.
    
    Points within each voxel are averaged to produce a single representative point.
    Invalid (NaN/inf) points are filtered out before processing.
    每个体素内的点被平均化以产生单个代表点。处理前会过滤掉无效（NaN/inf）点。
    
    Args / 参数:
        xyz_np: Point positions (N, 3) / 点位置 (N, 3)
        features_np: Point features (N, C) / 点特征 (N, C)
        sigma_np: Point opacity values (N,) / 点不透明度值 (N,)。可为 None，表示不处理不透明度（非 PMR 渲染器）。
        voxel_size: Size of each voxel / 每个体素的大小
    
    Returns / 返回值:
        Tuple of (new_xyz, new_features, new_sigma, inverse_indices) / 
        (新点位置, 新特征, 新不透明度, 逆索引) 元组。sigma_np 为 None 时 new_sigma 也为 None。
    """
    has_sigma = sigma_np is not None
    if has_sigma:
        valid_mask = (
            np.isfinite(xyz_np).all(axis=1)
            & np.isfinite(features_np).all(axis=1)
            & np.isfinite(sigma_np)
        )
    else:
        valid_mask = np.isfinite(xyz_np).all(axis=1) & np.isfinite(features_np).all(axis=1)
    if not valid_mask.all():
        n_invalid = (~valid_mask).sum()
        print(f"[voxel_downsample] filtering {n_invalid} invalid points (NaN/inf)")
        xyz_np = xyz_np[valid_mask]
        features_np = features_np[valid_mask]
        if has_sigma:
            sigma_np = sigma_np[valid_mask]

    voxel_indices = np.floor(xyz_np / voxel_size).astype(np.int32)
    voxel_keys = (
        voxel_indices.view(np.dtype([("x", np.int32), ("y", np.int32), ("z", np.int32)]))
        .ravel()
    )
    unique_keys, inverse_indices, counts = np.unique(
        voxel_keys, return_inverse=True, return_counts=True
    )

    n_voxels = len(unique_keys)
    new_xyz = np.zeros((n_voxels, 3), dtype=np.float32)
    new_features = np.zeros((n_voxels, features_np.shape[1]), dtype=np.float32)

    np.add.at(new_xyz, inverse_indices, xyz_np)
    np.add.at(new_features, inverse_indices, features_np)
    new_xyz /= counts[:, None]
    new_features /= counts[:, None]

    if has_sigma:
        new_sigma = np.zeros(n_voxels, dtype=np.float32)
        np.add.at(new_sigma, inverse_indices, sigma_np)
        new_sigma /= counts
    else:
        new_sigma = None

    return new_xyz, new_features, new_sigma, inverse_indices