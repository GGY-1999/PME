"""
Module: sh / 球谐函数颜色模式
Description: Spherical Harmonics (SH) based color computation.
            基于球谐函数 (SH) 的颜色计算。
"""
import torch
from gsplat.cuda._wrapper import spherical_harmonics
from .base import compute_t_w1, compute_view_direction


def compute_color_points_SH(poses, mu0, color_coeffs_points, sh_order,
                             sample_positions=None):
    """
    Compute color points using Spherical Harmonics / 使用球谐函数计算颜色点.

    If sample_positions is provided (B, N, S, 3), computes per-sample colors
    (B, N, S, 3). Otherwise computes per-vertex colors (B, N, 3).
    如果提供了 sample_positions (B, N, S, 3)，则计算逐采样的颜色；
    否则计算逐顶点的颜色 (B, N, 3)。

    Args / 参数:
        poses: Camera poses (B, 4, 4) / 相机位姿
        mu0: Vertex positions (N, 3) / 顶点位置
        color_coeffs_points: SH color coefficients (N, C) / 球谐颜色系数
        sh_order: SH order / 球谐阶数
        sample_positions: Optional sample positions (B, N, S, 3) / 可选的采样位置

    Returns / 返回值:
        Tuple of (color_points, t_w1, None) / (颜色点, 变换矩阵, None) 元组
    """
    t_w1 = compute_t_w1(poses)
    color_coeffs_sh = color_coeffs_points.reshape(color_coeffs_points.shape[0], -1, 3)

    if sample_positions is not None:
        # 逐采样颜色计算 / Per-sample color computation
        B, N, S, _ = sample_positions.shape
        # 对每个采样位置计算视角方向 / Compute the view direction for each sample position
        direction = compute_view_direction(t_w1, sample_positions.reshape(B, N * S, 3))
        # SH 评估对每个采样位置 / Evaluate SH at each sample position
        color_coeffs_sh_expanded = color_coeffs_sh[None, :, None, :, :].repeat(B, 1, S, 1, 1)
        color_points = spherical_harmonics(sh_order, direction.reshape(B, N * S, 3),
                                           color_coeffs_sh_expanded.reshape(B, N * S, -1, 3))
        color_points = color_points.reshape(B, N, S, 3)
    else:
        direction = compute_view_direction(t_w1, mu0)
        color_points = spherical_harmonics(sh_order, direction,
                                           color_coeffs_sh[None, :, :, :].repeat(poses.shape[0], 1, 1, 1))

    return color_points, t_w1, None