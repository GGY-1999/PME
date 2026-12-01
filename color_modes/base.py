"""
Module: base / 颜色模式基础函数
Description: Base utility functions for color computation including coordinate transformations
             and view direction calculation.
             颜色计算的基础工具函数，包括坐标变换和视角方向计算。
"""
import torch


# ==================== Coordinate Transformations / 坐标变换 ====================


def compute_t_w1(poses):
    """
    Compute transformed camera matrices with Z-axis flip / 计算带 Z 轴翻转的相机变换矩阵.
    
    Args / 参数:
        poses: Camera pose matrices (N, 4, 4) / 相机位姿矩阵 (N, 4, 4)
    
    Returns / 返回值:
        Transformed camera matrices / 变换后的相机矩阵
    """
    rotation_flip = torch.tensor([[1, 0, 0], [0, -1, 0], [0, 0, -1]],
                                dtype=torch.float32, device=poses.device)
    rotation_w1 = rotation_flip[None, :, :] @ poses[:, :3, :3]
    trans_w1 = rotation_flip[None, :, :] @ poses[:, :3, 3][:, :, None]
    t_w1 = torch.cat((rotation_w1, trans_w1), dim=-1)
    t_w1 = torch.cat((t_w1, torch.tensor([[0, 0, 0, 1]], dtype=torch.float32,
                     device=poses.device)[None, :, :].repeat(poses.shape[0], 1, 1)), dim=-2)
    return t_w1


def compute_view_direction(t_w1, mu0):
    """
    Compute view directions from cameras to vertices / 计算从相机到顶点的视角方向.
    
    Args / 参数:
        t_w1: Transformed camera matrices / 变换后的相机矩阵
        mu0: Vertex positions (N, 3) / 顶点位置 (N, 3)
    
    Returns / 返回值:
        View direction vectors / 视角方向向量
    """
    camera0 = torch.inverse(t_w1)[:, :3, 3]
    direction = camera0[:, None, :] - mu0[None, :, :]
    return direction


def spherical_to_cartesian(theta, phi):
    """
    Convert spherical coordinates to Cartesian / 将球面坐标转换为笛卡尔坐标.
    
    Args / 参数:
        theta: Azimuth angle / 方位角
        phi: Elevation angle / 仰角
    
    Returns / 返回值:
        Cartesian (x, y, z) coordinates / 笛卡尔 (x, y, z) 坐标
    """
    x = torch.cos(phi) * torch.cos(theta)
    y = torch.cos(phi) * torch.sin(theta)
    z = torch.sin(phi)
    return torch.stack([x, y, z], dim=-1)