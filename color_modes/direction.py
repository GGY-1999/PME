"""
Module: direction / 方向颜色模式
Description: Direction-based color computation with inverse-angle-distance anchor weighting.
            Each vertex has anchor biases, and weights are computed based on angle distance
            between anchor and camera viewing directions.
            基于方向的颜色计算，使用逆角度距离锚点加权。每个顶点有锚点偏差，权重根据
            锚点和相机视角方向之间的角度距离计算。
"""
import torch
from .base import compute_t_w1, compute_view_direction, spherical_to_cartesian


def compute_color_points_direction(poses, mu0, color_coeffs_points,
                                   anchor_camera_positions, num_nearest_anchors=None,
                                   angle_threshold=None, training=True,
                                   sample_positions=None):
    """
    Direction-based color mode with inverse-angle-distance anchor weighting.
    基于逆角度距离锚点加权的方向颜色模式.

    Each vertex has P anchor biases (one per anchor camera). Per frame,
    we select the num_nearest_anchors anchor cameras closest (Euclidean)
    to the current camera position. All vertices in the same frame share
    the same set of K anchors. Weights are inverse angle distance between
    (anchor → vertex) and (camera → vertex) directions, normalized over K.

    If sample_positions is provided (B, N, S, 3), computes per-sample colors
    (B, N, S, 3) by computing bias_length per sample using sample positions
    for view direction and anchor direction, while color_base and bias_dir
    remain per-vertex (expanded to per-sample).
    如果提供了 sample_positions (B, N, S, 3)，则使用采样位置计算视角方向
    和锚点方向，逐采样计算 bias_length，而 color_base 和 bias_dir 保持不变
    （逐顶点，扩展到逐采样）。返回 (B, N, S, 3)。

    Color: color = base_rgb + bias_dir * clamp(bias_length, t_min, t_max)
      where [t_min, t_max] is the intersection of the ray
      base_rgb + bias_dir * t with the RGB cube [0,1]^3.
      bias_length = sum_k(weight_k * bias_k)
      weight_k = (1/(angle_k+eps)) / sum_j(1/(angle_j+eps))

    Args / 参数:
        poses:                  (B, 4, 4) camera poses / 相机位姿
        mu0:                    (N, 3) vertex positions / 顶点位置
        color_coeffs_points:      (N, 5+P) per-vertex parameters / 每顶点参数
                                col 0:3 = color_base (RGB) / 基础颜色 (RGB)
                                col 3   = bias_dir_theta / 偏差方向 theta
                                col 4   = bias_dir_phi / 偏差方向 phi
                                col 5:  = P bias values / P 个偏差值
        anchor_camera_positions: (P, 3) fixed anchor camera positions / 固定锚点相机位置
        num_nearest_anchors:    int or None, number of nearest anchors per frame / 每帧最近锚点数
                                (defaults to all P anchors) / (默认为所有 P 个锚点)
        angle_threshold:        float or None, in degrees. Used for both: / 角度阈值（度）
                                - training: defines neighbor pairs for bias smoothness loss / 训练：定义偏差平滑损失的邻居对
                                - eval: masks out anchors exceeding this angle, fallback to base_color / 评估：过滤超出角度的锚点，回退到基础颜色
        training:               bool, if True computes bias_reg_loss for smoothness regularization / 是否计算平滑正则化损失
        sample_positions:       Optional (B, N, S, 3) sample positions / 可选的采样位置

    Returns / 返回值:
        Tuple of (color_points, t_w1, bias_reg_loss) / (颜色点, 变换矩阵, 偏差正则损失) 元组
    """
    # ---- View Direction / Anchor Selection / 视角方向与锚点选择 ----
    t_w1 = compute_t_w1(poses)
    batch_size = poses.shape[0]
    n_anchors = anchor_camera_positions.shape[0]
    k_nearest = num_nearest_anchors if num_nearest_anchors is not None else n_anchors
    bias = color_coeffs_points[:, 5:]  # (N, P)

    # ---- Per-view Anchor Selection via Euclidean Distance / 基于欧氏距离的每视角锚点选择 ----
    cam_pos = torch.inverse(t_w1)[:, :3, 3]  # (B, 3)
    dist_sq = torch.sum((cam_pos[:, None, :] - anchor_camera_positions[None, :, :]) ** 2, dim=-1)  # (B, P)
    if k_nearest < n_anchors:
        _, per_view_idx = torch.topk(dist_sq, k=k_nearest, dim=-1, largest=False)  # (B, K)
    else:
        per_view_idx = torch.arange(n_anchors, device=poses.device)[None, :].expand(batch_size, -1)  # (B, P)

    # Gather selected anchors: (B, K, 3) / 收集选中的锚点
    selected_anchors = anchor_camera_positions[per_view_idx]

    # ---- Color Base and Bias Direction (per-vertex, shared) / 基础颜色和偏差方向（逐顶点，共享） ----
    raw_base = color_coeffs_points[:, :3]
    color_base = raw_base + (raw_base.clamp(1e-3, 1.0 - 1e-3) - raw_base).detach()
    color_base = color_base[None, :, :]
    color_bias_dir_phi = color_coeffs_points[:, 4:5][None, :, :]
    color_bias_dir_theta = color_coeffs_points[:, 3:4][None, :, :]
    color_bias_dir = spherical_to_cartesian(color_bias_dir_theta, color_bias_dir_phi).squeeze(-2)

    # ---- Ray-Box Intersection (per-vertex, shared) / 射线-盒子相交（逐顶点，共享） ----
    eps = 1e-4
    small_mask = color_bias_dir.abs() < eps
    t_hit0 = -color_base / color_bias_dir
    t_hit1 = (1 - color_base) / color_bias_dir
    t_entry = torch.minimum(t_hit0, t_hit1)
    t_exit = torch.maximum(t_hit0, t_hit1)
    t_entry = torch.where(small_mask, torch.full_like(t_entry, float('-inf')), t_entry)
    t_exit = torch.where(small_mask, torch.full_like(t_exit, float('inf')), t_exit)
    t_min = t_entry.max(dim=-1, keepdim=True).values.detach()
    t_max = t_exit.min(dim=-1, keepdim=True).values.detach()

    # ---- Branch: Per-sample or per-vertex / 分支：逐采样或逐顶点 ----
    if sample_positions is not None:
        # ============================================================
        # Per-sample color computation / 逐采样颜色计算
        # ============================================================
        B, N, S, _ = sample_positions.shape

        # Compute view directions to each sample / 计算到每个采样的视角方向
        direction_flat = compute_view_direction(t_w1, sample_positions.reshape(B, N * S, 3))
        direction = direction_flat.reshape(B, N, S, 3)
        direction_normal = direction / (torch.norm(direction, dim=-1, keepdim=True) + 1e-6)

        # Anchor directions from anchors to each sample / 锚点到每个采样的方向
        anchor_dirs = selected_anchors[:, None, None, :, :] - sample_positions[:, :, :, None, :]  # (B, N, S, K, 3)
        anchor_dirs = anchor_dirs / (torch.norm(anchor_dirs, dim=-1, keepdim=True) + 1e-6)

        # Angle distance per sample / 逐采样的角度距离
        dot = torch.sum(direction_normal[:, :, :, None, :] * anchor_dirs, dim=-1)  # (B, N, S, K)
        dot = torch.clamp(dot, -1.0 + 1e-7, 1.0 - 1e-7)
        angle_dist = torch.arccos(dot)

        # Bias gathering / 偏差值收集
        bias_selected = bias[None, :, :].expand(B, -1, -1)  # (B, N, P)
        bias_k = torch.gather(bias_selected, -1, per_view_idx[:, None, :].expand(-1, bias.shape[0], -1))  # (B, N, K)

        # Angle threshold filtering / 角度阈值过滤
        if angle_threshold is not None:
            threshold_rad = angle_threshold * (3.141592653589793 / 180.0)
            angle_mask = (angle_dist <= threshold_rad).float()

            inv_dist = 1.0 / (angle_dist + 1e-6)
            weights = inv_dist * angle_mask
            weight_sum = torch.sum(weights, dim=-1, keepdim=True)  # (B, N, S, 1)

            all_masked = (weight_sum < 1e-6).squeeze(-1)  # (B, N, S)
            weights = weights / (weight_sum + 1e-6)

            color_bias_length = torch.sum(weights * bias_k[:, :, None, :], dim=-1, keepdim=True)  # (B, N, S, 1)
        else:
            inv_dist = 1.0 / (angle_dist + 1e-6)
            weights = inv_dist / (torch.sum(inv_dist, dim=-1, keepdim=True) + 1e-6)

            color_bias_length = torch.sum(weights * bias_k[:, :, None, :], dim=-1, keepdim=True)  # (B, N, S, 1)

        # Bias smoothness regularization (computed on per-vertex anchor dirs) / 偏差平滑正则化
        bias_reg_loss = None
        if training and angle_threshold is not None:
            # Per-vertex anchor directions for regularization / 逐顶点锚点方向用于正则化
            anchor_dirs_v = selected_anchors[:, None, :, :] - mu0[None, :, None, :]  # (B, N, K, 3)
            anchor_dirs_v = anchor_dirs_v / (torch.norm(anchor_dirs_v, dim=-1, keepdim=True) + 1e-6)

            cos_kk = torch.sum(anchor_dirs_v.unsqueeze(-2) * anchor_dirs_v.unsqueeze(-3), dim=-1)
            cos_kk = torch.clamp(cos_kk, -1.0, 1.0)
            angles_vertex = torch.acos(cos_kk) * (180.0 / 3.141592653589793)
            neighbor_mask = (angles_vertex < angle_threshold) & (angles_vertex > 1e-3)

            bias_i = bias_k.unsqueeze(-1)
            bias_j = bias_k.unsqueeze(-2)
            diff_sq = (bias_i - bias_j).pow(2)
            num_pairs = neighbor_mask.sum() + 1e-6
            bias_reg_loss = (diff_sq * neighbor_mask).sum() / num_pairs

        # Clamp and compute per-sample colors / 裁剪并计算逐采样颜色
        color_bias_length = color_bias_length.clamp(t_min[:, :, None, :], t_max[:, :, None, :])
        color_points = color_base[:, :, None, :] + color_bias_dir[:, :, None, :] * color_bias_length
        color_points = color_points.reshape(B, N, S, 3)

        if angle_threshold is not None and all_masked.any():
            color_points = color_points.clone()
            color_points[all_masked] = color_base[:, :, None, :].expand(B, N, S, 3)[all_masked]
    else:
        # ============================================================
        # Original per-vertex color computation / 原始逐顶点颜色计算
        # ============================================================
        direction = compute_view_direction(t_w1, mu0)
        direction_normal = direction / (torch.norm(direction, dim=-1, keepdim=True) + 1e-6)

        anchor_dirs = selected_anchors[:, None, :, :] - mu0[None, :, None, :]  # (B, N, K, 3)
        anchor_dirs = anchor_dirs / (torch.norm(anchor_dirs, dim=-1, keepdim=True) + 1e-6)

        dot = torch.sum(direction_normal[:, :, None, :] * anchor_dirs, dim=-1)  # (B, N, K)
        dot = torch.clamp(dot, -1.0 + 1e-7, 1.0 - 1e-7)
        angle_dist = torch.arccos(dot)

        bias_selected = bias[None, :, :].expand(batch_size, -1, -1)  # (B, N, P)
        bias_k = torch.gather(bias_selected, -1, per_view_idx[:, None, :].expand(-1, bias.shape[0], -1))  # (B, N, K)

        if angle_threshold is not None:
            threshold_rad = angle_threshold * (3.141592653589793 / 180.0)
            angle_mask = (angle_dist <= threshold_rad).float()

            inv_dist = 1.0 / (angle_dist + 1e-6)
            weights = inv_dist * angle_mask
            weight_sum = torch.sum(weights, dim=-1, keepdim=True)

            all_masked = (weight_sum < 1e-6).squeeze(-1)
            weights = weights / (weight_sum + 1e-6)

            color_bias_length = torch.sum(weights * bias_k, dim=-1, keepdim=True)
        else:
            inv_dist = 1.0 / (angle_dist + 1e-6)
            weights = inv_dist / (torch.sum(inv_dist, dim=-1, keepdim=True) + 1e-6)

            color_bias_length = torch.sum(weights * bias_k, dim=-1, keepdim=True)

        bias_reg_loss = None
        if training and angle_threshold is not None:
            cos_kk = torch.sum(anchor_dirs.unsqueeze(-2) * anchor_dirs.unsqueeze(-3), dim=-1)
            cos_kk = torch.clamp(cos_kk, -1.0, 1.0)
            angles_vertex = torch.acos(cos_kk) * (180.0 / 3.141592653589793)
            neighbor_mask = (angles_vertex < angle_threshold) & (angles_vertex > 1e-3)

            bias_i = bias_k.unsqueeze(-1)
            bias_j = bias_k.unsqueeze(-2)
            diff_sq = (bias_i - bias_j).pow(2)
            num_pairs = neighbor_mask.sum() + 1e-6
            bias_reg_loss = (diff_sq * neighbor_mask).sum() / num_pairs

        color_bias_length = color_bias_length.clamp(t_min, t_max)
        color_points = color_base + color_bias_dir * color_bias_length

        if angle_threshold is not None and all_masked.any():
            color_points = color_points.clone()
            color_points[all_masked] = color_base.expand(batch_size, -1, -1)[all_masked]

    return color_points, t_w1, bias_reg_loss