"""
Package: color_modes / 颜色模式模块
Description: Color computation modules for different color types (SH, direction, MLP).
            Handles color point computation, optimizer parameters, and checkpoint management.
            不同颜色类型（SH、方向、MLP）的颜色计算模块，处理颜色点计算、优化器参数和检查点管理。
"""
import torch

from .base import spherical_to_cartesian


# ==================== Anchor Camera Computation / 锚点相机计算 ====================


def _farthest_point_sampling(points, num_samples):
    n = points.shape[0]
    if num_samples >= n:
        return torch.arange(n, dtype=torch.long, device=points.device)

    selected = torch.zeros(num_samples, dtype=torch.long, device=points.device)
    selected[0] = torch.randint(0, n, (1,), device=points.device).item()
    dist = torch.full((n,), float('inf'), device=points.device)

    for i in range(1, num_samples):
        last = points[selected[i - 1]]
        new_dist = torch.sum((points - last) ** 2, dim=-1)
        dist = torch.min(dist, new_dist)
        selected[i] = torch.argmax(dist)

    return selected


def _compute_anchor_cameras(camera_records, train_indices, color_points_num, device):
    all_camera_positions = []
    for item in camera_records:
        pose = item[1]
        cam_to_world = torch.inverse(pose)
        camera_center = cam_to_world[:3, 3].detach()
        all_camera_positions.append(camera_center)
    all_camera_positions = torch.stack(all_camera_positions, dim=0)

    if train_indices is not None:
        all_camera_positions = all_camera_positions[train_indices]

    total_cameras = len(all_camera_positions)

    if isinstance(color_points_num, str):
        if color_points_num != "all":
            raise ValueError(
                f"Invalid color_points_num: {color_points_num!r}. "
                f"Only 'all' or a positive integer is allowed. / 只允许 'all' 或正整数。"
            )
        anchor_camera_positions = all_camera_positions.to(device)
    elif color_points_num >= total_cameras:
        anchor_camera_positions = all_camera_positions.to(device)
    else:
        indices = _farthest_point_sampling(all_camera_positions, color_points_num)
        anchor_camera_positions = all_camera_positions[indices].to(device)

    return anchor_camera_positions


# ==================== Color Point Computation / 颜色点计算 ====================


def make_color_fn(model):
    config = model.color_coeffs_config
    if model.color_type == "SH":
        from .sh import compute_color_points_SH
        sh_order = config["sh_order"]

        def color_fn(poses, mu0, color_coeffs_points, triangles=None, training=True,
                     sample_positions=None):
            return compute_color_points_SH(poses, mu0, color_coeffs_points, sh_order,
                                           sample_positions=sample_positions)
    elif model.color_type == "direction":
        from .direction import compute_color_points_direction
        anchor_camera_positions = model.anchor_camera_positions
        num_nearest_anchors = config.get("num_nearest_anchors")
        angle_threshold = config.get("direction_angle_threshold")

        def color_fn(poses, mu0, color_coeffs_points, triangles=None, training=True,
                     sample_positions=None):
            return compute_color_points_direction(
                poses, mu0, color_coeffs_points,
                anchor_camera_positions, num_nearest_anchors,
                angle_threshold=angle_threshold,
                training=training,
                sample_positions=sample_positions)
    elif model.color_type == "mlp":
        from .mlp import compute_color_points_mlp
        render_net = model.render_net

        def color_fn(poses, mu0, color_coeffs_points, triangles=None, training=True,
                     sample_positions=None):
            return compute_color_points_mlp(render_net, poses, mu0, color_coeffs_points,
                                            triangles, training,
                                            sample_positions=sample_positions)
    else:
        raise ValueError(f"Unknown color_type: {model.color_type} / 未知的颜色类型：{model.color_type}")
    return color_fn


# ==================== Optimizer Parameters / 优化器参数 ====================


def get_optimizer_params(model, include_sigma=True):
    params = [
        {'params': [model.mu0], 'lr': model.train_params["lr_mu0"]},
    ]
    if include_sigma:
        params.append({'params': [model.sigma], 'lr': model.train_params["lr_sigma"]})
    params.append({'params': [model.color_coeffs_points], 'lr': model.train_params["lr_color_coeffs_points"]})
    if model.color_type == "mlp":
        params.append({'params': model.render_net.parameters(),
                        'lr': model.train_params["lr_color_coeffs_points"]})
    return params


# ==================== Checkpoint Management / 检查点管理 ====================


def get_checkpoint_data(model):
    extra = {}
    if model.color_type == "mlp":
        extra['render_net_state_dict'] = model.render_net.state_dict()
    if model.color_type == "direction" and model.anchor_camera_positions is not None:
        extra['anchor_camera_positions'] = model.anchor_camera_positions.detach().cpu()
    return extra


def load_checkpoint_data(model, checkpoint):
    if model.color_type == "mlp":
        if "render_net_state_dict" in checkpoint:
            model.render_net.load_state_dict(checkpoint["render_net_state_dict"])
    if model.color_type == "direction":
        model.anchor_camera_positions = checkpoint["anchor_camera_positions"].to(
            model.device, dtype=torch.float32)


# ==================== Post-Epoch Adjustment / Epoch 后调整 ====================


def post_epoch_adjust(model):
    if model.color_type == "direction":
        color_coeffs_points = model.color_coeffs_points
        with torch.no_grad():
            bias = color_coeffs_points[:, 5:]
            bias_mean = torch.mean(bias, dim=-1, keepdim=True)

            color_base = color_coeffs_points[:, :3]
            color_bias_dir_phi = color_coeffs_points[:, 4:5]
            color_bias_dir_theta = color_coeffs_points[:, 3:4]
            color_bias_dir = spherical_to_cartesian(color_bias_dir_theta, color_bias_dir_phi).squeeze(-2)

            color_coeffs_points[:, :3] = color_base + color_bias_dir * bias_mean
            color_coeffs_points[:, 5:] = bias - bias_mean