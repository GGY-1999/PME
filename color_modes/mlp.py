"""
Module: mlp / MLP 颜色模式
Description: MLP-based color computation with spatial and directional networks.
            Handles vertex normal computation and neural rendering.
            基于 MLP 的颜色计算，包含空间和方向网络，处理顶点法线计算和神经渲染。
"""
import torch
import torch.nn.functional as F
from .base import compute_t_w1, compute_view_direction


# ==================== Positional Encoding / 位置编码 ====================


def positional_encoding(positions, freqs):
    """
    Apply positional encoding to input positions / 对输入位置应用位置编码.
    
    Args / 参数:
        positions: Input position tensor / 输入位置张量
        freqs: Number of frequency bands / 频带数量
    
    Returns / 返回值:
        Position-encoded tensor / 位置编码后的张量
    """
    freq_bands = (2 ** torch.arange(freqs).float()).to(positions.device)
    pts = (positions[..., None] * freq_bands).reshape(
        positions.shape[:-1] + (freqs * positions.shape[-1],))
    pts = torch.cat([torch.sin(pts), torch.cos(pts)], dim=-1)
    return pts


# ==================== Vertex Normal Computation / 顶点法线计算 ====================


def compute_vertex_normals(mu0, triangles):
    """
    Compute vertex normals by accumulating face normals / 通过累加面法线计算顶点法线.
    
    Args / 参数:
        mu0: Vertex positions (N, 3) / 顶点位置 (N, 3)
        triangles: Triangle indices (T, 3) / 三角形索引 (T, 3)
    
    Returns / 返回值:
        Vertex normals (N, 3) / 顶点法线 (N, 3)
    """
    triangles = triangles.to(mu0.device).long()
    num_vertices = mu0.shape[0]

    i0 = triangles[:, 0]
    i1 = triangles[:, 1]
    i2 = triangles[:, 2]

    assert i0.min() >= 0 and i0.max() < num_vertices, f"Triangle index out of bounds: i0 in [{i0.min().item()}, {i0.max().item()}], N={num_vertices}"
    assert i1.min() >= 0 and i1.max() < num_vertices, f"Triangle index out of bounds: i1 in [{i1.min().item()}, {i1.max().item()}], N={num_vertices}"
    assert i2.min() >= 0 and i2.max() < num_vertices, f"Triangle index out of bounds: i2 in [{i2.min().item()}, {i2.max().item()}], N={num_vertices}"

    v0 = mu0[i0]
    v1 = mu0[i1]
    v2 = mu0[i2]

    face_normals = torch.cross(v1 - v0, v2 - v0, dim=-1)

    v_nrm = torch.zeros_like(mu0)
    v_nrm.index_add_(0, i0, face_normals)
    v_nrm.index_add_(0, i1, face_normals)
    v_nrm.index_add_(0, i2, face_normals)

    norm_len = (v_nrm * v_nrm).sum(dim=-1, keepdim=True)
    v_nrm = F.normalize(v_nrm, dim=-1)
    v_nrm = torch.where(norm_len > 1e-20, v_nrm, F.normalize(mu0, dim=-1))
    return v_nrm


# ==================== RenderNet Module / 渲染网络模块 ====================


class RenderNet(torch.nn.Module):
    """
    Neural rendering network with spatial and directional MLPs / 包含空间和方向 MLP 的神经渲染网络.
    
    The network consists of:
    - Spatial MLP: processes vertex features to produce diffuse color, tint, and bottleneck
    - Directional MLP: processes view direction and bottleneck to produce specular color
    网络包含：
    - 空间 MLP：处理顶点特征生成漫反射颜色、色调和瓶颈特征
    - 方向 MLP：处理视角方向和瓶颈特征生成镜面反射颜色
    """
    def __init__(self, dim_feature=8, feature_c=64, device='cpu',
                 view_pe=3, fea_pe=0, btn_freq=None):
        """
        Initialize RenderNet / 初始化渲染网络.
        
        Args / 参数:
            dim_feature: Input feature dimension / 输入特征维度
            feature_c: Hidden layer channels / 隐藏层通道数
            device: Computation device / 计算设备
            view_pe: View direction positional encoding frequency / 视角方向位置编码频率
            fea_pe: Feature positional encoding frequency / 特征位置编码频率
            btn_freq: Bottleneck frequency range / 瓶颈频率范围
        """
        super(RenderNet, self).__init__()

        self.ch_cd = 3
        self.ch_s = 3
        self.ch_bottleneck = 128
        self.ch_normal_dot_viewdir = 1
        self.view_pe = view_pe
        self.fea_pe = fea_pe

        if btn_freq is not None and len(btn_freq) >= 2:
            self.btn_freq = torch.linspace(
                torch.log2(torch.tensor(btn_freq[0])),
                torch.log2(torch.tensor(btn_freq[1])),
                self.ch_bottleneck, device=device)
            self.btn_freq = torch.exp2(self.btn_freq)
        else:
            self.btn_freq = None

        in_dim = dim_feature
        if self.fea_pe > 0:
            in_dim += dim_feature * self.fea_pe * 2

        spatial_layers = [
            torch.nn.Linear(in_dim, feature_c), torch.nn.GELU(),
            torch.nn.Linear(feature_c, feature_c), torch.nn.GELU(),
            torch.nn.Linear(feature_c, self.ch_cd + self.ch_s + self.ch_bottleneck),
        ]
        self.spatial_mlp = torch.nn.Sequential(*spatial_layers).to(device)

        in_dim = self.ch_bottleneck + self.ch_normal_dot_viewdir
        if self.view_pe > -1:
            in_dim += 6
        if self.view_pe > 0:
            in_dim += 6 * self.view_pe * 2

        directional_layers = [
            torch.nn.Linear(in_dim, feature_c), torch.nn.GELU(),
            torch.nn.Linear(feature_c, feature_c), torch.nn.GELU(),
            torch.nn.Linear(feature_c, 3),
        ]
        self.directional_mlp = torch.nn.Sequential(*directional_layers).to(device)

    def spatial_mlp_forward(self, x):
        """Forward pass through spatial MLP / 空间 MLP 前向传播."""
        out = self.spatial_mlp(x)
        sections = [self.ch_cd, self.ch_s, self.ch_bottleneck]
        diffuse_color, tint, bottleneck = torch.split(out, sections, dim=-1)
        return diffuse_color, tint, bottleneck

    def directional_mlp_forward(self, x):
        """Forward pass through directional MLP / 方向 MLP 前向传播."""
        return self.directional_mlp(x)

    def reflect(self, viewdir, normal):
        """Compute reflection direction / 计算反射方向."""
        return 2 * (viewdir * normal).sum(dim=-1, keepdim=True) * normal - viewdir

    def forward(self, viewdir, normal, feature):
        """
        Forward pass of the rendering network / 渲染网络前向传播.
        
        Args / 参数:
            viewdir: View directions (B, V, 3) / 视角方向 (B, V, 3)
            normal: Vertex normals (B, V, 3) / 顶点法线 (B, V, 3)
            feature: Features broadcast to (B*V, F) / 已广播到 (B*V, F) 的特征
        
        Returns / 返回值:
            Rendered colors (B, N, 3) / 渲染颜色 (B, N, 3)
        """
        batch_size, num_vertices = viewdir.shape[:2]

        viewdir_flat = viewdir.reshape(batch_size * num_vertices, 3)
        normal_flat = normal.reshape(batch_size * num_vertices, 3)
        feature_flat = feature.reshape(batch_size * num_vertices, -1)

        # ---- Spatial MLP / 空间 MLP ----
        spa_mlp_input = [feature_flat]
        if self.fea_pe > 0:
            spa_mlp_input += [positional_encoding(feature_flat, self.fea_pe)]
        spa_mlp_input = torch.cat(spa_mlp_input, dim=-1)
        diffuse_color, tint, bottleneck = self.spatial_mlp_forward(spa_mlp_input)

        # ---- Reflection Direction / 反射方向 ----
        refdir = self.reflect(-viewdir_flat, normal_flat)

        if self.btn_freq is not None:
            bottleneck = bottleneck + torch.sin(bottleneck * self.btn_freq[None])

        # ---- Directional MLP / 方向 MLP ----
        normal_dot_viewdir = ((-viewdir_flat) * normal_flat).sum(dim=-1, keepdim=True)
        dir_mlp_input = [bottleneck, normal_dot_viewdir]

        if self.view_pe > -1:
            dir_mlp_input += [viewdir_flat]
        if self.view_pe > 0:
            dir_mlp_input += [positional_encoding(viewdir_flat, self.view_pe)]
        if self.view_pe > -1:
            dir_mlp_input += [refdir]
        if self.view_pe > 0:
            dir_mlp_input += [positional_encoding(refdir, self.view_pe)]

        dir_mlp_input = torch.cat(dir_mlp_input, dim=-1)
        specular_color = self.directional_mlp_forward(dir_mlp_input)

        raw_rgb = diffuse_color + tint * specular_color
        rgb = torch.sigmoid(raw_rgb)

        return rgb.reshape(batch_size, num_vertices, 3)


# ==================== MLP Color Computation / MLP 颜色计算 ====================


def compute_color_points_mlp(render_net, poses, mu0, color_coeffs_points, triangles, training=True,
                             sample_positions=None):
    """
    Compute color points using MLP-based rendering / 使用基于 MLP 的渲染计算颜色点.

    If sample_positions is provided (B, N, S, 3), computes per-sample colors
    (B, N, S, 3) by computing view directions to each sample and passing them
    through the MLP. Otherwise computes per-vertex colors (B, N, 3).
    如果提供了 sample_positions，则通过计算每个采样位置的视角方向并传递给 MLP
    来计算逐采样颜色；否则计算逐顶点颜色。
    
    Args / 参数:
        render_net: RenderNet module / 渲染网络模块
        poses: Camera poses / 相机位姿
        mu0: Vertex positions / 顶点位置
        color_coeffs_points: Color coefficients / 颜色系数
        triangles: Triangle indices / 三角形索引
        training: Whether in training mode / 是否处于训练模式
        sample_positions: Optional (B, N, S, 3) sample positions / 可选的采样位置
    
    Returns / 返回值:
        Tuple of (color_points, t_w1, None) / (颜色点, 变换矩阵, None) 元组
    """
    t_w1 = compute_t_w1(poses)

    if sample_positions is not None:
        B, N, S, _ = sample_positions.shape
        direction_flat = compute_view_direction(t_w1, sample_positions.reshape(B, N * S, 3))
        view_dir = direction_flat / (torch.norm(direction_flat, dim=-1, keepdim=True) + 1e-6)

        vertex_normals = compute_vertex_normals(mu0, triangles)
        normal = vertex_normals[None, :, None, :].expand(B, -1, S, -1)
        feature_per_sample = color_coeffs_points[None, :, None, :].expand(
            B, N, S, -1).reshape(B * N * S, -1)
        color_points = render_net(
            view_dir.reshape(B, N * S, 3).detach(),
            normal.reshape(B, N * S, 3).detach(),
            feature_per_sample
        )
        color_points = color_points.reshape(B, N, S, 3)
    else:
        direction = compute_view_direction(t_w1, mu0)
        view_dir = direction / (torch.norm(direction, dim=-1, keepdim=True) + 1e-6)

        vertex_normals = compute_vertex_normals(mu0, triangles)
        normal = vertex_normals[None, :, :].expand(view_dir.shape[0], -1, -1)

        feature_per_batch = color_coeffs_points[None, :, :].expand(
            view_dir.shape[0], -1, -1).reshape(-1, color_coeffs_points.shape[-1])
        color_points = render_net(view_dir.detach(), normal.detach(), feature_per_batch)

    return color_points, t_w1, None