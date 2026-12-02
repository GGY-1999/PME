"""
Module: model / 模型参数管理
Description: PMEModel class holding all trainable parameters, color config,
             render net (MLP), checkpoint management, and mesh generation.
             PMEModel 类，持有所有可训练参数、颜色配置、渲染网络（MLP）、
             检查点管理和网格生成。
"""
import torch
import os
import json
import datetime
import open3d as o3d
import numpy as np
from scipy.spatial import KDTree
from utils.voxel_utils import voxel_downsample
from utils.mesh_utils import (
    fill_mesh_holes, filter_nan_vertices, point_cloud_smooth_knn,
    orient_normals_by_cameras,
)
from color_modes import _compute_anchor_cameras, get_checkpoint_data, load_checkpoint_data


class PMEModel:
    """
    PMEModel class for PME: holds trainable parameters, config, and checkpoint logic.
    PME 的 PMEModel 类：持有可训练参数、配置和检查点逻辑.
    """

    def __init__(self, device, train_params, color_coeffs_config,
                 output_path, uni_distance_begin, uni_distance,
                 truncation_range_ratio, num_sigma, init_sigma,
                 truncation_range, triangulation_type,
                 renderer_config, n_sample=None):
        self.device = device
        self.train_params = train_params
        self.color_coeffs_config = color_coeffs_config
        self.color_type = color_coeffs_config["color_type"]
        self.output_path = output_path
        self.checkpoint_path = ""
        self.start_epoch = 0

        self.uni_distance_begin = uni_distance_begin
        self.uni_distance = uni_distance
        self.truncation_range_ratio = truncation_range_ratio
        self.num_sigma = num_sigma
        self.init_sigma = init_sigma
        self.truncation_range = truncation_range
        self.triangulation_type = triangulation_type

        self.renderer_config = renderer_config
        self.renderer_type = renderer_config["type"]
        self.n_sample = n_sample

        self.mu0 = None
        self.sigma = None
        self.color_coeffs_points = None
        self.triangles = None
        self.render_net = None
        self.anchor_camera_positions = None

    # ==================== Checkpoint Save & Load / 检查点保存与加载 ====================

    def save_checkpoint(self, epoch, use_background, filename=None, suffix=""):
        if not os.path.exists(self.output_path):
            os.makedirs(self.output_path)
        ckpt = {
            'epoch': epoch,
            'mu0': self.mu0.detach(),
            'triangles': self.triangles,
            'color_coeffs_points': self.color_coeffs_points.detach(),
            'color_coeffs_config': self.color_coeffs_config,
            'use_background': use_background,
        }
        # sigma 仅 PMR 渲染器持有；其他渲染器不写入 checkpoint，避免冗余显存/存储
        if self.sigma is not None:
            ckpt['sigma'] = self.sigma.detach()
        ckpt.update(get_checkpoint_data(self))
        if filename is None:
            filename = f'checkpoint_{epoch}{suffix}.pth'
        path = os.path.join(self.output_path, filename)
        torch.save(ckpt, path)
        print(f"[PMEModel] save checkpoint: {filename} / 保存检查点：{filename}")
        return path

    def _build_render_net(self):
        from color_modes.mlp import RenderNet
        cfg = self.color_coeffs_config
        return RenderNet(
            dim_feature=cfg.get("mlp_dim_feature", 8),
            feature_c=cfg.get("mlp_feature_c", 64),
            device=self.device,
            view_pe=cfg.get("mlp_view_pe", 3),
            fea_pe=cfg.get("mlp_fea_pe", 0),
            btn_freq=cfg.get("mlp_btn_freq"),
        )

    def load_checkpoint(self, checkpoint_path):
        self.checkpoint_path = checkpoint_path
        checkpoint = torch.load(checkpoint_path, weights_only=False)

        if "color_coeffs_config" in checkpoint:
            self.color_coeffs_config = checkpoint["color_coeffs_config"]
            self.color_type = self.color_coeffs_config["color_type"]

        self.start_epoch = checkpoint["epoch"]
        self.mu0 = checkpoint["mu0"].to(self.device, dtype=torch.float32).requires_grad_(True)
        self.color_coeffs_points = checkpoint["color_coeffs_points"].to(
            self.device, dtype=torch.float32).requires_grad_(True)
        if "sigma" in checkpoint:
            self.sigma = checkpoint["sigma"].to(
                self.device, dtype=torch.float32).requires_grad_(True)
        else:
            if self.renderer_type == "PMR":
                raise ValueError("checkpoint is missing the 'sigma' field but the renderer is PMR / checkpoint 缺少 'sigma' 字段，但渲染器为 PMR")
            self.sigma = None
        self.triangles = checkpoint["triangles"].to(self.device)

        if self.color_type == "mlp":
            self.render_net = self._build_render_net()
        load_checkpoint_data(self, checkpoint)

        return checkpoint.get("use_background")

    # ==================== Init From Scratch / 从零初始化 ====================

    def init_from_scratch(self, json_data, ply_path, aabb, camera_records, train_indices):
        self.checkpoint_path = ""
        self.start_epoch = 0

        now = datetime.datetime.now()
        self.output_path = os.path.join(self.output_path, now.strftime("%Y%m%d_%H%M%S"))
        os.makedirs(self.output_path, exist_ok=True)
        with open(os.path.join(self.output_path, "setting.json"), "w") as f:
            json.dump(json_data, f, indent=4)

        print(f"[Init] output path: {self.output_path} / 输出路径：{self.output_path}")
        print(f"[Init] AABB: min={aabb['min']}, max={aabb['max']} / AABB 范围：min={aabb['min']}，max={aabb['max']}")
        print(f"[Init] uni_distance_begin={self.uni_distance_begin:.4f}, "
              f"uni_distance={self.uni_distance:.4f}, "
              f"renderer_type={self.renderer_type} / 单位距离初值={self.uni_distance_begin:.4f}，单位距离={self.uni_distance:.4f}，渲染器类型={self.renderer_type}")
        if self.renderer_type == "PMR":
            print(f"[Init] truncation_range_ratio={self.truncation_range_ratio}, "
                  f"num_sigma={self.num_sigma}, "
                  f"truncation_range={self.truncation_range:.4f}, "
                  f"init_sigma={self.init_sigma:.4f} / 截断范围比例={self.truncation_range_ratio}，num_sigma={self.num_sigma}，截断范围={self.truncation_range:.4f}，初始 sigma={self.init_sigma:.4f}")

        print("[Init] Step 1/4: loading and cropping point cloud... / 步骤 1/4：加载并裁剪点云...")
        pcd = self._load_and_crop_point_cloud(ply_path, aabb)
        num_points = pcd.point.positions.shape[0]
        print(f"[Init]   -> {num_points} points after AABB crop / AABB 裁剪后剩余 {num_points} 个点")

        num_anchor_cameras = None
        if self.color_type == "direction":
            color_points_num = self.color_coeffs_config.get("color_points_num", "all")
            self.anchor_camera_positions = _compute_anchor_cameras(
                camera_records, train_indices, color_points_num, self.device)
            num_anchor_cameras = self.anchor_camera_positions.shape[0]
            print(f"[Init]   -> anchor cameras: {num_anchor_cameras} / 锚点相机数量：{num_anchor_cameras}")

        color_coeffs = self._init_color_coeffs(pcd, num_points, num_anchor_cameras)

        print("[Init] Step 2/4: voxel downsampling... / 步骤 2/4：体素下采样...")
        xyz_np, new_features_np = self._voxel_downsample_cpu(pcd, color_coeffs)
        del pcd
        print(f"[Init]   -> {len(xyz_np)} points after downsampling / 下采样后剩余 {len(xyz_np)} 个点")

        print(f"[Init] Step 3/4: triangulation ({self.triangulation_type})... / 步骤 3/4：三角化（{self.triangulation_type}）...")
        if self.triangulation_type == "BPA":
            xyz_np, new_features_np, triangles = self._bpa_triangulation(
                xyz_np, new_features_np, camera_records
            )
        elif self.triangulation_type == "SPR":
            xyz_np, new_features_np, triangles = self._poisson_triangulation(
                xyz_np, new_features_np, camera_records
            )
        else:
            raise ValueError(f"Unknown triangulation type: {self.triangulation_type} / 未知的三角化类型：{self.triangulation_type}")
        print(f"[Init]   -> {len(xyz_np)} vertices, {triangles.shape[0]} triangles / -> {len(xyz_np)} 个顶点，{triangles.shape[0]} 个三角面")

        print("[Init] Step 4/4: creating trainable parameters... / 步骤 4/4：创建可训练参数...")
        self._create_trainable_params(xyz_np, new_features_np, triangles)

        print(f"[Init] done: {self.mu0.shape[0]} vertices, "
              f"{self.triangles.shape[0]} triangles / 完成：{self.mu0.shape[0]} 个顶点，{self.triangles.shape[0]} 个三角面")
        o3d.core.cuda.release_cache()

    # ==================== Point Cloud Loading / 点云加载 ====================

    def _load_and_crop_point_cloud(self, points_path, aabb):
        pcd = o3d.t.io.read_point_cloud(points_path)

        positions = pcd.point.positions.numpy()
        aabb_min_local = np.array(aabb["min"])
        aabb_max_local = np.array(aabb["max"])

        mask_np = np.all(
            (positions > aabb_min_local[None, :]) & (positions < aabb_max_local[None, :]),
            axis=-1,
        )
        mask = o3d.core.Tensor(mask_np)
        pcd = pcd.select_by_mask(mask)

        num_points = pcd.point.positions.shape[0]
        try:
            _ = pcd.point.colors
        except KeyError:
            default_colors = np.full((num_points, 3), 127.5, dtype=np.float32)
            pcd.point.colors = o3d.core.Tensor(default_colors)

        return pcd

    def _init_color_coeffs(self, pcd, num_points, num_anchor_cameras=None):
        if self.color_type == "SH":
            sh_order = self.color_coeffs_config["sh_order"]
            color_coeffs = np.zeros((num_points, (sh_order + 1) ** 2, 3)).astype(np.float32)
            color_coeffs[:, 0, :3] = (pcd.point.colors.numpy() / 255.0) * (2.0 * np.sqrt(np.pi))
            color_coeffs = color_coeffs.reshape(num_points, -1)
        elif self.color_type == "direction":
            assert num_anchor_cameras is not None, \
                "the direction color mode requires anchor camera positions"
            color_coeffs = np.zeros((num_points, 5 + num_anchor_cameras)).astype(np.float32)

            color_points = pcd.point.colors.numpy() / 255.0
            color_normal = np.linalg.norm(color_points, axis=-1, keepdims=True)
            color_phi = np.arcsin(color_points[:, 2:3] / (color_normal + 1e-6))
            color_theta = np.arctan2(color_points[:, 1:2], color_points[:, 0:1])
            color_phi[color_normal < 1e-6] = np.arcsin(1 / np.sqrt(3))
            color_theta[color_normal < 1e-6] = np.pi / 4

            eps_color = 1e-3
            color_coeffs[:, :3] = np.clip(color_points, eps_color, 1.0 - eps_color)
            color_coeffs[:, 3:4] = color_theta
            color_coeffs[:, 4:5] = color_phi
        elif self.color_type == "mlp":
            mlp_dim = self.color_coeffs_config.get("mlp_dim_feature", 8)
            color_coeffs = np.random.randn(num_points, mlp_dim).astype(np.float32) * 0.01
        else:
            raise ValueError(f"Unknown color_type: {self.color_type} / 未知的颜色类型：{self.color_type}")

        return color_coeffs

    def _voxel_downsample_cpu(self, pcd, color_coeffs):
        xyz_np = pcd.point.positions.numpy()
        features_np = color_coeffs
        # sigma 仅 PMR 渲染器持有；其他渲染器不处理 sigma（置 None）
        sigma_np = np.zeros(xyz_np.shape[0], dtype=np.float32) if self.renderer_type == "PMR" else None
        if self.triangulation_type == "BPA":
            voxel_size = self.uni_distance_begin
        elif self.triangulation_type == "SPR":
            voxel_size = 2 * self.uni_distance_begin
        else:
            raise ValueError(f"Unknown triangulation type: {self.triangulation_type} / 未知的三角化类型：{self.triangulation_type}")
        new_xyz_np, new_features_np, _, _ = voxel_downsample(
            xyz_np, features_np, sigma_np, voxel_size
        )
        return new_xyz_np, new_features_np

    # ==================== Triangulation / 三角化 ====================

    def _extract_camera_centers(self, camera_records):
        centers = []
        for item in camera_records:
            pose = item[1]
            c2w = np.linalg.inv(pose.cpu().numpy())
            centers.append(c2w[:3, 3])
        return np.stack(centers)

    def _poisson_triangulation(self, xyz_np, features_np, camera_records):
        xyz_orig = xyz_np.copy()
        features_orig = features_np.copy() if features_np is not None else None

        print(f"  [Tri] KNN smoothing ({len(xyz_np)} points)... / KNN 平滑（{len(xyz_np)} 个点）...")
        xyz_np = point_cloud_smooth_knn(
            xyz_np, k=15, k_normal=30, iterations=1, disp_scale=0.8, clip_scale=1.0
        )

        print("  [Tri] normal estimation... / 法线估计...")
        pcd_temp = o3d.t.geometry.PointCloud(o3d.core.Tensor(xyz_np))
        pcd_temp.estimate_normals(max_nn=30, radius=self.uni_distance_begin * 4)
        normals = pcd_temp.point.normals.cpu().numpy().astype(np.float32)

        print("  [Tri] normal orientation... / 法线定向...")
        cam_centers = self._extract_camera_centers(camera_records)
        normals = orient_normals_by_cameras(xyz_np, normals, cam_centers)

        print(f"  [Tri] Screened Poisson reconstruction (width={self.uni_distance_begin:.4f})... / Screened Poisson 重建（width={self.uni_distance_begin}）...")
        pcd_legacy = o3d.geometry.PointCloud()
        pcd_legacy.points = o3d.utility.Vector3dVector(xyz_np.astype(np.float64))
        pcd_legacy.normals = o3d.utility.Vector3dVector(normals.astype(np.float64))

        mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
            pcd_legacy, width=self.uni_distance_begin, linear_fit=True
        )
        print(f"  [Tri]   -> {len(mesh.vertices)} vertices, {len(mesh.triangles)} triangles / -> {len(mesh.vertices)} 个顶点，{len(mesh.triangles)} 个三角面")

        print("  [Tri] density filtering (quantile=0.05)... / 密度过滤（分位数=0.05）...")
        density_thresh = np.quantile(densities, 0.05)
        vertices_to_remove = densities < density_thresh
        mesh.remove_vertices_by_mask(vertices_to_remove)
        print(f"  [Tri]   -> {len(mesh.vertices)} vertices, {len(mesh.triangles)} triangles / -> {len(mesh.vertices)} 个顶点，{len(mesh.triangles)} 个三角面")

        print("  [Tri] distance filtering (P90, min=uni_distance_begin*1.5)... / 距离过滤（P90，min=uni_distance_begin*1.5）...")
        mesh_xyz = np.asarray(mesh.vertices).astype(np.float64)
        tree_dist = KDTree(xyz_orig.astype(np.float64))
        mesh_dists, _ = tree_dist.query(mesh_xyz, k=1)
        print(f"  [Tri]   mesh->point distance: min={mesh_dists.min():.4f} "
              f"median={np.median(mesh_dists):.4f} max={mesh_dists.max():.4f}")

        dist_percentile = 90
        dist_thresh_p90 = np.percentile(mesh_dists, dist_percentile)
        dist_thresh_abs = self.uni_distance_begin * 1.5
        dist_thresh = max(dist_thresh_p90, dist_thresh_abs)
        dist_remove = mesh_dists > dist_thresh
        print(f"  [Tri]   distance threshold: P{dist_percentile}={dist_thresh_p90:.4f}, "
              f"abs_min={dist_thresh_abs:.4f}, final={dist_thresh:.4f}, "
              f"removing {dist_remove.sum()} vertices")
        mesh.remove_vertices_by_mask(dist_remove)

        xyz_np = np.asarray(mesh.vertices).astype(np.float32)
        triangles_np = np.asarray(mesh.triangles).astype(np.int32)

        if features_orig is not None:
            print("  [Tri] color mapping (nearest neighbor)... / 颜色映射（最近邻）...")
            tree_color = KDTree(xyz_orig)
            _, nn_idx = tree_color.query(xyz_np, k=1)
            features_np = features_orig[nn_idx].astype(np.float32)
        else:
            features_np = None

        print("  [Tri] hole filling... / 补洞...")
        hole_mesh = o3d.geometry.TriangleMesh()
        hole_mesh.vertices = o3d.utility.Vector3dVector(xyz_np.astype(np.float64))
        hole_mesh.triangles = o3d.utility.Vector3iVector(triangles_np.astype(np.int32))
        triangles_filled = fill_mesh_holes(
            hole_mesh, max_hole_edges=self.train_params.get("reconnect_max_hole_edges", 10))
        print(f"  [Tri]   -> {len(triangles_filled)} triangles / -> {len(triangles_filled)} 个三角面")

        print("  [Tri] NaN filtering... / NaN 过滤...")
        xyz_np, triangles_np, features_np, _ = filter_nan_vertices(
            xyz_np, triangles_filled, features_np
        )

        triangles = torch.from_numpy(triangles_np).to(self.device)
        return xyz_np, features_np, triangles

    def _bpa_triangulation(self, xyz_np, features_np, camera_records):
        print(f"  [Tri] KNN smoothing ({len(xyz_np)} points)... / KNN 平滑（{len(xyz_np)} 个点）...")
        xyz_np = point_cloud_smooth_knn(
            xyz_np, k=15, k_normal=30, iterations=1, disp_scale=0.8, clip_scale=1.0
        )

        print("  [Tri] normal estimation... / 法线估计...")
        pcd_temp = o3d.t.geometry.PointCloud(o3d.core.Tensor(xyz_np))
        pcd_temp.estimate_normals(max_nn=30, radius=self.uni_distance_begin * 4)
        normals = pcd_temp.point.normals.cpu().numpy().astype(np.float32)

        print("  [Tri] normal orientation... / 法线定向...")
        cam_centers = self._extract_camera_centers(camera_records)
        normals = orient_normals_by_cameras(xyz_np, normals, cam_centers)

        print(f"  [Tri] Ball-Pivoting reconstruction (radii=[{self.uni_distance_begin:.4f}])... / Ball-Pivoting 重建（radii=[{self.uni_distance_begin}]）...")
        pcd_legacy = o3d.geometry.PointCloud()
        pcd_legacy.points = o3d.utility.Vector3dVector(xyz_np.astype(np.float64))
        pcd_legacy.normals = o3d.utility.Vector3dVector(normals.astype(np.float64))

        radii = [self.uni_distance_begin]
        mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_ball_pivoting(
            pcd_legacy, o3d.utility.DoubleVector(radii)
        )
        print(f"  [Tri]   -> {len(mesh.vertices)} vertices, {len(mesh.triangles)} triangles / -> {len(mesh.vertices)} 个顶点，{len(mesh.triangles)} 个三角面")

        xyz_np = np.asarray(mesh.vertices).astype(np.float32)
        triangles_np = np.asarray(mesh.triangles).astype(np.int32)

        print("  [Tri] hole filling... / 补洞...")
        hole_mesh = o3d.geometry.TriangleMesh()
        hole_mesh.vertices = o3d.utility.Vector3dVector(xyz_np.astype(np.float64))
        hole_mesh.triangles = o3d.utility.Vector3iVector(triangles_np.astype(np.int32))
        triangles_filled = fill_mesh_holes(
            hole_mesh, max_hole_edges=self.train_params.get("reconnect_max_hole_edges", 10))
        print(f"  [Tri]   -> {len(triangles_filled)} triangles / -> {len(triangles_filled)} 个三角面")

        print("  [Tri] NaN filtering... / NaN 过滤...")
        xyz_np, triangles_np, features_np, _ = filter_nan_vertices(
            xyz_np, triangles_filled, features_np
        )

        triangles = torch.from_numpy(triangles_np).to(self.device)
        return xyz_np, features_np, triangles

    def _create_trainable_params(self, xyz_np, features_np, triangles):
        points_xyz = torch.from_numpy(xyz_np)
        points_color_coeffs = torch.from_numpy(features_np)
        assert points_xyz.shape[0] == points_color_coeffs.shape[0]
        assert points_xyz.shape[1] == 3

        self.triangles = triangles
        self.mu0 = points_xyz.to(self.device, dtype=torch.float32).requires_grad_(True)
        self.color_coeffs_points = points_color_coeffs.to(self.device, dtype=torch.float32).requires_grad_(True)
        if self.renderer_type == "PMR":
            self.sigma = (
                torch.ones((points_xyz.shape[0])) * self.init_sigma
            ).to(self.device, dtype=torch.float32).requires_grad_(True)
        else:
            self.sigma = None

        if self.color_type == "mlp":
            self.render_net = self._build_render_net()