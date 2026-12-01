"""
Module: nvdiffrast_renderer / Nvdiffrast 渲染器
Description: Renderer using nvdiffrast for GPU-accelerated differentiable rasterization.
            使用 nvdiffrast 进行 GPU 加速可微光栅化的渲染器。
"""
import torch
import nvdiffrast.torch as dr

from .base import BaseRenderer


class NvdiffrastRenderer(BaseRenderer):
    def __init__(self, color_fn):
        self.color_fn = color_fn
        self.gl_ctx = dr.RasterizeCudaContext()

    def render(
        self,
        mu0: torch.Tensor,
        sigma: torch.Tensor,
        color_coeffs_points: torch.Tensor,
        triangles: torch.Tensor,
        poses: torch.Tensor,
        fx: float, fy: float, cx: float, cy: float,
        w: int, h: int,
        bg_color: torch.Tensor = None,
        debug: bool = False,
        training: bool = True,
        hard_mu0: bool = False,
    ):
        device = mu0.device
        batch_size = poses.shape[0]
        num_vertices = mu0.shape[0]

        color_points, t01, bias_reg_loss = self.color_fn(
            poses, mu0, color_coeffs_points,
            triangles=triangles,
            training=training,
            sample_positions=None)

        ones = torch.ones(num_vertices, 1, device=device)
        mu0_h = torch.cat([mu0, ones], dim=1)

        cam = torch.bmm(
            t01, mu0_h.T.unsqueeze(0).expand(batch_size, -1, -1)
        )
        cam = cam.transpose(1, 2)

        cam_z = cam[:, :, 2]
        valid_depth = -cam_z[cam_z < 0]
        if valid_depth.numel() > 0:
            near = valid_depth.min().item() * 0.5
            far = valid_depth.max().item() * 2.0
        else:
            near = 0.01
            far = 100.0
        near = max(near, 1e-6)
        far = max(far, near + 1e-6)

        proj_mat = torch.zeros(4, 4, device=device)
        proj_mat[0, 0] = 2.0 * fx / w
        proj_mat[0, 2] = 1.0 - 2.0 * cx / w
        proj_mat[1, 1] = -2.0 * fy / h
        proj_mat[1, 2] = 1.0 - 2.0 * cy / h
        proj_mat[2, 2] = -(far + near) / (far - near)
        proj_mat[2, 3] = -2.0 * far * near / (far - near)
        proj_mat[3, 2] = -1.0

        clip = torch.bmm(
            cam, proj_mat.T.unsqueeze(0).expand(batch_size, -1, -1)
        )

        tri = triangles.int().contiguous()

        rast_out, _ = dr.rasterize(
            self.gl_ctx, clip, tri, (h, w), grad_db=True
        )

        color, _ = dr.interpolate(color_points.contiguous(), rast_out, tri)
        color = color[:, :, :, :3]

        depth = rast_out[:, :, :, 2]

        tri_raw = rast_out[:, :, :, 3:4]
        depth_ch = rast_out[:, :, :, 2:3]
        tri_idx = torch.where(
            depth_ch > 0,
            tri_raw.int(),
            torch.tensor(-1, device=device, dtype=torch.int32),
        )

        img_render = color
        if bg_color is not None:
            no_hit = (tri_idx < 0).float()
            img_render = color * (1.0 - no_hit) + bg_color * no_hit

        img_mu0 = img_render
        depth_mu0 = depth
        tri_pixel_mu0 = tri_idx
        tri_pixel_sample = tri_idx

        return (
            img_render,
            depth,
            tri_pixel_sample,
            depth_mu0,
            img_mu0,
            tri_pixel_mu0,
            bias_reg_loss,
        )