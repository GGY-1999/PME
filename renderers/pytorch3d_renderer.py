"""
Module: pytorch3d_renderer / PyTorch3D 渲染器
Description: Renderer using PyTorch3D differentiable rasterization as a baseline backend.
             Provides the same 7-tuple interface as the PMR / nvdiffrast renderers so that the
             full training / topology / color optimization pipeline can be swapped via the
             JSON `renderer` field.
             使用 PyTorch3D 可微光栅化作为对比基线的渲染器。对外提供与 PMR / nvdiffrast
             渲染器一致的 7 元组接口，从而通过 JSON 的 `renderer` 字段即可全流程切换。

Alignment notes / 对齐说明:
  - Camera: OpenCV R/tvec/K is converted via `cameras_from_opencv_projection` (no manual
    focal-length to NDC conversion).
  - Lighting: SoftGouraudShader with AmbientLights + zero diffuse/specular so that vertex
    colors are used directly without being re-lit.
  - Background: black background (BlendParams.background_color=(0,0,0)), matching the
    black-background protocol.
"""
import torch
from pytorch3d.renderer import (
    AmbientLights,
    BlendParams,
    HardGouraudShader,
    Materials,
    MeshRasterizer,
    MeshRendererWithFragments,
    RasterizationSettings,
    SoftGouraudShader,
    TexturesVertex,
)
from pytorch3d.structures import Meshes
from pytorch3d.utils import cameras_from_opencv_projection

from .base import BaseRenderer


class Pytorch3DRenderer(BaseRenderer):
    def __init__(self, color_fn, blur_radius=1e-5, faces_per_pixel=1):
        self.color_fn = color_fn
        self.blur_radius = blur_radius
        self.faces_per_pixel = faces_per_pixel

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
        num_faces = triangles.shape[0]

        # Per-vertex color / 顶点颜色 (B, V, 3)
        color_points, t01, bias_reg_loss = self.color_fn(
            poses, mu0, color_coeffs_points,
            triangles=triangles,
            training=training,
            sample_positions=None)

        # OpenCV R/tvec/K -> PyTorch3D NDC camera / OpenCV 内外参转 PyTorch3D NDC 相机
        R = poses[:, :3, :3].contiguous()
        tvec = poses[:, :3, 3].contiguous()
        K = torch.zeros((batch_size, 3, 3), dtype=torch.float32, device=device)
        K[:, 0, 0] = fx
        K[:, 1, 1] = fy
        K[:, 0, 2] = cx
        K[:, 1, 2] = cy
        K[:, 2, 2] = 1.0
        image_size = torch.tensor(
            [[h, w]], dtype=torch.float32, device=device
        ).expand(batch_size, -1)
        cameras = cameras_from_opencv_projection(R, tvec, K, image_size)

        # Meshes: verts / faces / textures three-part construction
        # Meshes 三件套构造：顶点 / 面 / 顶点色
        verts = mu0.unsqueeze(0).expand(batch_size, -1, -1).contiguous()
        faces = triangles.to(torch.int64).unsqueeze(0).expand(batch_size, -1, -1).contiguous()
        textures = TexturesVertex(verts_features=color_points)
        meshes = Meshes(verts=verts, faces=faces, textures=textures)

        # Disable lighting so vertex colors are passed through unmodified.
        # 关闭光照，使顶点色不经二次光照直接输出。
        lights = AmbientLights(device=device)
        materials = Materials(
            device=device,
            ambient_color=((1.0, 1.0, 1.0),),
            diffuse_color=((0.0, 0.0, 0.0),),
            specular_color=((0.0, 0.0, 0.0),),
        )
        blend = BlendParams(
            sigma=1e-4,
            gamma=1e-4,
            background_color=(0.0, 0.0, 0.0),
        )

        def _rasterize(shader, blur_radius, faces_per_pixel):
            raster_settings = RasterizationSettings(
                image_size=(h, w),
                blur_radius=blur_radius,
                faces_per_pixel=faces_per_pixel,
                cull_backfaces=False,
                perspective_correct=True,
            )
            renderer = MeshRendererWithFragments(
                rasterizer=MeshRasterizer(cameras=cameras, raster_settings=raster_settings),
                shader=shader,
            )
            if training:
                return renderer(meshes)
            with torch.no_grad():
                return renderer(meshes)

        def _to_outputs(images, fragments):
            rgb = images[..., :3]
            depth = fragments.zbuf[..., 0:1]

            # Packed face index -> local face index, -1 marks background pixels.
            # 将 PyTorch3D 的 packed 面索引转回单网格局部面索引，-1 表示背景。
            pix_to_face = fragments.pix_to_face[..., 0:1]
            tri_idx = torch.where(
                pix_to_face >= 0,
                pix_to_face % num_faces,
                torch.full_like(pix_to_face, -1),
            ).to(torch.int32)

            img = rgb
            if bg_color is not None:
                hit = (tri_idx >= 0).float()
                img = rgb * hit + bg_color * (1.0 - hit)
            return img, depth, tri_idx

        # 主渲染：始终使用软渲染（带 blur），供训练损失与可视化对比使用。
        # Main render: always soft (blurred), used for training loss and visualization.
        soft_shader = SoftGouraudShader(
            cameras=cameras, lights=lights, materials=materials, blend_params=blend)
        images, fragments = _rasterize(soft_shader, self.blur_radius, self.faces_per_pixel)
        img_render, depth, tri_pixel_sample = _to_outputs(images, fragments)

        # mu0 输出：默认与软渲染一致；hard_mu0=True 时额外用硬边渲染，保证删除/评估语义自洽。
        # mu0 outputs: alias soft render by default; use hard edges when hard_mu0=True.
        if hard_mu0:
            hard_shader = HardGouraudShader(
                cameras=cameras, lights=lights, materials=materials, blend_params=blend)
            images_h, fragments_h = _rasterize(hard_shader, 0.0, 1)
            img_mu0, depth_mu0, tri_pixel_mu0 = _to_outputs(images_h, fragments_h)
        else:
            img_mu0 = img_render
            depth_mu0 = depth
            tri_pixel_mu0 = tri_pixel_sample

        return (
            img_render,
            depth,
            tri_pixel_sample,
            depth_mu0,
            img_mu0,
            tri_pixel_mu0,
            bias_reg_loss,
        )