"""
Module: probabilistic_renderer / 概率渲染器
Description: Probabilistic rasterization-based renderer using DiffProbabilisticRasterization.
            基于 DiffProbabilisticRasterization 的概率光栅化渲染器。

Architecture / 架构:
  This renderer implements the PMR framework:
  本渲染器实现 PMR 框架：
  - Model-space Gaussian sampling / 模型空间高斯采样
  - Per-sample color computation / 逐采样颜色计算
  - Importance weight computation (IS: p_target / p_proposal_detach) / 重要性权重计算
  - Camera-space coordinate transform / 相机空间坐标变换
  - CUDA rasterization via ProbabilisticRasterize.apply() / CUDA 光栅化

  Position gradients (mu0, sigma) flow through the importance weight formula
  via PyTorch autograd chain: grad_prob_weight -> prob_weight -> mu0, sigma.
  位置梯度通过 PyTorch autograd 链从 prob_weight 传播到 mu0 和 sigma。
"""
import math
import torch
from diff_prob_rasterize import ProbabilisticRasterize

from .base import BaseRenderer


class ProbabilisticRenderer(BaseRenderer):
    def __init__(self, color_fn, n_sample=5, num_sigma=3):
        self.color_fn = color_fn
        self.n_sample = n_sample
        self.num_sigma = num_sigma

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
        B = poses.shape[0]
        N = mu0.shape[0]
        # 总采样数 = 1 个中心采样(均值, 索引 0) + n_sample 个随机采样
        # Total samples = 1 center sample (mean, index 0) + n_sample random samples
        # 索引 0 固定为 mu0(均值)，索引 1..n_sample 为截断正态随机采样
        # Index 0 is fixed to mu0 (mean); indices 1..n_sample are truncated-normal random samples
        S = self.n_sample + 1
        EPSILON = 1e-5

        sigma_clamped = torch.clamp(sigma, min=EPSILON)

        # 阶段 2: 模型空间高斯采样 / Phase 2: Model-space Gaussian sampling
        # 采样语义：S = 1 个中心采样(均值 mu0, 索引 0) + n_sample 个随机采样(索引 1..n_sample)
        # Sampling semantics: S = 1 center sample (mean mu0, index 0) + n_sample random samples (indices 1..n_sample)
        # 采样位置统一 detach：mu0/sigma 的梯度不经过采样位置，也不经过颜色计算，
        # 而是仅通过重要性权重(IS)公式 prob_weight = p_target / p_target.detach() 传播。
        # Sample positions are detached: gradients of mu0/sigma flow ONLY through the
        # importance-weight (IS) formula, never through sampling positions or color.
        sigma_detached = sigma_clamped.detach()
        mu0_detached = mu0.detach()

        # 1) 中心采样：固定为均值 mu0，形状 (B, N, 1, 3) / Center sample: fixed to mean mu0, shape (B, N, 1, 3)
        center_sample = mu0_detached[None, :, None, :].expand(B, N, 1, 3)

        # 2) 随机采样：截断正态分位数采样，范围 ±num_sigma，形状 (B, N, n_sample, 3)
        #    Random samples: truncated-normal quantile sampling within ±num_sigma, shape (B, N, n_sample, 3)
        u = torch.rand((B, N, self.n_sample, 3), dtype=torch.float32, device=device)
        phi_upper = 0.5 * (1.0 + math.erf(self.num_sigma / math.sqrt(2.0)))
        phi_lower = 0.5 * (1.0 + math.erf(-self.num_sigma / math.sqrt(2.0)))
        u = u * (phi_upper - phi_lower) + phi_lower
        sample_uni = math.sqrt(2.0) * torch.erfinv(2.0 * u - 1.0)
        random_samples = sample_uni * sigma_detached[None, :, None, None] \
            + mu0_detached[None, :, None, :]

        # 3) 拼接：索引 0 为中心采样，索引 1..n_sample 为随机采样，形状 (B, N, S, 3)
        #    Concatenate: index 0 is the center sample, indices 1..n_sample are random samples, shape (B, N, S, 3)
        points_sample0 = torch.cat([center_sample, random_samples], dim=2)
        points_sample0 = points_sample0.detach()

        # ---- 逐采样颜色计算 / Per-Sample Color Computation ----
        # 颜色只允许产生对 color_coeffs_points 的梯度；此处 mu0 与采样位置均已 detach，
        # 保证色彩梯度绝不回传到 mu0/sigma（mu0/sigma 的唯一梯度入口是下方的 prob_weight）。
        # Color must only produce gradients w.r.t. color_coeffs_points; mu0 and the sample
        # positions are detached here so color gradients never reach mu0/sigma
        # (the ONLY gradient entry for mu0/sigma is prob_weight below).
        color_points, t01, bias_reg_loss = self.color_fn(
            poses, mu0_detached, color_coeffs_points,
            triangles=triangles,
            training=training,
            sample_positions=points_sample0)

        # ---- 重要性权重计算 / Importance Weight Computation ----
        # IS 权重：p_target / p_proposal_detach，是 mu0/sigma 的唯一梯度入口。
        # 注意 r_sq_target 中的 mu0 与 p_target 中的 sigma_clamped 均未 detach，
        # 因此梯度可由此处完整回传到 mu0/sigma。
        # IS weight: p_target / p_proposal_detach, the ONLY gradient entry for mu0/sigma.
        # Note: mu0 in r_sq_target and sigma_clamped in p_target are NOT detached,
        # so gradients flow back to mu0/sigma exclusively through here.
        r_sq_target = torch.sum((points_sample0 - mu0[None, :, None, :]) ** 2, dim=-1)

        norm = 1.0 / ((2 * math.pi) ** 1.5)
        p_target = norm / sigma_clamped[None, :, None] ** 3 \
                   * torch.exp(-0.5 * r_sq_target / sigma_clamped[None, :, None] ** 2)

        prob_weight = p_target / p_target.detach()

        # ---- Camera-Space Coordinate Transform / 相机空间坐标变换 ----
        points_sample0_flat = points_sample0.reshape(B, N * S, 3)
        points_sample1_flat = torch.einsum('bij,bnj->bni',
            t01[:, :3, :3], points_sample0_flat) + t01[:, None, :3, 3]
        points_sample1 = points_sample1_flat.reshape(B, N, S, 3)

        # ---- CUDA Probabilistic Rasterization / CUDA 概率光栅化 ----
        rasterize_result = ProbabilisticRasterize.apply(
            points_sample1,
            prob_weight,
            color_points,
            triangles,
            fx, fy, cx, cy, w, h,
            bg_color,
            debug,
        )

        return rasterize_result + (bias_reg_loss,)