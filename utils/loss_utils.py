"""
Module: loss_utils / 损失计算工具
Description: Utility functions for image quality metrics (SSIM, LPIPS, PSNR) and loss computation.
             图像质量度量（SSIM、LPIPS、PSNR）和损失计算的工具函数。
"""
import torch
import torch.nn.functional as F
import math


def delta_e_ciede2000(lab1, lab2, k_l=1.0, k_c=1.0, k_h=1.0):
    """
    Compute CIEDE2000 color difference (ΔE₀₀) in pure PyTorch, GPU-friendly / 使用纯 PyTorch 计算 CIEDE2000 色差（ΔE₀₀），支持 GPU.
    
    Args / 参数:
        lab1: CIELAB values [..., 3] (L: 0-100, a, b) / CIELAB 值 [..., 3]
        lab2: CIELAB values [..., 3] (L: 0-100, a, b) / CIELAB 值 [..., 3]
        k_l, k_c, k_h: Parametric weighting factors (default 1.0) / 参数化权重因子（默认 1.0）
    
    Returns / 返回值:
        delta_e: CIEDE2000 color difference [...] / CIEDE2000 色差 [...]
    """
    l_1, a_1, b_1 = lab1[..., 0], lab1[..., 1], lab1[..., 2]
    l_2, a_2, b_2 = lab2[..., 0], lab2[..., 1], lab2[..., 2]

    c1 = torch.sqrt(a_1 ** 2 + b_1 ** 2)
    c2 = torch.sqrt(a_2 ** 2 + b_2 ** 2)

    l_bar = (l_1 + l_2) / 2.0
    c_bar = (c1 + c2) / 2.0

    c_bar_7 = c_bar ** 7
    pow25_7 = 25.0 ** 7
    g_val = 0.5 * (1.0 - torch.sqrt(c_bar_7 / (c_bar_7 + pow25_7)))

    a1_prime = a_1 * (1.0 + g_val)
    a2_prime = a_2 * (1.0 + g_val)
    c1_prime = torch.sqrt(a1_prime ** 2 + b_1 ** 2)
    c2_prime = torch.sqrt(a2_prime ** 2 + b_2 ** 2)

    h1_prime = torch.atan2(b_1, a1_prime + 1e-12) % (2.0 * math.pi)
    h2_prime = torch.atan2(b_2, a2_prime + 1e-12) % (2.0 * math.pi)

    delta_l_prime = l_2 - l_1
    delta_c_prime = c2_prime - c1_prime

    delta_h_prime = h2_prime - h1_prime
    zero_chroma = (c1_prime * c2_prime) == 0.0

    delta_h_prime = torch.where(zero_chroma, torch.zeros_like(delta_h_prime), delta_h_prime)
    delta_h_prime = torch.where(
        (~zero_chroma) & (delta_h_prime > math.pi),
        delta_h_prime - 2.0 * math.pi,
        delta_h_prime
    )
    delta_h_prime = torch.where(
        (~zero_chroma) & (delta_h_prime < -math.pi),
        delta_h_prime + 2.0 * math.pi,
        delta_h_prime
    )

    delta_h_term = 2.0 * torch.sqrt(c1_prime * c2_prime) * torch.sin(delta_h_prime / 2.0)

    h_bar_prime = (h1_prime + h2_prime) / 2.0
    h_diff_abs = torch.abs(h1_prime - h2_prime)
    h_bar_prime = torch.where(
        zero_chroma,
        h1_prime + h2_prime,
        torch.where(h_diff_abs > math.pi, h_bar_prime + math.pi, h_bar_prime)
    )
    h_bar_prime = h_bar_prime % (2.0 * math.pi)

    t_val = (1.0
         - 0.17 * torch.cos(h_bar_prime - math.radians(30))
         + 0.24 * torch.cos(2.0 * h_bar_prime)
         + 0.32 * torch.cos(3.0 * h_bar_prime + math.radians(6))
         - 0.20 * torch.cos(4.0 * h_bar_prime - math.radians(63)))

    c_bar_prime = (c1_prime + c2_prime) / 2.0
    c_bar_prime_7 = c_bar_prime ** 7

    l_bar_minus_50_sq = (l_bar - 50.0) ** 2
    s_l = 1.0 + (0.015 * l_bar_minus_50_sq) / torch.sqrt(20.0 + l_bar_minus_50_sq)
    s_c = 1.0 + 0.045 * c_bar_prime
    s_h = 1.0 + 0.015 * c_bar_prime * t_val

    delta_theta_deg = 30.0 * torch.exp(-((h_bar_prime * 180.0 / math.pi - 275.0) / 25.0) ** 2)
    r_c = 2.0 * torch.sqrt(c_bar_prime_7 / (c_bar_prime_7 + pow25_7))
    r_t = -torch.sin(2.0 * delta_theta_deg * math.pi / 180.0) * r_c

    term1 = delta_l_prime / (k_l * s_l)
    term2 = delta_c_prime / (k_c * s_c)
    term3 = delta_h_term / (k_h * s_h)

    delta_e = torch.sqrt(term1 ** 2 + term2 ** 2 + term3 ** 2 + r_t * term2 * term3)

    return delta_e


# ==================== Evaluation Metrics / 评估指标 ====================


def compute_psnr(img_gt, img_render, mask):
    """
    Compute PSNR (Peak Signal-to-Noise Ratio) between ground truth and rendered image / 计算真实图像与渲染图像之间的 PSNR（峰值信噪比）.
    
    PSNR = 20 * log10(1.0 / sqrt(MSE))
    
    Args / 参数:
        img_gt: Ground truth image tensor (H, W, 3) / 真实图像张量 (H, W, 3)
        img_render: Rendered image tensor (H, W, 3) / 渲染图像张量 (H, W, 3)
        mask: Boolean mask (H, W) indicating valid pixels / 有效像素的布尔掩码 (H, W)
    
    Returns / 返回值:
        PSNR value in dB, or inf if MSE is zero / PSNR 值（dB），若 MSE 为零则返回 inf
    """
    diff = torch.mean((img_render - img_gt) ** 2, dim=-1)
    mse = diff[mask].mean()
    if mse == 0:
        return float('inf')
    return float((20 * torch.log10(1.0 / torch.sqrt(mse))).detach())


def compute_ssim(img_gt, img_render, mask):
    """
    Compute SSIM (Structural Similarity Index) between ground truth and rendered image / 计算真实图像与渲染图像之间的 SSIM（结构相似性指数）.
    
    Args / 参数:
        img_gt: Ground truth image tensor (H, W, 3) / 真实图像张量 (H, W, 3)
        img_render: Rendered image tensor (H, W, 3) / 渲染图像张量 (H, W, 3)
        mask: Boolean mask (H, W) indicating valid pixels / 有效像素的布尔掩码 (H, W)
    
    Returns / 返回值:
        SSIM value (0 to 1) / SSIM 值（0 到 1）
    """
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    mask_f = mask.float().unsqueeze(0).unsqueeze(0)
    gt = img_gt.permute(2, 0, 1).unsqueeze(0) * mask_f
    render = img_render.permute(2, 0, 1).unsqueeze(0) * mask_f
    mu1 = F.avg_pool2d(gt, 11, 1, 5)
    mu2 = F.avg_pool2d(render, 11, 1, 5)
    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2
    sigma1_sq = F.avg_pool2d(gt * gt, 11, 1, 5) - mu1_sq
    sigma2_sq = F.avg_pool2d(render * render, 11, 1, 5) - mu2_sq
    sigma12 = F.avg_pool2d(gt * render, 11, 1, 5) - mu1_mu2
    ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / \
               ((mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2))
    ssim_map = ssim_map.mean(dim=1).squeeze(0)
    if mask.sum() == 0:
        return float('nan')
    return float(ssim_map[mask].mean().detach())


def compute_l1(img_gt, img_render, mask):
    """
    Compute L1 loss (Mean Absolute Error) between ground truth and rendered image / 计算真实图像与渲染图像之间的 L1 损失（平均绝对误差）.
    
    Args / 参数:
        img_gt: Ground truth image tensor / 真实图像张量
        img_render: Rendered image tensor / 渲染图像张量
        mask: Boolean mask indicating valid pixels / 有效像素的布尔掩码
    
    Returns / 返回值:
        L1 value / L1 值
    """
    diff = torch.mean(torch.abs(img_render - img_gt), dim=-1)
    return float(diff[mask].mean().detach())


def compute_lpips(img_gt, img_render, mask, lpips_fn):
    """
    Compute LPIPS (Learned Perceptual Image Patch Similarity) between ground truth and rendered image / 计算真实图像与渲染图像之间的 LPIPS（学习感知图像块相似度）.
    
    Crops to the bounding box of valid mask pixels to handle arbitrary shapes.
    裁剪到有效掩码像素的边界框以处理任意形状。
    
    Args / 参数:
        img_gt: Ground truth image tensor (H, W, 3) / 真实图像张量 (H, W, 3)
        img_render: Rendered image tensor (H, W, 3) / 渲染图像张量 (H, W, 3)
        mask: Boolean mask (H, W) indicating valid pixels / 有效像素的布尔掩码 (H, W)
        lpips_fn: LPIPS function (or None to skip) / LPIPS 函数（或 None 跳过）
    
    Returns / 返回值:
        LPIPS value, or None if lpips_fn is None or mask has too few pixels / LPIPS 值，或 None
    """
    if lpips_fn is None:
        return None
    ys, xs = torch.where(mask)
    if len(ys) < 4:
        return None
    y0, y1 = ys.min().item(), ys.max().item() + 1
    x0, x1 = xs.min().item(), xs.max().item() + 1
    mask_crop = mask[y0:y1, x0:x1]
    gt_crop = img_gt[y0:y1, x0:x1].clone()
    render_crop = img_render[y0:y1, x0:x1].clone()
    gt_crop[~mask_crop] = 0
    render_crop[~mask_crop] = 0
    gt = (gt_crop.permute(2, 0, 1).unsqueeze(0) * 2 - 1).clamp(-1, 1)
    render = (render_crop.permute(2, 0, 1).unsqueeze(0) * 2 - 1).clamp(-1, 1)
    with torch.no_grad():
        return float(lpips_fn(gt, render).item())