"""
Module: train / 训练模块
Description: Training script for PME model. Handles model training, mesh optimization
             (add/remove triangles, reconnect, collapse), visualization, and checkpoint saving.
             PME 模型训练脚本，负责模型训练、网格优化（增删三角形、重连、坍缩）、可视化和检查点保存。
"""
import open3d as o3d
import numpy as np
import json
import torch
import torch.nn.functional as F
from diff_prob_rasterize import cal_tri_loss, triangles_add, triangles_remove
import tqdm
import time
import argparse
import math
import pynvml
import PMEDataset
from torch.utils.data import DataLoader, Subset
try:
    import visdom
except ImportError:
    visdom = None
import os
import kornia

from utils.loss_utils import delta_e_ciede2000

from utils.voxel_utils import voxel_downsample
from utils.mesh_utils import collapse_triangles, mesh_smooth, filter_nan_vertices, fill_mesh_holes, find_slender_triangles, remove_non_manifold_faces, split_non_manifold_vertices, unify_winding_order
from color_modes import get_optimizer_params, post_epoch_adjust
from renderers import create_renderer


class _SafeVisdom:
    """visdom 客户端的安全包装：未安装或服务未启动时静默降级，不影响训练。"""
    def __init__(self, client):
        self._client = client

    def _call(self, name, *args, **kwargs):
        if self._client is None:
            return None
        try:
            return getattr(self._client, name)(*args, **kwargs)
        except Exception:
            # visdom 仅用于可视化，服务不可用时不应中断训练
            return None

    def text(self, *args, **kwargs):
        return self._call("text", *args, **kwargs)

    def image(self, *args, **kwargs):
        return self._call("image", *args, **kwargs)

    def line(self, *args, **kwargs):
        return self._call("line", *args, **kwargs)


def _create_visdom_client():
    """构造 visdom 客户端：raise_exceptions=True 让连接失败抛出异常，
    从而被 _SafeVisdom 静默捕获，避免 visdom 内部主动打印 traceback。"""
    if visdom is None:
        return None
    try:
        return visdom.Visdom(raise_exceptions=True)
    except Exception:
        return None


# ==================== Training Function / 训练函数 ====================


def train(dataset, model, train_indices=None, num_test=0):
    torch.cuda.set_device(dataset.device)

    pynvml.nvmlInit()
    device_idx = torch.cuda.current_device()
    gpu_handle = pynvml.nvmlDeviceGetHandleByIndex(device_idx)

    use_background = dataset.use_background
    bg_target_size = dataset.bg_target_size

    # ---- Initial Checkpoint / 初始检查点 ----
    # 仅从零训练时保存；续训时不覆盖已有的 checkpoint_init.pth（避免抹掉真正的初始状态）
    if model.checkpoint_path == "":
        model.save_checkpoint(0, use_background, filename='checkpoint_init.pth')
        print(f"[train] saved init checkpoint to {model.output_path}/checkpoint_init.pth / 初始检查点已保存至 {model.output_path}/checkpoint_init.pth")
    else:
        print(f"[train] resumed from {model.checkpoint_path}, "
              f"keeping existing checkpoint_init.pth / 从 {model.checkpoint_path} 续训，保留现有 checkpoint_init.pth")

    # ---- Target Epoch Check / 目标 epoch 检查 ----
    # 已达到目标 epoch 时无需训练，直接返回
    if model.start_epoch >= dataset.train_params["epoch"]:
        print(f"[train] start_epoch={model.start_epoch} >= target={dataset.train_params['epoch']}, "
              f"nothing to train, skipping. / 起始 epoch={model.start_epoch} >= 目标 {dataset.train_params['epoch']}，无需训练，跳过。")
        return

    # ---- Visdom Initialization / Visdom 初始化 ----
    viz = _SafeVisdom(_create_visdom_client())

    # ---- Training Parameters / 训练参数 ----
    train_params = dataset.train_params

    # ---- Renderer Creation / 渲染器创建 ----
    renderer_type = model.renderer_type
    renderer = create_renderer(model.renderer_config, model)
    print(f"[train] using renderer: {renderer_type} / 使用渲染器：{renderer_type}")

    # ---- Data Loader Creation / 数据加载器创建 ----
    if train_indices is not None:
        train_subset = Subset(dataset, train_indices)
        data_loader = DataLoader(train_subset, batch_size=train_params["batch_size"], shuffle=True)
        total_dataset_len = len(train_subset)
    else:
        data_loader = DataLoader(dataset, batch_size=train_params["batch_size"], shuffle=True)
        total_dataset_len = len(dataset)

    # ---- Optimizer Setup / 优化器设置 ----
    optimizer_params = get_optimizer_params(model, include_sigma=(renderer_type == "PMR"))
    optimizer = torch.optim.Adam(optimizer_params)

    train_start_time = time.time()
    topology_time_total = 0.0
    first_epoch_render_times = []

    gpu_mem_per_epoch = []

    # 用于记录迭代次数 / Iteration counter
    iteration = 0
    # 计算总步数（从 start_epoch 训练到 epoch）/ Calculate total steps
    total_steps = max(0, train_params["epoch"] - model.start_epoch) * len(data_loader)
    # 创建一个 tqdm 进度条 / Create tqdm progress bar
    pbar = tqdm.tqdm(total=total_steps, desc="Overall Progress")

    gpu_total_mem = torch.cuda.get_device_properties(dataset.device).total_memory / 1024**2

    # ---- Visdom Progress Panel Initialization / Visdom 进度面板初始化 ----
    train_test_info = f"Train Images: {total_dataset_len}<br>"
    if num_test > 0:
        train_test_info += f"Test Images: {num_test}<br>"
    viz.text(
        f"<div style='font-family:monospace;font-size:14px;line-height:1.8;'>"
        f"Speed: -- it/s<br>"
        f"ETA: --<br>"
        f"Progress: 0.0% (0/{total_steps})<br>"
        f"{train_test_info}"
        f"Points: {model.mu0.shape[0]}<br>"
        f"Triangles: {model.triangles.shape[0]}<br>"
        f"GPU Mem: -- / {gpu_total_mem:.0f} MB<br>"
        f"<div style='background:#333;border-radius:4px;width:100%;height:20px;margin-top:6px;'>"
        f"<div style='background:#4CAF50;border-radius:4px;width:0%;height:100%;'></div></div>"
        f"</div>",
        win='progress',
        opts=dict(title='Training Progress')
    )

    # ---- Mesh Optimization Parameters / 网格优化参数 ----
    reconnect_smooth_iterations = train_params.get("reconnect_smooth_iterations", 2)
    reconnect_smooth_lambda = train_params.get("reconnect_smooth_lambda", 0.1)
    reconnect_slender_angle_threshold = train_params.get("reconnect_slender_angle_threshold", 10)
    add_min_edge_rate = train_params.get("add_min_edge_rate", 2)
    reconnect_max_hole_edges = train_params.get("reconnect_max_hole_edges", 10)

    if model.color_type == "direction":
        color_points_num = model.color_coeffs_config.get("color_points_num", "all")
        print(f"color_points_num (anchors per vertex): {color_points_num} / 每个顶点的锚点颜色数：{color_points_num}")

    # ==================== Training Loop / 训练循环 ====================
    # 从 start_epoch 训练到 JSON 设置的总 epoch（不含）/ Train from start_epoch up to target epoch
    for epoch in range(model.start_epoch, train_params["epoch"]):
        # 在 remove 生效的 epoch 内，用硬边渲染 mu0 输出，保证删除打分语义自洽。
        # Render mu0 with hard edges in the epoch where removal takes effect.
        hard_mu0 = False if train_params["removal_period"] == 0 else (epoch + 1) % train_params["removal_period"] == 0
        epoch_start_mem = pynvml.nvmlDeviceGetMemoryInfo(gpu_handle).used / 1024**2
        top_k = 1 if train_params["top_rate"] == "max" else max(1, int(math.ceil(train_params["top_rate"] * total_dataset_len)))
        loss_tri_top_k = torch.full((top_k, model.triangles.shape[0]), -1.0, dtype=torch.float32, device=dataset.device)
        loss_tri_cam_min = torch.ones((model.triangles.shape[0]),dtype=torch.float32,device=dataset.device) * 100

        image_id_dataset = torch.zeros((total_dataset_len,),dtype=torch.int32,device=dataset.device)
        idx_cam = 0
        loss_max = 0
        loss_min = 1
        for data_batch in data_loader:
            # ---- Forward Pass / 前向传播 ----
            optimizer.zero_grad()
        
            images = data_batch[0]
            poses = data_batch[1]
            intrinsics = data_batch[2]
            image_alphas = data_batch[3]

            image_id_in_dataset = data_batch[4]
            idx_in_dataset = data_batch[5]
            image_name_in_dataset = data_batch[6]
            
            w = int(intrinsics[0][0].item())
            h = int(intrinsics[0][1].item())
            fx = float(intrinsics[0][2].item())
            fy = float(intrinsics[0][3].item())
            cx = float(intrinsics[0][4].item())
            cy = float(intrinsics[0][5].item())

            # ---- Background Preparation / 背景准备 ----
            bg_color = None
            if use_background:
                max_dim = max(h, w)
                scale = bg_target_size / max_dim
                new_h, new_w = int(round(h * scale)), int(round(w * scale))
                bg = F.interpolate(images.permute(0, 3, 1, 2),
                                   size=(new_h, new_w), mode='bilinear', align_corners=False)
                bg_color = F.interpolate(bg, size=(h, w), mode='bilinear', align_corners=False)
                bg_color = bg_color.permute(0, 2, 3, 1)

            if epoch == model.start_epoch:
                t_render_start = time.time()
            img_render, depth_render, tri_pixel_sample, depth_mu0, img_mu0, tri_pixel_mu0, bias_reg_loss = renderer.render(
                mu0=model.mu0,
                sigma=model.sigma,
                color_coeffs_points=model.color_coeffs_points,
                triangles=model.triangles,
                poses=poses,
                fx=fx,
                fy=fy,
                cx=cx,
                cy=cy,
                w=w,
                h=h,
                bg_color=bg_color,
                training=True,
                hard_mu0=hard_mu0,
            )
            if epoch == model.start_epoch:
                first_epoch_render_times.append(time.time() - t_render_start)

            idx_cam += poses.shape[0]

            # ---- Loss Computation / 损失计算 ----
            diff2 = torch.mean((img_render - images)**2,dim = -1)
            diff1 = torch.mean(torch.abs(img_render - images),dim = -1)

            image_length = img_render.shape[1] * img_render.shape[2]

            mask = (torch.sum(tri_pixel_sample >= 0, dim=-1) > 0).detach()
            mask_sum = torch.sum(mask.reshape(poses.shape[0], image_length), dim=-1)

            loss_image =  torch.mean(diff2)

            loss1_batch_render = torch.sum((diff1 * mask).reshape(poses.shape[0], image_length), dim=-1) / mask_sum.clamp(min=1)

            assert(loss1_batch_render.shape == (poses.shape[0],))

            loss1 = torch.mean(loss1_batch_render)

            loss = loss_image

            # ---- Direction Smooth Loss / 方向平滑损失 ----
            if model.color_type == "direction" and model.color_coeffs_config.get("direction_smooth_loss_weight", 0.0) > 0 and bias_reg_loss is not None:
                loss = loss + model.color_coeffs_config["direction_smooth_loss_weight"] * bias_reg_loss

            # ---- Triangle Loss Tracking / 三角形损失追踪 ----
            with torch.no_grad():
                images_lab = kornia.color.rgb_to_lab(images.permute(0,3,1,2)).permute(0,2,3,1)
                img_mu0_lab = kornia.color.rgb_to_lab(img_mu0.permute(0,3,1,2)).permute(0,2,3,1)
                loss_img = delta_e_ciede2000(images_lab, img_mu0_lab) / 100
                loss_tri, loss_tri_max, loss_tri_min = cal_tri_loss(loss_img,tri_pixel_mu0,model.triangles.shape[0])

                combined = torch.cat([loss_tri_top_k, loss_tri], dim=0)
                loss_tri_top_k, _ = torch.topk(combined, k=top_k, dim=0, largest=True)
                loss_tri_cam_min = torch.min(loss_tri_cam_min,torch.min(torch.abs(loss_tri),dim=0)[0])

            image_id_dataset[(idx_cam-poses.shape[0]) : idx_cam] = image_id_in_dataset

            # ---- Max/Min Loss Tracking / 最大/最小损失追踪 ----
            valid_max_mask = mask_sum / image_length >= 0.1
            if valid_max_mask.any():
                valid_max_losses = loss1_batch_render[valid_max_mask]
                valid_max = torch.max(valid_max_losses)
                if valid_max.item() >= loss_max:
                    idx_max_in_batch = torch.where(valid_max_mask)[0][torch.argmax(valid_max_losses)]
                    loss_max = valid_max.item()
                    mask_coverage_max = (mask_sum[idx_max_in_batch] / image_length).item()
                    img_render_via_max = img_render[idx_max_in_batch,:,:,:].detach().cpu().numpy()
                    img_render_via_mu0_max = img_mu0[idx_max_in_batch,:,:,:].detach().cpu().numpy()
                    loss_img_max = loss_img[idx_max_in_batch,:,:].detach().cpu().numpy()
                    img_via_max = images[idx_max_in_batch,:,:,:].detach().cpu().numpy()
                    mask_via_max = mask[idx_max_in_batch,:,:].detach().cpu().numpy()
                    image_id_max = image_id_in_dataset[idx_max_in_batch].item()
                    image_name_max = image_name_in_dataset[int(idx_max_in_batch)]

            valid_min_mask = mask_sum / image_length >= 0.1
            if valid_min_mask.any():
                valid_min_losses = loss1_batch_render[valid_min_mask]
                valid_min = torch.min(valid_min_losses)
                if valid_min.item() <= loss_min:
                    idx_min_in_batch = torch.where(valid_min_mask)[0][torch.argmin(valid_min_losses)]
                    loss_min = valid_min.item()
                    mask_coverage_min = (mask_sum[idx_min_in_batch] / image_length).item()
                    img_render_via_min = img_render[idx_min_in_batch,:,:,:].detach().cpu().numpy()
                    img_render_via_mu0_min = img_mu0[idx_min_in_batch,:,:,:].detach().cpu().numpy()
                    loss_img_min = loss_img[idx_min_in_batch,:,:].detach().cpu().numpy()
                    img_via_min = images[idx_min_in_batch,:,:,:].detach().cpu().numpy()
                    mask_via_min = mask[idx_min_in_batch,:,:].detach().cpu().numpy()
                    image_id_min = image_id_in_dataset[idx_min_in_batch].item()
                    image_name_min = image_name_in_dataset[int(idx_min_in_batch)]

            # ---- Visualization (End of Epoch) / 可视化（Epoch 结束） ----
            if  (idx_cam == total_dataset_len):
                img_render_via_max = img_render_via_max[::3,::3,:]
                img_render_via_max[img_render_via_max>1] = 1
                img_render_via_max[img_render_via_max<0] = 0
                img_render_via_mu0_max = img_render_via_mu0_max[::3,::3,:]
                img_render_via_mu0_max[img_render_via_mu0_max>1] = 1
                img_render_via_mu0_max[img_render_via_mu0_max<0] = 0
                img_via_max = img_via_max[::3,::3,:]
                loss_img_max = loss_img_max[::3,::3]
                mask_via_max = mask_via_max[::3,::3]
                img1_max = (img_render_via_max*255).astype(np.uint8).transpose(2,0,1)
                img1_5_max = (img_render_via_mu0_max*255).astype(np.uint8).transpose(2,0,1)
                img2_max = (img_via_max*255).astype(np.uint8).transpose(2,0,1)
                loss_img_max = loss_img_max * mask_via_max
                loss_img_max[loss_img_max > train_params["mask_remove_threshold"]] = train_params["mask_remove_threshold"]
                loss_img_max = (loss_img_max[None,:,:].repeat(3,axis=0) / train_params["mask_remove_threshold"] * 255).astype(np.uint8)
                combined_image_max = np.concatenate((img1_max, loss_img_max, img1_5_max, img2_max),axis=2)
                width_viz = 2200
                height_viz = int(np.round(width_viz*combined_image_max.shape[1]/combined_image_max.shape[2]))
                viz.image(combined_image_max, win='combinedMax', opts=dict(title=f'Combined ImageMax: {image_name_max} loss={loss_max:.6f} mask={mask_coverage_max:.5%}', width=width_viz, height=height_viz))
                
                img_render_via_min = img_render_via_min[::3,::3,:]
                img_render_via_min[img_render_via_min>1] = 1
                img_render_via_min[img_render_via_min<0] = 0
                img_render_via_mu0_min = img_render_via_mu0_min[::3,::3,:]
                img_render_via_mu0_min[img_render_via_mu0_min>1] = 1
                img_render_via_mu0_min[img_render_via_mu0_min<0] = 0
                img_via_min = img_via_min[::3,::3,:]
                loss_img_min = loss_img_min[::3,::3]
                mask_via_min = mask_via_min[::3,::3]
                img1_min = (img_render_via_min*255).astype(np.uint8).transpose(2,0,1)
                img1_5_min = (img_render_via_mu0_min*255).astype(np.uint8).transpose(2,0,1)
                img2_min = (img_via_min*255).astype(np.uint8).transpose(2,0,1)
                loss_img_min = loss_img_min * mask_via_min
                loss_img_min[loss_img_min > train_params["mask_remove_threshold"]] = train_params["mask_remove_threshold"]
                loss_img_min = (loss_img_min[None,:,:].repeat(3,axis=0) / train_params["mask_remove_threshold"] * 255).astype(np.uint8)
                combined_image_min = np.concatenate((img1_min, loss_img_min, img1_5_min, img2_min),axis=2)
                width_viz = 2200
                height_viz = int(np.round(width_viz*combined_image_min.shape[1]/combined_image_min.shape[2]))
                viz.image(combined_image_min, win='combinedMin', opts=dict(title=f'Combined ImageMin: {image_name_min} loss={loss_min:.6f} mask={mask_coverage_min:.5%}', width=width_viz, height=height_viz))

            # ---- Backward Pass / 反向传播 ----
            loss.backward()
            optimizer.step()

            # ---- NaN Check / NaN 检查 ----
            if torch.isnan(model.mu0).any():
                n_nan = torch.isnan(model.mu0).sum().item()
                print(f"\n[WARNING] mu0 contains {n_nan} NaN values, replacing with zeros / [警告] mu0 含 {n_nan} 个 NaN，已替换为 0")
                model.mu0.data = torch.where(torch.isnan(model.mu0.data), torch.zeros_like(model.mu0.data), model.mu0.data)

            # ---- Progress Update / 进度更新 ----
            pbar.set_postfix({"Loss": loss.item()})
            pbar.update(1)

            # 更新 visdom 进度面板（与 tqdm 同步）/ Update visdom progress panel
            tqdm_info = pbar.format_dict
            speed = tqdm_info['rate'] if tqdm_info['rate'] is not None else 0
            remaining = (total_steps - pbar.n) / speed if speed > 0 else 0
            progress_pct = (pbar.n / total_steps * 100) if total_steps > 0 else 0

            elapsed = tqdm_info['elapsed']
            eh, er = divmod(elapsed, 3600)
            em, es = divmod(er, 60)
            elapsed_str = f"{int(eh)}:{int(em):02d}:{int(es):02d}" if eh >= 1 else f"{int(em):02d}:{int(es):02d}"

            if remaining > 0:
                rh, rr = divmod(remaining, 3600)
                rm, rs = divmod(rr, 60)
                eta_str = f"{int(rh)}:{int(rm):02d}:{int(rs):02d}" if rh >= 1 else f"{int(rm):02d}:{int(rs):02d}"
            else:
                eta_str = "--:--"

            free_bytes, total_bytes = torch.cuda.mem_get_info(dataset.device)
            gpu_mem = (total_bytes - free_bytes) / 1024**2

            viz.text(
                f"<div style='font-family:monospace;font-size:14px;line-height:1.8;'>"
                f"{elapsed_str}<{eta_str}, {speed:.2f} it/s<br>"
                f"Progress: {progress_pct:.1f}% ({pbar.n}/{total_steps})<br>"
                f"{train_test_info}"
                f"Points: {model.mu0.shape[0]}<br>"
                f"Triangles: {model.triangles.shape[0]}<br>"
                f"GPU Mem: {gpu_mem:.0f} / {gpu_total_mem:.0f} MB<br>"
                f"<div style='background:#333;border-radius:4px;width:100%;height:20px;margin-top:6px;'>"
                f"<div style='background:#4CAF50;border-radius:4px;width:{progress_pct:.1f}%;height:100%;'></div></div>"
                f"</div>",
                win='progress',
                opts=dict(title='Training Progress')
            )

            # ---- Loss Logging / 损失记录 ----
            # 横轴为全局 epoch 位置（续训时从 start_epoch 开始）
            epoch_pos = model.start_epoch + iteration / total_dataset_len
            if iteration == 0:
                viz.line([loss1.item()], [epoch_pos], win='loss1', opts=dict(title='Training Loss1', xlabel='Epoch', ylabel='Loss'))
            else:
                viz.line([loss1.item()], [epoch_pos], win='loss1', update='append')
            iteration += poses.shape[0]

        # ---- End of Epoch / Epoch 结束 ----
        epoch_end_mem = pynvml.nvmlDeviceGetMemoryInfo(gpu_handle).used / 1024**2
        gpu_mem_per_epoch.append(max(epoch_start_mem, epoch_end_mem))

        # 每个epoch后进行色彩向量调整 / Adjust color vectors after each epoch
        post_epoch_adjust(model)

        # ---- Final Checkpoint & Efficiency Report / 最终检查点和效率报告 ----
        # 训练到目标 epoch 的最后一轮 / Reached the last epoch
        if epoch + 1 == train_params["epoch"]:

            model.save_checkpoint(epoch + 1, use_background)
            print("final:", epoch + 1)

            train_end_time = time.time()

            gpu_mem_arr = np.array(gpu_mem_per_epoch)
            max_idx = int(np.argmax(gpu_mem_arr))
            min_idx = int(np.argmin(gpu_mem_arr))
            max_epoch = model.start_epoch + max_idx + 1
            min_epoch = model.start_epoch + min_idx + 1

            render_time_per_item_s = np.mean(first_epoch_render_times) if first_epoch_render_times else 0.0

            efficiency = {
                "train_time_s": round(train_end_time - train_start_time, 2),
                "peak_mem_mb": round(float(gpu_mem_arr[max_idx]), 2),
                "gpu_memory_max_epoch": max_epoch,
                "gpu_memory_min_mb": round(float(gpu_mem_arr[min_idx]), 2),
                "gpu_memory_min_epoch": min_epoch,
                "gpu_memory_last_mb": round(float(gpu_mem_arr[-1]), 2),
                "gpu_memory_last_epoch": model.start_epoch + len(gpu_mem_arr),
                "gpu_name": torch.cuda.get_device_name(dataset.device),
                "batch_size": train_params["batch_size"],
                "epochs": train_params["epoch"],
                "mc_samples_per_pixel_S": model.renderer_config.get("n_sample"),
                "topology_time_s": round(topology_time_total, 2),
                "render_time_per_item_ms": round(render_time_per_item_s * 1000, 2),
            }
            efficiency_path = os.path.join(model.output_path, "training_efficiency.json")
            with open(efficiency_path, "w") as f:
                json.dump(efficiency, f, indent=4)
            print(f"[train] efficiency saved to {efficiency_path} / 效率统计已保存至 {efficiency_path}")
            print(f"[train] train_time={efficiency['train_time_s']:.1f}s, "
                  f"peak_mem={efficiency['peak_mem_mb']:.0f}MB (epoch {max_epoch}), "
                  f"gpu={efficiency['gpu_name']}, batch_size={efficiency['batch_size']}, "
                  f"epochs={efficiency['epochs']}, S={efficiency['mc_samples_per_pixel_S']}, "
                  f"topology_time={efficiency['topology_time_s']:.1f}s, "
                  f"render/item={efficiency['render_time_per_item_ms']:.1f}ms")

            return

        # ==================== Mesh Optimization / 网格优化 ====================
        # ---- Determine Operations / 确定操作 ----
        # 以全局 epoch 轴为基准 / Scheduled on the global epoch axis
        do_remove = False if train_params["removal_period"] == 0 else (epoch + 1) % train_params["removal_period"] == 0
        do_add = False if train_params["subdivision_period"] == 0 else (epoch + 1) % train_params["subdivision_period"] == 0
        do_reconnect = False if train_params["reconnection_period"] == 0 else (epoch + 1) % train_params["reconnection_period"] == 0

        # ---- Triangle Removal / 三角形移除 ----
        if do_remove:

            valid_mask = loss_tri_top_k >= 0
            loss_tri_score = torch.sum(loss_tri_top_k * valid_mask.float(), dim=0) / (torch.sum(valid_mask, dim=0) + 1e-6)

            mask_stay = loss_tri_score < train_params["mask_remove_threshold"]

            t_remove = time.time()
            model.mu0, model.sigma, model.color_coeffs_points, model.triangles = triangles_remove(
                model.mu0,
                model.sigma,
                model.color_coeffs_points,
                model.triangles,
                mask_stay,
                model.init_sigma
                )

            torch.cuda.empty_cache()

            loss_tri_cam_min = loss_tri_cam_min[mask_stay]
            loss_tri_top_k = loss_tri_top_k[:, mask_stay]

            model.mu0 = model.mu0.detach().requires_grad_(True)
            if model.sigma is not None:
                model.sigma = model.sigma.detach().requires_grad_(True)
            model.color_coeffs_points = model.color_coeffs_points.detach().requires_grad_(True)

            print(f"[remove] triangles: {model.triangles.shape[0]}, F/V={model.triangles.shape[0] / model.mu0.shape[0]:.2f}, "
                  f"{time.time() - t_remove:.2f}s")
            topology_time_total += time.time() - t_remove

        # ---- Triangle Addition / 三角形添加 ----
        if do_add:

            ab = model.mu0[model.triangles[:, 0], :] - model.mu0[model.triangles[:, 1], :]
            bc = model.mu0[model.triangles[:, 1], :] - model.mu0[model.triangles[:, 2], :]
            ab_len = torch.norm(ab, dim=1)
            bc_len = torch.norm(bc, dim=1)
            ca_len = torch.norm(ab + bc, dim=1)
            min_edge = torch.min(torch.min(ab_len, bc_len), ca_len)
            mask_add = (loss_tri_cam_min > train_params["mask_add_threshold"]) & (min_edge > add_min_edge_rate * model.uni_distance)

            t_add = time.time()
            model.mu0, model.triangles, model.color_coeffs_points, model.sigma = triangles_add(
            model.mu0,
            model.triangles,
            model.sigma,
            model.color_coeffs_points,
            mask_add
            )

            torch.cuda.empty_cache()

            if model.sigma is not None:
                assert(model.sigma.shape == (model.mu0.shape[0],))

            print(f"[add] triangles: {model.triangles.shape[0]}, F/V={model.triangles.shape[0] / model.mu0.shape[0]:.2f}, "
                  f"{time.time() - t_add:.2f}s")
            topology_time_total += time.time() - t_add

        # ---- Triangle Reconnect & Collapse / 三角形重连与坍缩 ----
        if do_remove or do_add or do_reconnect:
            t_start = time.time()
            old_xyz_np = model.mu0.detach().cpu().numpy()
            old_num_points = old_xyz_np.shape[0]
            old_num_triangles = model.triangles.shape[0]

            print(f"\n[Reconnect] Epoch {epoch+1}:")
            print(f"  Before: {old_num_points} points, {old_num_triangles} triangles")

            t0 = time.time()
            color_np = model.color_coeffs_points.detach().cpu().numpy()
            sigma_np = None if model.sigma is None else model.sigma.detach().cpu().numpy()
            uni_distance = model.uni_distance
            new_xyz_np, new_color_np, new_sigma_np, nn_indices_np = voxel_downsample(
                old_xyz_np, color_np, sigma_np, uni_distance)
            print(f"  [1/9] voxel_downsample: {old_xyz_np.shape[0]} -> {new_xyz_np.shape[0]} points, "
                  f"F/V={old_num_triangles / old_num_points:.2f}->{model.triangles.shape[0] / new_xyz_np.shape[0]:.2f}, "
                  f"{time.time() - t0:.2f}s")

            t0 = time.time()
            nn_indices = torch.tensor(nn_indices_np, dtype=torch.int32, device=dataset.device)
            new_triangles = nn_indices[model.triangles.long()]
            valid_mask = ((new_triangles[:, 0] != new_triangles[:, 1]) &
                          (new_triangles[:, 1] != new_triangles[:, 2]) &
                          (new_triangles[:, 0] != new_triangles[:, 2]))
            new_triangles = new_triangles[valid_mask].cpu().numpy().astype(np.int32)
            n_degenerate = model.triangles.shape[0] - new_triangles.shape[0]
            print(f"  [2/9] degenerate removal: {model.triangles.shape[0]} -> {new_triangles.shape[0]} triangles "
                  f"({n_degenerate} removed), F/V={new_triangles.shape[0] / new_xyz_np.shape[0]:.2f}, "
                  f"{time.time() - t0:.2f}s")

            t0 = time.time()
            mask_slender = find_slender_triangles(new_xyz_np, new_triangles, angle_threshold_deg=reconnect_slender_angle_threshold)
            n_slender = mask_slender.sum()
            print(f"  [3/9] slender collapse: {n_slender}/{len(mask_slender)} triangles marked, "
                  f"F/V={new_triangles.shape[0] / new_xyz_np.shape[0]:.2f}, "
                  f"{time.time() - t0:.2f}s")

            t0 = time.time()
            n_verts_before = new_xyz_np.shape[0]
            n_tris_before = new_triangles.shape[0]
            new_xyz_np, new_triangles, new_color_np, new_sigma_np = collapse_triangles(
                new_xyz_np, new_triangles, mask_slender,
                features=new_color_np, sigma=new_sigma_np)
            print(f"  [4/9] collapse_triangles: {n_slender} collapsed, "
                  f"vertices {n_verts_before}->{new_xyz_np.shape[0]}, "
                  f"triangles {n_tris_before}->{new_triangles.shape[0]}, "
                  f"F/V={n_tris_before / n_verts_before:.2f}->{new_triangles.shape[0] / new_xyz_np.shape[0]:.2f}, "
                  f"{time.time() - t0:.2f}s")

            t0 = time.time()
            n_tris_before2 = new_triangles.shape[0]
            n_verts_before2 = new_xyz_np.shape[0]
            new_triangles = remove_non_manifold_faces(new_xyz_np, new_triangles)
            n_removed_faces = n_tris_before2 - new_triangles.shape[0]
            new_xyz_np, new_triangles, new_color_np, new_sigma_np = split_non_manifold_vertices(
                new_xyz_np, new_triangles, features=new_color_np, sigma=new_sigma_np)
            n_split_verts = new_xyz_np.shape[0] - n_verts_before2
            print(f"  [5/9] non-manifold repair: {n_removed_faces} faces removed, "
                  f"{n_split_verts} vertices split, "
                  f"F/V={new_triangles.shape[0] / new_xyz_np.shape[0]:.2f}, "
                  f"{time.time() - t0:.2f}s")

            t0 = time.time()
            n_tris_before3 = new_triangles.shape[0]
            hole_mesh = o3d.geometry.TriangleMesh()
            hole_mesh.vertices = o3d.utility.Vector3dVector(new_xyz_np.astype(np.float64))
            hole_mesh.triangles = o3d.utility.Vector3iVector(new_triangles)
            new_triangles = fill_mesh_holes(hole_mesh, max_hole_edges=reconnect_max_hole_edges)
            n_tris_after_fill = new_triangles.shape[0]
            sorted_tris = np.sort(new_triangles, axis=1)
            _, unique_idx = np.unique(sorted_tris, axis=0, return_index=True)
            new_triangles = new_triangles[unique_idx]
            print(f"  [6/9] fill_mesh_holes: {n_tris_before3} -> {n_tris_after_fill} triangles, "
                  f"dup removed {n_tris_after_fill - new_triangles.shape[0]}, "
                  f"F/V={new_triangles.shape[0] / new_xyz_np.shape[0]:.2f}, "
                  f"{time.time() - t0:.2f}s")

            t0 = time.time()
            mesh = o3d.geometry.TriangleMesh()
            mesh.vertices = o3d.utility.Vector3dVector(new_xyz_np.astype(np.float64))
            mesh.triangles = o3d.utility.Vector3iVector(new_triangles)
            mesh = mesh_smooth(mesh, iterations=reconnect_smooth_iterations, lambda_filter=reconnect_smooth_lambda)
            new_xyz_np = np.asarray(mesh.vertices, dtype=np.float32)
            new_triangles = np.asarray(mesh.triangles, dtype=np.int32)
            print(f"  [7/9] Taubin smooth: F/V={new_triangles.shape[0] / new_xyz_np.shape[0]:.2f}, "
                  f"{time.time() - t0:.2f}s")

            t0 = time.time()
            new_xyz_np, new_triangles, new_color_np, new_sigma_np = filter_nan_vertices(
                new_xyz_np, new_triangles, new_color_np, new_sigma_np)
            print(f"  [8/9] filter_nan: F/V={new_triangles.shape[0] / new_xyz_np.shape[0]:.2f}, "
                  f"{time.time() - t0:.2f}s")

            t0 = time.time()
            cam_centers = dataset._extract_camera_centers()
            new_triangles = unify_winding_order(new_xyz_np, new_triangles, cam_centers)
            print(f"  [9/9] unify_winding_order: F/V={new_triangles.shape[0] / new_xyz_np.shape[0]:.2f}, "
                  f"{time.time() - t0:.2f}s")

            new_num_points = new_xyz_np.shape[0]
            new_num_triangles = new_triangles.shape[0]

            print(f"  After: {new_num_points} points (-{old_num_points - new_num_points}), "
                  f"{new_num_triangles} triangles (-{old_num_triangles - new_num_triangles}), "
                  f"F/V={old_num_triangles / old_num_points:.2f}->{new_num_triangles / new_num_points:.2f}, "
                  f"total {time.time() - t_start:.2f}s")

            model.mu0 = torch.from_numpy(new_xyz_np).to(dataset.device, dtype=torch.float32).requires_grad_(True)
            model.color_coeffs_points = torch.from_numpy(new_color_np).to(dataset.device, dtype=torch.float32).requires_grad_(True)
            if new_sigma_np is not None:
                model.sigma = torch.from_numpy(new_sigma_np).to(dataset.device, dtype=torch.float32).requires_grad_(True)
            else:
                model.sigma = None
            model.triangles = torch.from_numpy(new_triangles).to(dataset.device)

            torch.cuda.empty_cache()
            o3d.core.cuda.release_cache()

            print("reconnect result triangles:",model.triangles.shape[0], f"F/V={model.triangles.shape[0] / model.mu0.shape[0]:.2f}")
            topology_time_total += time.time() - t_start


        # ---- Periodic Checkpoint Save / 定期检查点保存 ----
        if (epoch + 1) % 5 == 0:
            model.save_checkpoint(epoch + 1, use_background)

        # ---- Optimizer Re-initialization / 优化器重新初始化 ----
        # 网格结构改变后需要重建优化器 / Rebuild optimizer after mesh topology changes
        if do_remove or do_add or do_reconnect:
            optimizer_params = get_optimizer_params(model, include_sigma=(renderer_type == "PMR"))
            optimizer = torch.optim.Adam(optimizer_params)



# ==================== Model Creation Helper / 模型创建辅助函数 ====================


def create_model_from_dataset(dataset, json_data):
    from model import PMEModel

    color_coeffs_config = json_data["color_coeffs"]

    aabb = dataset.aabb

    aabb_min = np.array(aabb["min"])
    aabb_max = np.array(aabb["max"])
    longest_edge = np.max(aabb_max - aabb_min)

    train_params = dataset.train_params
    uni_distance_begin_rate = train_params["uni_distance_begin_rate"]
    uni_distance_begin = uni_distance_begin_rate * longest_edge
    uni_distance_rate = train_params["uni_distance_rate"]
    uni_distance = uni_distance_rate * longest_edge

    renderer_config = json_data["renderer"]
    renderer_type = renderer_config["type"]

    if renderer_type == "PMR":
        num_sigma = renderer_config["num_sigma"]
        truncation_range_ratio = renderer_config["truncation_range_ratio"]
        truncation_range = truncation_range_ratio * uni_distance
        init_sigma = truncation_range / num_sigma
        n_sample = renderer_config["n_sample"]
    else:
        num_sigma = None
        truncation_range_ratio = None
        truncation_range = None
        init_sigma = None
        n_sample = None

    model = PMEModel(
        device=dataset.device,
        train_params=train_params,
        color_coeffs_config=color_coeffs_config,
        output_path=dataset.output_path,
        uni_distance_begin=uni_distance_begin,
        uni_distance=uni_distance,
        truncation_range_ratio=truncation_range_ratio,
        num_sigma=num_sigma,
        init_sigma=init_sigma,
        truncation_range=truncation_range,
        triangulation_type=dataset.triangulation_type,
        renderer_config=renderer_config,
        n_sample=n_sample,
    )

    checkpoint_path = json_data["checkpoint"]
    if checkpoint_path != "":
        full_checkpoint_path = os.path.join(dataset.output_path, checkpoint_path)
        ckpt_use_background = model.load_checkpoint(full_checkpoint_path)
        if ckpt_use_background is not None:
            assert ckpt_use_background == dataset.use_background, \
                f"checkpoint use_background={ckpt_use_background} != config use_background={dataset.use_background}"
        model.output_path = os.path.join(dataset.output_path, checkpoint_path.split("/")[0])
    else:
        ply_path = dataset._get_ply_path(json_data)
        model.init_from_scratch(
            json_data, ply_path, aabb,
            dataset.camera_records, dataset.train_indices)

    return model


# ==================== Main Entry Point / 主入口 ====================
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('json_file_path', type=str, help="JSON config file path / JSON 配置文件路径")
    args = parser.parse_args()

    try:
        with open(args.json_file_path, 'r', encoding='utf-8') as file:
            json_data = json.load(file)
    except FileNotFoundError:
        print(f"Error: file {args.json_file_path} not found. / 错误：文件 {args.json_file_path} 未找到。")
        exit(1)
    except json.JSONDecodeError:
        print(f"Error: file {args.json_file_path} is not valid JSON. / 错误：文件 {args.json_file_path} 不是有效的 JSON。")
        exit(1)

    data_type = json_data["data_type"]
    if data_type == "COLMAP":
        dataset = PMEDataset.COLMAP(json_data)
    elif data_type == "MVSFormerPP":
        dataset = PMEDataset.MVSFormerPP(json_data)

    model = create_model_from_dataset(dataset, json_data)

    if model.start_epoch >= dataset.train_params["epoch"]:
        print(f"[Train] checkpoint epoch={model.start_epoch} >= target={dataset.train_params['epoch']}, "
              f"training already complete, skipping. / 检查点 epoch={model.start_epoch} >= 目标={dataset.train_params['epoch']}，训练已完成，跳过。")
        o3d.core.cuda.release_cache()
        exit(0)
    else:
        print(f"[Train] start_epoch={model.start_epoch}, target={dataset.train_params['epoch']}, "
              f"will train {dataset.train_params['epoch'] - model.start_epoch} more epochs / 起始 epoch={model.start_epoch}，目标={dataset.train_params['epoch']}，还需训练 {dataset.train_params['epoch'] - model.start_epoch} 个 epoch")

    train(dataset, model)

    o3d.core.cuda.release_cache()