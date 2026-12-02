"""
Module: eval / 评估模块
Description: Evaluation script for PME model. Handles train/test split, rendering evaluation,
             metric computation (PSNR/SSIM/L1/LPIPS), and result export (mesh/pointcloud/JSON).
             评估脚本，负责训练/测试集划分、渲染评估、指标计算（PSNR/SSIM/L1/LPIPS）和结果导出（网格/点云/JSON）。
"""
import cv2
import open3d as o3d
import numpy as np
import json
import torch
import tqdm
import argparse
import PMEDataset
from torch.utils.data import DataLoader, Subset
import os
from color_modes import load_checkpoint_data
from color_modes.mlp import compute_vertex_normals
from renderers import create_renderer
from utils.loss_utils import compute_psnr, compute_ssim, compute_l1, compute_lpips
from utils.mesh_utils import unify_winding_order
import train


# ==================== Configuration Parsing / 配置解析 ====================


def parse_test_config(json_data):
    test_config = json_data.get("test", None)
    if test_config is None:
        return None, None
    mode = test_config["mode"]
    if mode == "ratio":
        ratio = test_config["ratio"]
        return mode, {"ratio": ratio}
    elif mode == "list":
        indices = test_config["indices"]
        return mode, {"indices": indices}
    else:
        raise ValueError(f"Unknown test mode: {mode} / 未知的测试模式：{mode}")


def split_train_test(total_len, test_mode, test_params):
    all_indices = list(range(total_len))
    if test_mode is None:
        return all_indices, []
    if test_mode == "ratio":
        ratio = test_params["ratio"]
        test_indices = [i for i in range(total_len) if i % ratio == 0]
        train_indices = [i for i in range(total_len) if i % ratio != 0]
    elif test_mode == "list":
        test_indices = test_params["indices"]
        train_indices = [i for i in range(total_len) if i not in test_indices]
    else:
        raise ValueError(f"Unknown test mode: {test_mode} / 未知的测试模式：{test_mode}")
    return train_indices, test_indices


# ==================== PLY Export / PLY 导出 ====================


def save_ply_mesh(mu0, triangles, colors, output_path):
    vertices = mu0.detach().cpu().numpy().astype(np.float64)
    faces = triangles.cpu().numpy().astype(np.int32)
    vertex_colors = colors.detach().cpu().numpy().astype(np.float64)

    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(vertices)
    mesh.triangles = o3d.utility.Vector3iVector(faces)
    mesh.vertex_colors = o3d.utility.Vector3dVector(vertex_colors)

    mesh_path = os.path.join(output_path, "mesh.ply")
    o3d.io.write_triangle_mesh(mesh_path, mesh)
    print(f"[PLY] mesh saved to {mesh_path} / 网格已保存至 {mesh_path}")


def save_ply_pointcloud(mu0, colors, output_path):
    points = mu0.detach().cpu().numpy().astype(np.float64)
    point_colors = colors.detach().cpu().numpy().astype(np.float64)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(point_colors)

    pcd_path = os.path.join(output_path, "point_cloud.ply")
    o3d.io.write_point_cloud(pcd_path, pcd)
    print(f"[PLY] point cloud saved to {pcd_path} / 点云已保存至 {pcd_path}")


# ==================== Evaluation / 评估 ====================


def evaluate(dataset, model, test_indices, mu0, sigma, color_coeffs_points, triangles,
             train_params, output_path, lpips_fn, use_background):
    torch.cuda.set_device(dataset.device)
    device = dataset.device

    test_subset = Subset(dataset, test_indices)
    test_loader = DataLoader(test_subset, batch_size=1, shuffle=False)

    mask_dir = os.path.join(output_path, "test_masks")
    os.makedirs(mask_dir, exist_ok=True)
    viz_dir = os.path.join(output_path, "test_viz")
    os.makedirs(viz_dir, exist_ok=True)

    results = {}
    all_psnr, all_ssim, all_l1, all_lpips = [], [], [], []
    all_recall, all_precision = [], []
    total_fg, total_covered, total_rendered = 0, 0, 0

    renderer_type = model.renderer_type
    renderer = create_renderer(model.renderer_config, model)

    print(f"\n[Eval] evaluating on {len(test_indices)} test images... / 正在评测 {len(test_indices)} 张测试图像...")

    for data_batch in tqdm.tqdm(test_loader, desc="Eval"):
        images = data_batch[0].to(device)
        poses = data_batch[1].to(device)
        intrinsics = data_batch[2]
        image_alphas = data_batch[3].to(device)
        image_name = data_batch[6][0]
        idx_in_dataset = data_batch[5]

        w = int(intrinsics[0][0].item())
        h = int(intrinsics[0][1].item())
        fx = float(intrinsics[0][2].item())
        fy = float(intrinsics[0][3].item())
        cx = float(intrinsics[0][4].item())
        cy = float(intrinsics[0][5].item())

        bg_color_eval = None
        with torch.no_grad():
            img_render, depth_render, tri_pixel_sample, depth_mu0, img_mu0, tri_pixel_mu0, _ = renderer.render(
                mu0=mu0, sigma=sigma, color_coeffs_points=color_coeffs_points,
                triangles=triangles, poses=poses,
                fx=fx, fy=fy, cx=cx, cy=cy, w=w, h=h,
                bg_color=bg_color_eval, debug=False, training=False, hard_mu0=True,
            )

        mesh_mask = (torch.sum(tri_pixel_mu0 >= 0, dim=-1) > 0).detach().squeeze(0)
        alpha_mask = (image_alphas.squeeze(0) > 0.5)

        img_gt = images.squeeze(0)
        img_mu0 = img_mu0.squeeze(0)

        R = mesh_mask
        F = alpha_mask
        intersection_mask = R & F
        num_fg = int(F.sum().item())
        num_R = int(R.sum().item())
        num_covered = int(intersection_mask.sum().item())
        if not use_background:
            assert 0 <= num_covered <= num_fg, \
                f"view {image_name}: num_covered={num_covered} > num_foreground={num_fg}"
        coverage_recall = num_covered / num_fg if num_fg > 0 else 0.0
        coverage_precision = num_covered / num_R if num_R > 0 else 0.0
        if not use_background:
            assert 0.0 <= coverage_recall <= 1.0 + 1e-9, \
                f"view {image_name}: coverage_recall={coverage_recall} out of [0,1]"
            assert 0.0 <= coverage_precision <= 1.0 + 1e-9, \
                f"view {image_name}: coverage_precision={coverage_precision} out of [0,1]"
        all_recall.append(coverage_recall)
        all_precision.append(coverage_precision)
        total_fg += num_fg
        total_covered += num_covered
        total_rendered += num_R

        img_result = {}

        full_mask = torch.ones(h, w, dtype=torch.bool, device=device)
        full_metrics = {
            "PSNR": compute_psnr(img_gt, img_mu0, full_mask),
            "SSIM": compute_ssim(img_gt, img_mu0, full_mask),
            "L1": compute_l1(img_gt, img_mu0, full_mask),
            "LPIPS": compute_lpips(img_gt, img_mu0, full_mask, lpips_fn),
        }
        all_psnr.append(full_metrics["PSNR"])
        all_ssim.append(full_metrics["SSIM"])
        all_l1.append(full_metrics["L1"])
        if full_metrics["LPIPS"] is not None:
            all_lpips.append(full_metrics["LPIPS"])
        img_result["PSNR"] = round(full_metrics["PSNR"], 4)
        img_result["SSIM"] = round(full_metrics["SSIM"], 4)
        img_result["L1"] = round(full_metrics["L1"], 4)
        if full_metrics["LPIPS"] is not None:
            img_result["LPIPS"] = round(full_metrics["LPIPS"], 4)
        img_result["coverage_recall"] = round(coverage_recall, 4)
        img_result["coverage_precision"] = round(coverage_precision, 4)
        img_result["num_foreground_pixels"] = num_fg
        img_result["num_covered_pixels"] = num_covered
        img_result["num_rendered_alpha_pixels"] = num_R

        results[image_name] = img_result

        mask_np = (mesh_mask.cpu().numpy() * 255).astype(np.uint8)
        mask_name = f"{image_name}_mask.png"
        cv2.imwrite(os.path.join(mask_dir, mask_name), mask_np)

        render_viz = (img_render.detach().squeeze(0).cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
        mu0_render_viz = (img_mu0.detach().cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
        render_bgra = np.dstack([
            mu0_render_viz[:, :, 2],
            mu0_render_viz[:, :, 1],
            mu0_render_viz[:, :, 0],
            mask_np,
        ])
        cv2.imwrite(os.path.join(viz_dir, f"{image_name}.png"), render_bgra)

        mu0_viz = (img_mu0.detach().cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
        if use_background:
            mask_f = mesh_mask.float().unsqueeze(-1)
            gt_masked = img_gt * mask_f
            gt_masked_viz = (gt_masked.cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
        else:
            gt_masked_viz = (img_gt.cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
        viz = np.hstack([render_viz, mu0_viz, gt_masked_viz])
        viz = cv2.cvtColor(viz, cv2.COLOR_RGB2BGR)
        cv2.imwrite(os.path.join(viz_dir, f"{image_name}_stacked.png"), viz)

    summary = {
        "PSNR_mean": round(float(np.mean(all_psnr)), 4),
        "SSIM_mean": round(float(np.mean(all_ssim)), 4),
        "L1_mean": round(float(np.mean(all_l1)), 4),
    }
    if all_lpips:
        summary["LPIPS_mean"] = round(float(np.mean(all_lpips)), 4)

    if not use_background:
        agg_recall = total_covered / total_fg if total_fg > 0 else 0.0
        agg_precision = total_covered / total_rendered if total_rendered > 0 else 0.0
        assert 0.0 <= agg_recall <= 1.0 + 1e-9, \
            f"aggregate coverage_recall={agg_recall} out of [0,1]"
        assert 0.0 <= agg_precision <= 1.0 + 1e-9, \
            f"aggregate coverage_precision={agg_precision} out of [0,1]"

        summary["coverage_recall"] = round(float(np.mean(all_recall)), 4)
        summary["coverage_precision"] = round(float(np.mean(all_precision)), 4)
        summary["num_foreground_pixels_total"] = total_fg
        summary["num_covered_pixels_total"] = total_covered
        summary["num_rendered_alpha_pixels_total"] = total_rendered
        summary["num_views"] = len(all_recall)

    if model.color_type == "SH":
        base_colors = (color_coeffs_points[:, :3] / (2.0 * np.sqrt(np.pi))).clamp(0.0, 1.0)
    elif model.color_type == "direction":
        base_colors = color_coeffs_points[:, :3].clamp(0.0, 1.0)
    elif model.color_type == "mlp":
        model.render_net.eval()
        with torch.no_grad():
            cam_centers = dataset._extract_camera_centers()
            canonical_center = torch.from_numpy(cam_centers[0]).float().to(dataset.device)
            view_dir = canonical_center[None, :] - mu0
            view_dir = view_dir / (torch.norm(view_dir, dim=-1, keepdim=True) + 1e-6)
            view_dir = view_dir[None, :, :]
            vertex_normals = compute_vertex_normals(mu0, triangles)
            normal = vertex_normals[None, :, :]
            feature_per_batch = color_coeffs_points[None, :, :].expand(
                view_dir.shape[0], -1, -1).reshape(-1, color_coeffs_points.shape[-1])
            colors = model.render_net(view_dir, normal, feature_per_batch)
            base_colors = colors.squeeze(0).clamp(0.0, 1.0)
    else:
        base_colors = color_coeffs_points[:, :3].clamp(0.0, 1.0)
    # Unify winding order before saving mesh / 保存网格前统一法线方向
    cam_centers = dataset._extract_camera_centers()
    triangles_np = triangles.cpu().numpy().astype(np.int32)
    mu0_np = mu0.detach().cpu().numpy().astype(np.float32)
    triangles_unified = unify_winding_order(mu0_np, triangles_np, cam_centers)
    triangles = torch.from_numpy(triangles_unified).to(dataset.device)

    save_ply_mesh(mu0, triangles, base_colors, output_path)
    save_ply_pointcloud(mu0, base_colors, output_path)

    print(f"\n[Eval] Results: / 评测结果：")
    print(f"  --- full image --- / --- 全图 ---")
    print(f"  PSNR:      {summary['PSNR_mean']}")
    print(f"  SSIM:      {summary['SSIM_mean']}")
    print(f"  L1:        {summary['L1_mean']}")
    if "LPIPS_mean" in summary:
        print(f"  LPIPS:     {summary['LPIPS_mean']}")
    if not use_background:
        print(f"  coverage_recall:    {summary['coverage_recall']}")
        print(f"  coverage_precision: {summary['coverage_precision']}")
        print(f"  fg={total_fg}  covered={total_covered}  rendered={total_rendered}")

    results_path = os.path.join(output_path, "test_results.json")
    with open(results_path, "w") as f:
        json.dump({"summary": summary, "per_image": results}, f, indent=4)
    print(f"[Eval] results saved to {results_path} / 结果已保存至 {results_path}")
    print(f"[Eval] masks saved to {mask_dir} / 掩码已保存至 {mask_dir}")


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
    print(f"[Eval] loading config: {args.json_file_path} / 正在加载配置：{args.json_file_path}")
    print(f"[Eval] data_type: {data_type}, data_path: {json_data['data_path']} / 数据类型：{data_type}，数据路径：{json_data['data_path']}")

    test_mode, test_params = parse_test_config(json_data)

    data_path = json_data["data_path"]
    if data_type == "MVSFormerPP":
        cams_path = os.path.join(data_path, "cams")
        total_len = len([f for f in os.listdir(cams_path) if f.endswith("_cam.txt")])
    elif data_type == "COLMAP":
        extrinsics_path = os.path.join(data_path, "pme/0/images.txt")
        with open(extrinsics_path, "r") as f:
            lines = f.readlines()
        total_len = len(lines[4::2])
    else:
        raise ValueError(f"Unknown data_type: {data_type} / 未知的数据类型：{data_type}")

    train_indices, test_indices = split_train_test(total_len, test_mode, test_params)

    print(f"[Eval] total images: {total_len} / 图像总数：{total_len}")
    print(f"[Eval] train images: {len(train_indices)}, test images: {len(test_indices)} / 训练图像：{len(train_indices)}，测试图像：{len(test_indices)}")
    if test_mode is not None:
        print(f"[Eval] test mode: {test_mode}, params: {test_params} / 测试模式：{test_mode}，参数：{test_params}")

    if data_type == "COLMAP":
        dataset = PMEDataset.COLMAP(json_data, train_indices=train_indices)
    elif data_type == "MVSFormerPP":
        dataset = PMEDataset.MVSFormerPP(json_data, train_indices=train_indices)
    else:
        raise ValueError(f"Unknown data_type: {data_type} / 未知的数据类型：{data_type}")

    model = train.create_model_from_dataset(dataset, json_data)

    checkpoint_path = json_data.get("checkpoint", "")
    if checkpoint_path:
        print(f"[Eval] resume checkpoint path: {model.checkpoint_path} / 续训检查点：{model.checkpoint_path}")
        print(f"[Eval] model.start_epoch={model.start_epoch}, "
              f"train_params.epoch={dataset.train_params['epoch']} / 起始 epoch={model.start_epoch}，目标 epoch={dataset.train_params['epoch']}")

    target_epoch = dataset.train_params["epoch"]
    resume_available = bool(checkpoint_path) and os.path.exists(model.checkpoint_path)

    if resume_available and model.start_epoch >= target_epoch:
        print(f"[Eval] checkpoint epoch {model.start_epoch} >= target {target_epoch}, "
              f"skipping training... / 检查点 epoch {model.start_epoch} >= 目标 {target_epoch}，跳过训练...")
        eval_ckpt_path = model.checkpoint_path
    else:
        split_info = {
            "train_indices": train_indices,
            "test_indices": test_indices,
            "total_len": total_len,
            "test_mode": test_mode,
            "test_params": test_params,
        }
        split_path = os.path.join(model.output_path, "train_test_split.json")
        os.makedirs(model.output_path, exist_ok=True)
        with open(split_path, 'w') as f:
            json.dump(split_info, f, indent=2)
        print(f"[Eval] saved train/test split to {split_path} / 训练/测试划分已保存至 {split_path}")

        train.train(dataset, model, train_indices=train_indices, num_test=len(test_indices))
        eval_ckpt_path = os.path.join(model.output_path, f'checkpoint_{target_epoch}.pth')
        if target_epoch == 0 and not os.path.exists(eval_ckpt_path):
            eval_ckpt_path = os.path.join(model.output_path, 'checkpoint_init.pth')

    if len(test_indices) > 0:
        if os.path.exists(eval_ckpt_path):
            ckpt = torch.load(eval_ckpt_path, map_location='cpu', weights_only=False)
            print(f"[Eval] evaluating checkpoint: {eval_ckpt_path} (epoch={ckpt.get('epoch', 0)}) / 正在评测检查点：{eval_ckpt_path}（epoch={ckpt.get('epoch', 0)}）")
            load_checkpoint_data(model, ckpt)
            try:
                import lpips as lpips_lib
                lpips_fn = lpips_lib.LPIPS(net='alex').to(dataset.device)
            except ImportError:
                print("[Eval] lpips not installed, skipping LPIPS / 未安装 lpips，跳过 LPIPS")
                lpips_fn = None
            evaluate(dataset, model, test_indices,
                     ckpt['mu0'].to(dataset.device),
                     ckpt['sigma'].to(dataset.device) if 'sigma' in ckpt else None,
                     ckpt['color_coeffs_points'].to(dataset.device),
                     ckpt['triangles'].to(dataset.device),
                     dataset.train_params, model.output_path,
                     lpips_fn, ckpt.get('use_background', dataset.use_background))
        else:
            print(f"[Eval] warning: checkpoint {eval_ckpt_path} not found, skipping evaluation / 警告：检查点 {eval_ckpt_path} 不存在，跳过评测")

    # --- 进程退出前的显存清理 / GPU cleanup before exit ---
    o3d.core.cuda.release_cache()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
    import gc
    gc.collect()