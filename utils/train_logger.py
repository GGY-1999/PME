"""
Module: train_logger / 训练日志
Description: Train-level logging helpers. Keeps Visdom formatting, progress
             panels and image bookkeeping out of the training loop.
             训练级日志封装：把 Visdom 格式、进度面板和图像选择从训练循环里拿出来。
"""
import numpy as np
import torch

from utils.visdom_logger import VisdomLogger


def build_comparison_strip(render, mu0, gt, loss, mask, threshold):
    """Build the 4-panel uint8 CHW strip used for max/min image logs."""
    render = render[::3, ::3, :]
    render[render > 1] = 1
    render[render < 0] = 0
    mu0 = mu0[::3, ::3, :]
    mu0[mu0 > 1] = 1
    mu0[mu0 < 0] = 0
    gt = gt[::3, ::3, :]
    loss = loss[::3, ::3]
    mask = mask[::3, ::3]

    img1 = (render * 255).astype(np.uint8).transpose(2, 0, 1)
    img1_5 = (mu0 * 255).astype(np.uint8).transpose(2, 0, 1)
    img2 = (gt * 255).astype(np.uint8).transpose(2, 0, 1)
    loss = loss * mask
    loss[loss > threshold] = threshold
    loss = (loss[None, :, :].repeat(3, axis=0) / threshold * 255).astype(np.uint8)
    return np.concatenate((img1, loss, img1_5, img2), axis=2)


class ImageTracker:
    """Tracks the max/min-loss view of one epoch and writes it at epoch end."""

    def __init__(self, enabled):
        self.enabled = enabled
        self.reset()

    def reset(self):
        self.max_item = None
        self.min_item = None
        self.loss_max = 0.0
        self.loss_min = 1.0

    def update(self, losses, mask_sum, image_length, images, render, mu0,
               loss_img, mask, image_names):
        if not self.enabled:
            return

        valid_max_mask = mask_sum / image_length >= 0.1
        if valid_max_mask.any():
            valid_losses = losses[valid_max_mask]
            valid_max = torch.max(valid_losses)
            if valid_max.item() >= self.loss_max:
                idx = torch.where(valid_max_mask)[0][torch.argmax(valid_losses)]
                self.loss_max = valid_max.item()
                self.max_item = {
                    "render": render[idx, :, :, :].detach().cpu().numpy(),
                    "mu0": mu0[idx, :, :, :].detach().cpu().numpy(),
                    "loss": loss_img[idx, :, :].detach().cpu().numpy(),
                    "gt": images[idx, :, :, :].detach().cpu().numpy(),
                    "mask": mask[idx, :, :].detach().cpu().numpy(),
                    "name": image_names[int(idx)],
                    "coverage": (mask_sum[idx] / image_length).item(),
                }

        valid_min_mask = mask_sum / image_length >= 0.1
        if valid_min_mask.any():
            valid_losses = losses[valid_min_mask]
            valid_min = torch.min(valid_losses)
            if valid_min.item() <= self.loss_min:
                idx = torch.where(valid_min_mask)[0][torch.argmin(valid_losses)]
                self.loss_min = valid_min.item()
                self.min_item = {
                    "render": render[idx, :, :, :].detach().cpu().numpy(),
                    "mu0": mu0[idx, :, :, :].detach().cpu().numpy(),
                    "loss": loss_img[idx, :, :].detach().cpu().numpy(),
                    "gt": images[idx, :, :, :].detach().cpu().numpy(),
                    "mask": mask[idx, :, :].detach().cpu().numpy(),
                    "name": image_names[int(idx)],
                    "coverage": (mask_sum[idx] / image_length).item(),
                }

    def write(self, vis_logger, epoch, threshold):
        if not self.enabled or self.max_item is None or self.min_item is None:
            return
        for item, win, title_prefix, loss in (
                (self.max_item, "combinedMax", "Combined ImageMax", self.loss_max),
                (self.min_item, "combinedMin", "Combined ImageMin", self.loss_min)):
            strip = build_comparison_strip(
                item["render"], item["mu0"], item["gt"], item["loss"],
                item["mask"], threshold)
            width_viz = 2200
            height_viz = int(np.round(width_viz * strip.shape[1] / strip.shape[2]))
            vis_logger.image(
                strip,
                win=win,
                opts=dict(
                    title=f"{title_prefix}: {item['name']} "
                          f"loss={loss:.6f} mask={item['coverage']:.5%}",
                    width=width_viz,
                    height=height_viz,
                ),
            )


class TrainLogger:
    """High-level logger used by the training loop."""

    def __init__(self, output_path):
        self.vis = VisdomLogger()
        self.enabled = self.vis.enabled
        self.log_images = self.enabled
        self.images = ImageTracker(self.log_images)

        self.model = None
        self.total_dataset_len = 0
        self.total_steps = 0
        self.gpu_total_mem = 0.0
        self.train_test_info = ""
        self._loss_started = False
        self._last_elapsed = "--:--"
        self._last_eta = "--:--"
        self._last_speed = 0.0
        self._last_pct = 0.0
        self._last_n = 0
        self._last_gpu_mem = 0.0

    @staticmethod
    def _format_seconds(seconds):
        hours, rem = divmod(int(seconds), 3600)
        minutes, secs = divmod(rem, 60)
        if hours >= 1:
            return f"{hours}:{minutes:02d}:{secs:02d}"
        return f"{minutes:02d}:{secs:02d}"

    def _progress_html(self, initial=False):
        points = self.model.mu0.shape[0] if self.model is not None else 0
        triangles = self.model.triangles.shape[0] if self.model is not None else 0
        if initial:
            speed_line = "Speed: -- it/s"
            eta_line = "ETA: --<br>"
            progress_line = f"Progress: 0.0% (0/{self.total_steps})"
            gpu_line = f"GPU Mem: -- / {self.gpu_total_mem:.0f} MB"
            bar_width = 0.0
        else:
            speed_line = (f"{self._last_elapsed}<{self._last_eta}, "
                          f"{self._last_speed:.2f} it/s")
            eta_line = ""
            progress_line = (f"Progress: {self._last_pct:.1f}% "
                             f"({self._last_n}/{self.total_steps})")
            gpu_line = f"GPU Mem: {self._last_gpu_mem:.0f} / {self.gpu_total_mem:.0f} MB"
            bar_width = self._last_pct

        return (
            f"<div style='font-family:monospace;font-size:14px;line-height:1.8;'>"
            f"{speed_line}<br>"
            f"{eta_line}{progress_line}<br>"
            f"{self.train_test_info}"
            f"Points: {points}<br>"
            f"Triangles: {triangles}<br>"
            f"{gpu_line}<br>"
            f"<div style='background:#333;border-radius:4px;width:100%;height:20px;margin-top:6px;'>"
            f"<div style='background:#4CAF50;border-radius:4px;width:{bar_width:.1f}%;height:100%;'></div>"
            f"</div></div>"
        )

    def _sync_enabled(self):
        if self.enabled and not self.vis.enabled:
            self.enabled = False
            self.log_images = False
            self.images.enabled = False

    def start(self, total_dataset_len, num_test, model, gpu_total_mem, total_steps):
        self.model = model
        self.total_dataset_len = total_dataset_len
        self.total_steps = total_steps
        self.gpu_total_mem = gpu_total_mem
        self._last_gpu_mem = 0.0
        self.train_test_info = f"Train Images: {total_dataset_len}<br>"
        if num_test > 0:
            self.train_test_info += f"Test Images: {num_test}<br>"

        if not self.enabled:
            return
        self.vis.text(
            self._progress_html(initial=True),
            win="progress",
            opts=dict(title="Training Progress"),
        )
        self._sync_enabled()

    def begin_epoch(self):
        self._sync_enabled()
        self.images.reset()

    def update_image_candidates(self, losses, mask_sum, image_length, images,
                                render, mu0, loss_img, mask, image_names):
        self._sync_enabled()
        self.images.update(losses, mask_sum, image_length, images, render, mu0,
                           loss_img, mask, image_names)

    def log_epoch_images(self, epoch, threshold):
        self._sync_enabled()
        self.images.write(self.vis, epoch, threshold)

    def log_step(self, loss1, pbar, total_steps, iteration, device):
        self._sync_enabled()
        if not self.enabled:
            return

        tqdm_info = pbar.format_dict
        speed = tqdm_info['rate'] if tqdm_info['rate'] is not None else 0
        remaining = (total_steps - pbar.n) / speed if speed > 0 else 0
        progress_pct = (pbar.n / total_steps * 100) if total_steps > 0 else 0
        free_bytes, total_bytes = torch.cuda.mem_get_info(device)
        self._last_gpu_mem = (total_bytes - free_bytes) / 1024**2
        self._last_elapsed = self._format_seconds(tqdm_info['elapsed'])
        self._last_eta = self._format_seconds(remaining) if remaining > 0 else "--:--"
        self._last_speed = speed
        self._last_pct = progress_pct
        self._last_n = pbar.n

        self.vis.text(
            self._progress_html(),
            win="progress",
            opts=dict(title="Training Progress"),
        )

        epoch_pos = self.model.start_epoch + iteration / max(1, self.total_dataset_len)
        if not self._loss_started:
            self.vis.line(
                [loss1.item()], [epoch_pos],
                win="loss1",
                opts=dict(title="Training Loss1", xlabel="Epoch", ylabel="Loss"),
            )
            self._loss_started = True
        else:
            self.vis.line(
                [loss1.item()], [epoch_pos],
                win="loss1",
                update="append",
            )
        self._sync_enabled()

    def log_epoch(self, epoch, model):
        self._sync_enabled()
        if not self.enabled:
            return
        self.model = model
        self.vis.text(
            self._progress_html(),
            win="progress",
            opts=dict(title="Training Progress"),
        )

    def close(self):
        self.vis.close()
