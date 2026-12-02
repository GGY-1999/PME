"""
Module: base / 数据集基类
Description: Base dataset class for PME model. Handles data loading
             (images, camera_records) for COLMAP and MVSFormerPP formats.
             PME 模型的基础数据集类，处理 COLMAP 和 MVSFormerPP 格式的数据加载。
"""
from torch.utils.data import Dataset
import cv2
import numpy as np


class BasePMEDataset(Dataset):
    """
    Base dataset class for PME model / PME 模型的基础数据集类.
    
    Handles image loading, camera_records parsing, and provides
    the data iteration interface. Model parameters are managed by model.Model.
    处理图像加载、相机记录解析，并提供数据迭代接口。模型参数由 model.Model 管理。
    """

    def __init__(self, json_data, train_indices=None):
        super().__init__()

        self.train_params = json_data["train_params"]
        self.device = json_data["device"]

        self._parse_paths(json_data)

        self.triangulation_type = json_data.get("triangulation", "SPR")

        bg = json_data.get("background", False)
        if isinstance(bg, bool):
            self.use_background = bg
            self.bg_target_size = 100
        elif isinstance(bg, dict):
            self.use_background = True
            self.bg_target_size = bg.get("target_size", 100)
        else:
            self.use_background = False
            self.bg_target_size = 100

        self.train_indices = train_indices

        print("[Init] loading images and camera records... / 正在加载图像与相机记录...")
        self._load_images_and_camera_records(json_data)
        print(f"[Init]   -> {len(self.images)} images loaded / 已加载 {len(self.images)} 张图像")

    # ==================== Abstract Methods / 抽象方法 ====================

    def _parse_paths(self, json_data):
        raise NotImplementedError

    def _get_ply_path(self, json_data):
        raise NotImplementedError

    def _load_images_and_camera_records(self, json_data):
        raise NotImplementedError

    # ==================== Image Loading / 图像加载 ====================

    def _load_image_with_alpha(self, image_path):
        image = cv2.imread(image_path, cv2.IMREAD_UNCHANGED) / 255.0
        if self.use_background:
            image = image[:, :, [2, 1, 0]]
            image_alpha = np.ones_like(image[:, :, 0])
        else:
            if image.shape[2] == 4:
                image_alpha = image[:, :, -1]
            else:
                image_alpha = np.ones_like(image[:, :, 0])
            image = image[:, :, [2, 1, 0]] * image_alpha[:, :, None] + (1 - image_alpha[:, :, None]) * 0
        return image, image_alpha

    # ==================== Camera Center Extraction / 相机中心提取 ====================

    def _extract_camera_centers(self):
        centers = []
        for item in self.camera_records:
            pose = item[1]
            c2w = np.linalg.inv(pose.cpu().numpy())
            centers.append(c2w[:3, 3])
        return np.stack(centers)

    # ==================== PyTorch Dataset Interface / PyTorch 数据集接口 ====================

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        raise NotImplementedError