"""
Module: COLMAP / COLMAP 数据集
Description: Dataset class for COLMAP format data. Handles COLMAP-specific path parsing,
             image loading, and data iteration.
             COLMAP 格式数据的数据集类，处理 COLMAP 特定的路径解析、图像加载和数据迭代。
"""
import torch
import os
import numpy as np
import kornia

from PMEDataset.base import BasePMEDataset
from utils.image_utils import find_image_path


# ==================== COLMAP Dataset Class / COLMAP 数据集类 ====================


class COLMAP(BasePMEDataset):
    """
    COLMAP dataset implementation / COLMAP 数据集实现.
    """

    def __init__(self, json_data, train_indices=None):
        super().__init__(json_data, train_indices)

    def _parse_paths(self, json_data):
        """Parse output path, data path, and AABB from JSON config / 从 JSON 配置解析输出路径、数据路径和 AABB"""
        self.output_path = json_data["output_path"]
        self.data_path = json_data["data_path"]

        if "AABB" in json_data:
            self.aabb = json_data["AABB"]
        else:
            self.aabb = {
                "min": [-10, -10, -10],
                "max": [10, 10, 10]
            }

    def _get_ply_path(self, json_data):
        return os.path.join(self.data_path, "pme/0/fused.ply")

    def _load_intrinsics_dict(self, json_data):
        """Load camera intrinsics and return a dict keyed by camera_id / 加载相机内参并返回以 camera_id 为键的字典"""
        data_path = json_data["data_path"]
        intrinsics_path = os.path.join(data_path, "pme/0/cameras.txt")
        intrinsics_dict = {}
        with open(intrinsics_path, "r") as f:
            for line in f.readlines():
                if not line.startswith("#"):
                    info = line.strip().split(" ")
                    camera_id = info[0]
                    intrinsic_raw = torch.from_numpy(np.array([float(x) for x in info[2:]]))
                    if intrinsic_raw.shape[0] == 5:
                        intrinsic = torch.zeros((6,), dtype=torch.float32)
                        intrinsic[:3] = intrinsic_raw[:3]
                        intrinsic[3] = intrinsic_raw[2]
                        intrinsic[4:] = intrinsic_raw[3:]
                    else:
                        intrinsic = intrinsic_raw
                    intrinsics_dict[camera_id] = intrinsic
        return intrinsics_dict

    def _load_images_and_camera_records(self, json_data):
        """Load images and camera records from COLMAP format / 从 COLMAP 格式加载图像和相机记录"""
        intrinsics_dict = self._load_intrinsics_dict(json_data)

        self.images = []
        self.image_alpha_list = []
        self.image_names = []
        self.camera_records = []

        data_path = json_data["data_path"]
        image_path = os.path.join(data_path, "images")
        extrinsics_path = os.path.join(data_path, "pme/0/images.txt")

        with open(extrinsics_path, "r") as f:
            lines = f.readlines()

        for image_index, line in enumerate(lines[4::2]):
            info = line.strip().split(" ")
            pose_raw = torch.from_numpy(
                np.array([float(x) for x in info[1:8]], dtype=np.float32)
            ).to(self.device)
            # 四元数 + 平移 → 4x4 矩阵 / Quaternion + translation → 4x4 matrix
            rotation = kornia.geometry.quaternion_to_rotation_matrix(pose_raw[:4])
            t = pose_raw[4:]
            pose = torch.cat([rotation, t.unsqueeze(1)], dim=1)
            pose = torch.cat([pose, torch.tensor([[0, 0, 0, 1]]).to(self.device)], dim=0)
            camera_id = info[8]
            image_name = info[9]
            self.image_names.append(os.path.splitext(image_name)[0])

            # 读取图片 / Load image
            image_path_full, _ = find_image_path(image_path, image_name)
            image, image_alpha = self._load_image_with_alpha(image_path_full)
            self.images.append(torch.from_numpy(image.astype(np.float32)))
            self.image_alpha_list.append(torch.from_numpy(image_alpha.astype(np.float32)))

            # 从字典解析内参 / Resolve intrinsic from dict
            intrinsic = intrinsics_dict[camera_id]

            self.camera_records.append([image_index, pose, intrinsic])

    def __getitem__(self, idx):
        """
        Get dataset item / 获取数据集项.
        
        Returns / 返回:
            image: RGB image tensor / RGB 图像张量
            pose: Camera pose matrix (4x4) / 相机位姿矩阵 (4x4)
            intrinsic: Camera intrinsic parameters / 相机内参
            image_alpha: Alpha channel / Alpha 通道
            image_index: Image index / 图像索引
            idx: Dataset index / 数据集索引
            image_name: Original image name / 原始图像名称
        """
        image_index, pose, intrinsic = self.camera_records[idx]
        image = self.images[idx].to(self.device)
        image_alpha = self.image_alpha_list[idx].to(self.device)
        return image, pose, intrinsic, image_alpha, image_index, idx, self.image_names[idx]