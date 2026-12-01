"""
Module: MVSFormerPP / MVSFormerPP 数据集
Description: Dataset class for MVSFormerPP format data. Handles MVSFormerPP-specific path parsing,
             image loading, and data iteration.
             MVSFormerPP 格式数据的数据集类，处理 MVSFormerPP 特定的路径解析、图像加载和数据迭代。
"""
import torch
import os
import json
import numpy as np

from PMEDataset.base import BasePMEDataset
from utils.image_utils import find_image_path


# ==================== MVSFormerPP Dataset Class / MVSFormerPP 数据集类 ====================


class MVSFormerPP(BasePMEDataset):
    """
    MVSFormerPP dataset implementation / MVSFormerPP 数据集实现.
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
            aabb_crop_path = os.path.join(self.data_path, "aabb_crop.json")
            if os.path.exists(aabb_crop_path):
                with open(aabb_crop_path, 'r') as f:
                    aabb_data = json.load(f)
                self.aabb = {
                    "min": aabb_data["aabb_min"],
                    "max": aabb_data["aabb_max"]
                }
            else:
                self.aabb = {
                    "min": [-10, -10, -10],
                    "max": [10, 10, 10]
                }

    def _get_ply_path(self, json_data):
        """Get PLY point cloud path / 获取 PLY 点云路径"""
        return os.path.join(self.data_path, "clean.ply")

    def _load_images_and_camera_records(self, json_data):
        """Load images and camera records from MVSFormerPP format / 从 MVSFormerPP 格式加载图像和相机记录"""
        self.images = []
        self.image_alpha_list = []
        self.image_names = []
        self.camera_records = []

        data_path = json_data["data_path"]
        cams_path = os.path.join(data_path, "cams")
        images_path = os.path.join(data_path, "images")
        cam_files = sorted([f for f in os.listdir(cams_path) if f.endswith("_cam.txt")])

        for image_index, cam_file in enumerate(cam_files):
            cam_file_path = os.path.join(cams_path, cam_file)
            base_name = cam_file[:-len("_cam.txt")]
            self.image_names.append(base_name)
            image_path, _ = find_image_path(images_path, base_name)

            image, image_alpha = self._load_image_with_alpha(image_path)
            self.images.append(torch.from_numpy(image.astype(np.float32)))
            self.image_alpha_list.append(torch.from_numpy(image_alpha.astype(np.float32)))

            # 读取相机参数 / Read camera parameters
            with open(cam_file_path, "r") as f:
                lines = [line.rstrip() for line in f.readlines()]

            extrinsics = np.fromstring(" ".join(lines[1:5]), dtype=np.float32, sep=" ").reshape((4, 4))
            intrinsics = np.fromstring(" ".join(lines[7:10]), dtype=np.float32, sep=" ").reshape((3, 3))

            orig_h, orig_w = image.shape[:2]

            intrinsic = torch.zeros((6,), dtype=torch.float32)
            intrinsic[0] = float(orig_w)
            intrinsic[1] = float(orig_h)
            intrinsic[2] = float(intrinsics[0, 0])
            intrinsic[3] = float(intrinsics[1, 1])
            intrinsic[4] = float(intrinsics[0, 2])
            intrinsic[5] = float(intrinsics[1, 2])

            pose = torch.from_numpy(extrinsics).to(self.device)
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