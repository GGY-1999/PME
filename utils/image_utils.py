"""
Module: image_utils / 图像工具
Description: Utility functions for image path resolution and manipulation.
             图像路径解析和处理的工具函数。
"""
import os
import glob


def find_image_path(image_dir, image_name):
    """
    Find the actual image file path, supporting various extensions / 查找实际图像文件路径，支持多种扩展名.
    
    First checks if the exact path exists, then searches for files with the same
    base name but different extensions (e.g., .png, .jpg, .exr).
    首先检查精确路径是否存在，然后搜索相同基础名称但不同扩展名的文件。
    
    Args / 参数:
        image_dir: Directory containing images / 包含图像的目录
        image_name: Image filename / 图像文件名
    
    Returns / 返回值:
        Tuple of (full_path, basename) / (完整路径, 文件名) 元组
    
    Raises / 异常:
        FileNotFoundError: If no matching image file is found / 如果找不到匹配图像文件
    """
    if os.path.exists(os.path.join(image_dir, image_name)):
        return os.path.join(image_dir, image_name), image_name

    base_name = os.path.splitext(image_name)[0]
    matches = glob.glob(os.path.join(image_dir, base_name + ".*"))
    if len(matches) == 0:
        raise FileNotFoundError(
            f"No image found for '{image_name}' in {image_dir} / 在 {image_dir} 中找不到图像 '{image_name}'"
        )
    return matches[0], os.path.basename(matches[0])