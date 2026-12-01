"""
Package: renderers / 渲染器模块
Description: Rendering modules for PME model. Supports probabilistic rendering
             and nvdiffrast-based rendering.
             PME 模型的渲染模块，支持概率渲染和基于 nvdiffrast 的渲染。
"""
from color_modes import make_color_fn

from .base import BaseRenderer
from .probabilistic_renderer import ProbabilisticRenderer
from .nvdiffrast_renderer import NvdiffrastRenderer
from .pytorch3d_renderer import Pytorch3DRenderer


def create_renderer(renderer_config: dict, model) -> BaseRenderer:
    # 根据 model 的颜色模式一次性构造无状态颜色计算闭包，
    # 渲染器仅依赖 callable，不再持有 model 引用。
    # renderer_config 为顶层字典，含 type 及各渲染器专属参数，
    # 各渲染器只读取自己需要的键，缺失直接报错（不设默认值）。
    renderer_type = renderer_config["type"]
    color_fn = make_color_fn(model)

    if renderer_type == "PMR":
        return ProbabilisticRenderer(color_fn,
                                     n_sample=renderer_config["n_sample"],
                                     num_sigma=renderer_config["num_sigma"])
    elif renderer_type == "nvdiffrast":
        return NvdiffrastRenderer(color_fn)
    elif renderer_type == "pytorch3d":
        return Pytorch3DRenderer(
            color_fn,
            blur_radius=renderer_config["blur_radius"],
            faces_per_pixel=renderer_config["faces_per_pixel"])
    else:
        raise ValueError(
            f"Unknown renderer type: {renderer_type}. "
            f"Supported: 'PMR', 'nvdiffrast', 'pytorch3d'"
        )