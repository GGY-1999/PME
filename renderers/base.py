"""
Module: base / 渲染器基类
Description: Base renderer class defining the interface for all renderers.
            定义所有渲染器接口的基础渲染器类。
"""
import torch


class BaseRenderer:
    """
    Base class for renderers / 渲染器基类.
    
    Defines the interface that all renderers must implement.
    定义所有渲染器必须实现的接口。
    """
    def render(
        self,
        mu0: torch.Tensor,
        sigma: torch.Tensor,
        color_coeffs_points: torch.Tensor,
        triangles: torch.Tensor,
        poses: torch.Tensor,
        fx: float,
        fy: float,
        cx: float,
        cy: float,
        w: int,
        h: int,
        bg_color: torch.Tensor = None,
        debug: bool = False,
        training: bool = True,
        hard_mu0: bool = False,
    ):
        """
        Render the scene / 渲染场景.
        
        Args / 参数:
            mu0: Vertex positions / 顶点位置
            sigma: Opacity values / 不透明度值
            color_coeffs_points: Color coefficients / 颜色系数
            triangles: Triangle indices / 三角形索引
            poses: Camera pose matrices / 相机位姿矩阵
            fx, fy: Focal lengths / 焦距
            cx, cy: Principal points / 主点
            w, h: Image dimensions / 图像尺寸
            bg_color: Background color / 背景颜色
            debug: Whether to enable debug mode / 是否启用调试模式
            training: Whether in training mode / 是否处于训练模式
            hard_mu0: Whether to render the mu0 outputs with hard edges / 是否用硬边渲染 mu0 输出
        """
        raise NotImplementedError