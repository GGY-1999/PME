"""
Module: visdom_logger / Visdom 日志
Description: Small Visdom wrapper used by training. If Visdom is not installed or
             its server is not running, every method is a no-op, so training is
             unaffected.
             Visdom 日志封装。未安装 Visdom 或服务未启动时所有方法都是 no-op，
             不影响训练。
"""


class VisdomLogger:
    def __init__(self):
        self.client = None
        self.enabled = False

        try:
            import logging

            import visdom

            # raise_exceptions=True makes a missing server fail here instead of
            # printing a traceback from inside Visdom.
            # raise_exceptions=True 让服务未启动时在这里失败，而不是在 Visdom
            # 内部打印 traceback。
            visdom_logger = logging.getLogger("visdom")
            old_level = visdom_logger.level
            visdom_logger.setLevel(logging.ERROR)
            try:
                self.client = visdom.Visdom(raise_exceptions=True)
                self.enabled = True
            finally:
                visdom_logger.setLevel(old_level)
        except Exception:
            self.client = None
            self.enabled = False

    def _call(self, name, *args, **kwargs):
        if not self.enabled or self.client is None:
            return None
        try:
            return getattr(self.client, name)(*args, **kwargs)
        except Exception:
            # Logging must never interrupt training.
            # 日志失败不能中断训练。
            print("[logging] Visdom connection lost; logging disabled. / "
                  "Visdom 连接断开，日志已关闭。")
            self.enabled = False
            self.client = None
            return None

    def text(self, *args, **kwargs):
        return self._call("text", *args, **kwargs)

    def line(self, *args, **kwargs):
        return self._call("line", *args, **kwargs)

    def image(self, *args, **kwargs):
        return self._call("image", *args, **kwargs)

    def close(self):
        # Visdom has no writer thread that must be joined.
        # Visdom 没有必须 join 的 writer 线程。
        pass
