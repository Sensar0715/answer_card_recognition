"""统一日志模块。

基于 loguru，支持控制台和文件双输出。
修复：loguru 使用 {} 格式化，非 Python logging 的 %() 格式。
"""

import sys
from pathlib import Path
from loguru import logger

# 防止重复添加 handler 的标记
_HANDLERS_ADDED = False

LOGURU_FORMAT = (
    "{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name} | {message}"
)


def setup_logger(
    task_id: str = "default",
    log_dir: str = "./debug",
    level: str = "DEBUG",
) -> str:
    """设置日志器，返回日志文件路径。

    只会添加一次 handler，重复调用不会重复添加。

    Args:
        task_id: 任务 ID
        log_dir: 日志根目录
        level: 日志级别

    Returns:
        日志文件路径
    """
    global _HANDLERS_ADDED

    if _HANDLERS_ADDED:
        # 已设置过，不重复添加 handler
        return ""

    # 移除默认 handler
    logger.remove()

    # 控制台输出
    logger.add(
        sys.stdout,
        level=level,
        format=LOGURU_FORMAT,
        colorize=True,
    )

    # 文件输出
    log_subdir = Path(log_dir) / task_id / "logs"
    log_subdir.mkdir(parents=True, exist_ok=True)
    log_file = log_subdir / "run.log"

    logger.add(
        str(log_file),
        level=level,
        format=LOGURU_FORMAT,
        rotation="10 MB",
        retention="7 days",
        encoding="utf-8",
    )

    _HANDLERS_ADDED = True
    logger.info(f"日志系统初始化完成 | 文件: {log_file}")
    return str(log_file)


def get_logger(name: str = ""):
    """获取带模块名称的日志器。"""
    if name:
        return logger.bind(name=name)
    return logger
