"""文件工具函数。"""

import os
import uuid
import shutil
from pathlib import Path
from datetime import datetime
from typing import Optional


def ensure_dir(dir_path: str) -> Path:
    """确保目录存在，不存在则创建。"""
    p = Path(dir_path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def get_task_dir(base_dir: str, task_id: Optional[str] = None) -> tuple:
    """创建并返回任务目录。

    Args:
        base_dir: 基础目录
        task_id: 任务 ID，不提供则自动生成

    Returns:
        (task_id, task_dir_path)
    """
    if task_id is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        uid = uuid.uuid4().hex[:8]
        task_id = f"{timestamp}_{uid}"

    task_dir = Path(base_dir) / task_id
    task_dir.mkdir(parents=True, exist_ok=True)

    # 创建子目录
    (task_dir / "images").mkdir(exist_ok=True)
    (task_dir / "logs").mkdir(exist_ok=True)
    (task_dir / "mineru_output").mkdir(exist_ok=True)
    (task_dir / "cropped").mkdir(exist_ok=True)

    return task_id, str(task_dir)


def save_uploaded_file(uploaded_file, target_dir: str) -> str:
    """保存上传的文件到目标目录。

    Args:
        uploaded_file: Streamlit UploadedFile 对象或文件路径
        target_dir: 目标目录

    Returns:
        保存后的文件路径
    """
    ensure_dir(target_dir)

    # 如果是 Streamlit UploadedFile
    if hasattr(uploaded_file, "name") and hasattr(uploaded_file, "getbuffer"):
        file_name = uploaded_file.name
        target_path = os.path.join(target_dir, file_name)
        with open(target_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        return target_path

    # 如果是字符串路径，直接复制（源和目标相同时跳过）
    if isinstance(uploaded_file, str):
        file_name = os.path.basename(uploaded_file)
        target_path = os.path.join(target_dir, file_name)
        if os.path.abspath(uploaded_file) == os.path.abspath(target_path):
            return target_path
        shutil.copy2(uploaded_file, target_path)
        return target_path

    raise ValueError(f"不支持的文件类型: {type(uploaded_file)}")


def get_file_extension(file_path: str) -> str:
    """获取文件扩展名（小写）。"""
    return os.path.splitext(file_path)[1].lower()


def is_image_file(file_path: str) -> bool:
    """判断是否为图片文件。"""
    ext = get_file_extension(file_path)
    return ext in {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}


def is_pdf_file(file_path: str) -> bool:
    """判断是否为 PDF 文件。"""
    return get_file_extension(file_path) == ".pdf"
