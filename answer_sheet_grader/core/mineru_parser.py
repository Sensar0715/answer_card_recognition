"""MinerU 版面解析模块。

支持三种模式：
1. CLI 模式：调用 mineru 命令行
2. SDK 模式：调用 MinerU Python SDK（TODO）
3. Mock 模式：MinerU 不可用时返回空结构（不崩溃）

所有调用结果强制落盘到 DebugManager 的 06_mineru 目录。
如果当前环境没有安装 MinerU，写入 mineru_status.json 记录原因。
"""

import os
import json
import subprocess
import shutil
from pathlib import Path
from typing import Optional, List, Dict, Any, Tuple
from loguru import logger

from utils.file_utils import ensure_dir
from utils.image_utils import read_image, save_image, draw_bbox


# -----------------------------------------------------------
# 类型别名
# -----------------------------------------------------------
BBox = Tuple[float, float, float, float]
Block = Dict[str, Any]

TYPE_COLORS = {
    "text": (0, 255, 0), "title": (255, 0, 0), "table": (0, 0, 255),
    "image": (255, 255, 0), "figure": (255, 0, 255), "header": (128, 128, 0),
    "footer": (0, 128, 128), "reference": (128, 0, 128), "equation": (255, 128, 0),
    "abstract": (0, 128, 255),
}


class MineruParser:
    """MinerU 版面解析器。

    debug_manager 会接管所有中间文件的保存。
    """

    def __init__(self, config: dict, debug_manager=None):
        self.enabled = config.get("enabled", True)
        self.backend = config.get("backend", "cli")
        self.cli_command = config.get("cli_command", "mineru")
        self.magic_model = config.get("magic_model", False)
        self.parse_method = config.get("parse_method", "auto")
        self.lang = config.get("lang", "ch")
        self.device = config.get("device", "cpu")
        self.timeout = config.get("timeout", 300)
        self.mock_json_dir = config.get("mock_json_dir", "./temp/")
        self.debug = debug_manager
        self._available = False
        self._check_availability()

    # ================================================================
    # 核心方法
    # ================================================================

    def parse_image(self, image_path: str, task_id: str) -> Optional[dict]:
        """解析单张图片，返回 MinerU JSON 结构。"""
        logger.info(f"MinerU 版面解析开始: {image_path}")

        # 保存命令文件
        cmd_text = f"mineru -p {image_path} -o <output_dir> -m {self.parse_method} -l {self.lang} -d {self.device}"
        if self.debug:
            self.debug.save_text("06_mineru", "mineru_command.txt", cmd_text)

        if not self.enabled:
            logger.info("MinerU 已禁用，进入 Mock 模式")
            return self._handle_mock(image_path, "disabled_by_config")

        if not self._available:
            logger.warning("MinerU 不可用，进入 Mock 模式")
            return self._handle_mock(image_path, "mineru_not_available")

        if self.backend == "cli":
            return self._parse_cli(image_path, task_id)

        if self.backend == "sdk":
            return self._parse_sdk(image_path, task_id)

        if self.backend == "mock":
            return self._handle_mock(image_path, "backend_is_mock")

        logger.error(f"未知的 MinerU backend: {self.backend}")
        return self._handle_mock(image_path, f"unknown_backend_{self.backend}")

    # ================================================================
    # Block / BBox 工具（保持兼容）
    # ================================================================

    @staticmethod
    def get_bbox_from_block(block: Block) -> Optional[BBox]:
        if "bbox" in block and len(block["bbox"]) == 4:
            return tuple(block["bbox"][:4])
        if "poly" in block and len(block["poly"]) >= 8:
            poly = block["poly"]
            xs = [poly[i] for i in range(0, len(poly), 2)]
            ys = [poly[i] for i in range(1, len(poly), 2)]
            return (min(xs), min(ys), max(xs), max(ys))
        return None

    @staticmethod
    def extract_regions_by_type(parse_result: dict, block_type: Optional[str] = None) -> List[Block]:
        if parse_result is None:
            return []
        blocks = parse_result.get("para_blocks") or []
        if block_type is None:
            return blocks
        return [b for b in blocks if b.get("type") == block_type]

    @staticmethod
    def extract_all_blocks(parse_result: dict) -> List[Block]:
        if parse_result is None:
            return []
        return list(parse_result.get("para_blocks") or []) + list(parse_result.get("discarded_blocks") or [])

    def read_json(self, json_path: str) -> Optional[dict]:
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"MinerU JSON 读取失败: {json_path}\n{e}")
            return None

    def crop_region_by_bbox(self, image_path: str, bbox: BBox, output_path: str, margin: int = 5) -> Optional[str]:
        try:
            img = read_image(image_path)
            x1, y1, x2, y2 = [int(v) for v in bbox]
            h, w = img.shape[:2]
            x1, y1 = max(0, x1 - margin), max(0, y1 - margin)
            x2, y2 = min(w, x2 + margin), min(h, y2 + margin)
            if x1 >= x2 or y1 >= y2:
                return None
            save_image(img[y1:y2, x1:x2], output_path)
            return output_path
        except Exception as e:
            logger.error(f"裁剪失败: {e}")
            return None

    def visualize_bbox(self, image_path: str, blocks: List[Block], output_path: str) -> str:
        img = read_image(image_path)
        vis = img.copy()
        for block in blocks:
            bbox = self.get_bbox_from_block(block)
            if bbox is None:
                continue
            block_type = block.get("type", "unknown")
            color = TYPE_COLORS.get(block_type, (128, 128, 128))
            text_snippet = (block.get("text") or "")[:20]
            draw_bbox(vis, bbox, color=color, thickness=2, label=f"{block_type}:{text_snippet}")
        save_image(vis, output_path)
        return output_path

    # ================================================================
    # 内部实现
    # ================================================================

    def _check_availability(self):
        if not self.enabled:
            logger.info("MinerU 已通过配置禁用")
            self._available = False
            return
        if self.backend != "cli":
            self._available = False
            return
        try:
            result = subprocess.run(
                [self.cli_command, "--version"],
                capture_output=True, text=True, timeout=10,
            )
            logger.info(f"MinerU CLI 可用: {result.stdout.strip()[:100]}")
            self._available = True
        except FileNotFoundError:
            logger.warning(f"MinerU CLI 命令 '{self.cli_command}' 未找到，将使用 Mock 模式")
            self._available = False
        except Exception as e:
            logger.warning(f"MinerU 可用性检查失败: {e}，将使用 Mock 模式")
            self._available = False

    def _parse_cli(self, image_path: str, task_id: str) -> Optional[dict]:
        """CLI 模式：调用 mineru，保存所有输出到 debug。"""
        output_dir = os.path.join(self.mock_json_dir, task_id, "mineru_output")
        ensure_dir(output_dir)

        cmd = [
            self.cli_command,
            "-p", image_path,
            "-o", output_dir,
            "-m", self.parse_method,
            "-l", self.lang,
            "-d", self.device,
        ]
        if self.magic_model:
            cmd.append("--magic_model")

        cmd_str = " ".join(cmd)
        logger.info(f"MinerU CLI: {cmd_str}")

        stdout_text = ""
        stderr_text = ""
        returncode = -1

        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=self.timeout)
            stdout_text = result.stdout or ""
            stderr_text = result.stderr or ""
            returncode = result.returncode
        except subprocess.TimeoutExpired:
            stderr_text = f"超时 ({self.timeout}s)"
            logger.error(stderr_text)
        except Exception as e:
            stderr_text = str(e)
            logger.error(f"MinerU CLI 异常: {e}")

        # 强制保存所有输出到 debug
        if self.debug:
            self.debug.save_text("06_mineru", "mineru_stdout.txt", stdout_text)
            self.debug.save_text("06_mineru", "mineru_stderr.txt", stderr_text)
            self.debug.save_json("06_mineru", "mineru_status.json", {
                "enabled": self.enabled,
                "success": returncode == 0,
                "mode": "cli",
                "returncode": returncode,
                "command": cmd_str,
                "has_stdout": bool(stdout_text.strip()),
                "has_stderr": bool(stderr_text.strip()),
            })

            # 查找并复制 MinerU 输出文件到 debug
            self._collect_mineru_output(output_dir)

        if returncode != 0:
            return self._handle_mock(image_path, f"cli_returned_{returncode}")

        return self._find_and_load_json(output_dir, image_path)

    def _collect_mineru_output(self, output_dir: str):
        """递归搜索 MinerU 的输出（json/md/images），复制到 debug/06_mineru/。"""
        if not self.debug:
            return

        found_any = False
        for root, _, files in os.walk(output_dir):
            for f in files:
                src = os.path.join(root, f)
                ext = f.lower()
                if ext.endswith((".json", ".md", ".png", ".jpg")):
                    if self.debug:
                        self.debug.copy_to_stage("06_mineru", src)
                    found_any = True

        if not found_any:
            logger.warning(f"MinerU 输出目录为空: {output_dir}")

    def _handle_mock(self, image_path: str, reason: str) -> dict:
        """Mock 模式：保存状态 JSON 并返回空结构。"""
        status = {
            "enabled": self.enabled,
            "success": False,
            "mode": "mock",
            "reason": reason,
            "command_available": self._available,
        }

        if self.debug:
            self.debug.save_json("06_mineru", "mineru_status.json", status)
            self.debug.save_text("06_mineru", "mineru_stdout.txt", "")
            self.debug.save_text("06_mineru", "mineru_stderr.txt", f"Mock mode: {reason}")

        logger.warning(f"MinerU Mock 模式: {reason}")

        # 尝试查找已有 JSON
        json_path = os.path.splitext(image_path)[0] + ".json"
        if os.path.exists(json_path):
            data = self.read_json(json_path)
            if data and self.debug:
                self.debug.save_json("06_mineru", "mineru_result.json", data)
            return data or self._empty_result()

        return self._empty_result()

    def _empty_result(self) -> dict:
        return {"pages": [], "pdf_info": [], "para_blocks": [], "discarded_blocks": []}

    def _find_and_load_json(self, output_dir: str, image_path: str) -> Optional[dict]:
        stem = Path(image_path).stem
        candidates = [
            os.path.join(output_dir, f"{stem}.json"),
            os.path.join(output_dir, f"{stem}_layout.json"),
            os.path.join(output_dir, "result.json"),
        ]
        for root, _, files in os.walk(output_dir):
            for f in files:
                if f.endswith(".json"):
                    candidates.append(os.path.join(root, f))

        for c in candidates:
            if os.path.exists(c):
                data = self.read_json(c)
                if data and self.debug:
                    self.debug.save_json("06_mineru", "mineru_result.json", data)
                return data

        logger.warning(f"未在 {output_dir} 中找到 MinerU JSON 输出")
        return None

    def _parse_sdk(self, image_path: str, task_id: str) -> Optional[dict]:
        logger.warning("MinerU SDK 模式尚未实现")
        return self._handle_mock(image_path, "sdk_not_implemented")
