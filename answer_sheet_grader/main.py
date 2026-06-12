"""命令行入口。

用法:
    python main.py --input ./test.jpg
    python main.py --input ./test.pdf --template shanghai_math_2025_page1
"""

import os
import sys
import argparse
import yaml
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core.pipeline import process_answer_sheet
from utils.file_utils import ensure_dir


def load_config(config_path: str = None) -> dict:
    if config_path is None:
        config_path = Path(__file__).parent / "config.yaml"
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(description="答题卡识别系统（模板模式）")
    parser.add_argument("--input", "-i", required=True, help="输入图片或 PDF")
    parser.add_argument("--output", "-o", default="./output/", help="输出目录")
    parser.add_argument("--template", "-t", default=None, help="模板 ID")
    parser.add_argument("--debug", "-d", action="store_true", help="Debug 模式")
    args = parser.parse_args()

    config = load_config()
    if args.debug:
        config["debug"]["enabled"] = True
    if args.template:
        config["template"]["template_name"] = args.template

    ensure_dir(args.output)
    config["paths"]["output_dir"] = args.output

    print(f"输入: {args.input}")
    print(f"模板: {config['template']['template_name']}")

    results = process_answer_sheet(input_path=args.input, config=config)

    for s in results:
        print(f"\n{'='*40}")
        print(f"文件: {s.file_name}")
        print(f"模板: {s.template_id}")
        print(f"班级: {s.class_name.value if s.class_name else '?'}")
        print(f"姓名: {s.name.value if s.name else '?'}")
        print(f"座位号: {s.seat_no.value if s.seat_no else '?'}")
        print(f"准考证号: {s.admission_number.value if s.admission_number else '?'}")
        print(f"选择题:")
        for q in [13, 14, 15, 16]:
            a = s.choice_answers.get(q, "")
            detail = next((d for d in s.choice_details if d["question_number"] == q), {})
            status = detail.get("status", "未知")
            status_icon = {"正常": "✅", "空答": "⬜", "多填": "🔷", "疑似": "⚠️", "疑似填涂过浅": "🔶"}.get(status, "❓")
            print(f"  Q{q}: {a or '(空)'} {status_icon} {status}")
        if s.error_messages:
            print(f"错误: {s.error_messages}")

    print(f"\n输出目录: {args.output}")
    print(f"Debug 目录: {config['paths']['debug_dir']}")


if __name__ == "__main__":
    main()
