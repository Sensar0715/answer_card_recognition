"""Streamlit Web 界面 — 语法制导自动定位。"""

import os
import sys
import json
import yaml
from pathlib import Path
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core.pipeline import process_answer_sheet
from utils.file_utils import ensure_dir

st.set_page_config(
    page_title="答题卡识别系统",
    page_icon="\U0001F4DD",
    layout="wide",
)


def load_config() -> dict:
    config_path = Path(__file__).parent / "config.yaml"
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


config = load_config()

# 防御旧缓存
config.setdefault("template", {"auto_template_dir": "./templates/auto_generated"})
config.setdefault("debug", {"enabled": True, "log_level": "DEBUG"})
config.setdefault("paths", {"upload_dir": "./temp/uploads", "output_dir": "./output", "debug_dir": "./debug"})
config.setdefault("ocr", {"engine": "paddleocr", "lang": "ch", "use_gpu": False, "use_textline_orientation": True})
config.setdefault("fields", {})
config.setdefault("omr", {"mark_threshold": 0.18, "gap_threshold": 0.08, "weak_threshold": 0.10, "black_v_threshold": 90})
config.setdefault("general", {"default_dpi": 200})

# ----------------------------------------------------------------
# 侧边栏
# ----------------------------------------------------------------
st.sidebar.title("\U0001F4DD 答题卡识别")
st.sidebar.markdown("---")

uploaded_file = st.sidebar.file_uploader(
    "上传答题卡",
    type=["jpg", "jpeg", "png", "bmp", "tiff", "tif", "pdf"],
)

debug_mode = st.sidebar.checkbox("Debug 模式", value=True)
st.sidebar.caption("语法制导自动定位 · 支持多题型")
st.sidebar.caption("选择 · 填空 · 解答 · 作文格")

# ----------------------------------------------------------------
# 主页面
# ----------------------------------------------------------------
st.title("\U0001F4DD 答题卡识别与自动阅卷系统")
st.markdown("语法制导自动定位 · 不依赖固定坐标 · 支持多题型混排")

if uploaded_file is None:
    st.info("\U0001F449 上传答题卡图片或 PDF")
    st.markdown("""
    ### 系统能力

    | 特性 | 说明 |
    |------|------|
    | 自动定位 | 粉/黑/线层检测 → 候选区域 |
    | 语法识别 | 7 种题型语法规则自动匹配 |
    | 题型支持 | 学生信息、选择题、填空题、解答题、作文格 |
    | 动态模板 | 从布局图自动生成可复用模板 |
    | 不依赖坐标 | 无需手写模板坐标 |

    ### 处理流程
    1. 文档归一化（四角定位 + 透视矫正）
    2. 候选区域检测（粉色/黑色/线条层）
    3. 区域特征提取（视觉 + OCR + 结构）
    4. 语法 Token 化（10 种 Token 类型）
    5. 语法匹配（7 种 Grammar Rule）
    6. 区域分类（学生信息/选择/填空/解答/作文格）
    7. 题型解析器（OMR / 切割 / 网格分析）
    8. 布局图 + 动态模板生成
    9. CSV + Excel 导出

    ### Debug 输出
    `debug/{task_id}/` 目录保存：
    - `normalized_pages/` — 归一化图片
    - `masks/` — 粉/黑/线图层
    - `candidate_regions.json` — 候选区域
    - `region_features.json` — 区域特征
    - `grammar_tokens.json` — 语法 Token
    - `grammar_matches.json` — 语法匹配结果
    - `classified_regions.json` — 区域分类结果
    - `layout_graph.json` — 页面布局图
    - `auto_template.yaml` — 自动生成的模板
    - `overlays/` — 各阶段可视化图层
    - `cropped/` — 裁剪图
    - `result.csv` / `result.xlsx` — 结果
    """)
else:
    st.success(f"已上传: {uploaded_file.name}")

    if uploaded_file.name.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
        st.image(uploaded_file, caption="原图预览", use_container_width=True)

    upload_dir = config["paths"].get("upload_dir", "./temp/uploads")
    ensure_dir(upload_dir)
    file_path = os.path.join(upload_dir, uploaded_file.name)
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    if st.button("\U0001F680 开始识别", type="primary", use_container_width=True):
        config["debug"]["enabled"] = debug_mode

        with st.spinner("处理中...语法制导自动定位"):
            try:
                results = process_answer_sheet(
                    input_path=file_path,
                    config=config,
                )
                st.session_state["results"] = results
            except Exception as e:
                st.error(f"处理失败: {e}")
                st.exception(e)

    # ----------------------------------------------------------------
    # 展示结果
    # ----------------------------------------------------------------
    if "results" in st.session_state:
        results = st.session_state["results"]

        if not results:
            st.warning("无结果")
        else:
            for page_idx, sheet in enumerate(results):
                st.markdown("---")
                st.header(f"\U0001F4CB 第 {page_idx + 1} 页识别结果")

                # 学生信息表格
                st.subheader("学生信息")
                info_data = {
                    "字段": ["班级", "姓名", "考场号", "座位号", "准考证号"],
                    "值": [
                        sheet.class_name.value if sheet.class_name else "",
                        sheet.name.value if sheet.name else "",
                        sheet.exam_room.value if sheet.exam_room else "",
                        sheet.seat_no.value if sheet.seat_no else "",
                        sheet.admission_number.value if sheet.admission_number else "",
                    ],
                    "置信度": [
                        f"{sheet.class_name.confidence:.2f}" if sheet.class_name else "",
                        f"{sheet.name.confidence:.2f}" if sheet.name else "",
                        f"{sheet.exam_room.confidence:.2f}" if sheet.exam_room else "",
                        f"{sheet.seat_no.confidence:.2f}" if sheet.seat_no else "",
                        f"{sheet.admission_number.confidence:.2f}" if sheet.admission_number else "",
                    ],
                }
                st.dataframe(info_data, use_container_width=True, hide_index=True)

                # 选择题结果
                if sheet.choice_details:
                    st.subheader("选择题答案")
                    status_icons = {
                        "正常": "✅ 正常",
                        "空答": "⬜ 空答",
                        "多填": "\U0001F537 多填",
                        "疑似": "⚠️ 疑似",
                        "疑似填涂过浅": "\U0001F536 填涂过浅",
                    }
                    choice_data = []
                    for qd in sheet.choice_details:
                        qn = qd.get("question_number", "?")
                        answer = qd.get("answer", "")
                        status = qd.get("status", "未知")
                        scores = qd.get("scores", {})
                        scores_str = " | ".join(f"{k}:{v:.3f}" for k, v in scores.items())
                        confidence = qd.get("confidence", 0)

                        choice_data.append({
                            "题号": qn,
                            "答案": answer or "—",
                            "状态": status_icons.get(status, status),
                            "置信度": f"{confidence:.4f}",
                            "选项分数": scores_str,
                        })

                    st.dataframe(choice_data, use_container_width=True, hide_index=True)

                    # 异常题目
                    abnormal = sheet.get_abnormal_questions()
                    if abnormal:
                        st.warning(f"⚠️ 异常题目: {', '.join(f'Q{q}' for q in abnormal)}")

                # 识别状态
                if sheet.parse_success and not sheet.error_messages:
                    st.success("✅ 识别状态: 成功")
                else:
                    err = '; '.join(sheet.error_messages) if sheet.error_messages else '失败'
                    st.error(f"❌ 识别状态: {err}")

            # ----------------------------------------------------------------
            # Debug 图片
            # ----------------------------------------------------------------
            if debug_mode:
                st.markdown("---")
                st.subheader("\U0001F50D Debug 输出")

                task_id = results[0].task_id if results else ""
                debug_base = Path(config["paths"]["debug_dir"]) / task_id

                if debug_base.exists():
                    # 归一化 & overlays
                    col_pairs = [
                        ("normalized_pages/page_1.png", "归一化图片"),
                        ("overlays/candidate_regions_overlay_1.png", "候选区域"),
                        ("overlays/classified_regions_overlay_1.png", "分类区域"),
                        ("overlays/choice_parse_overlay.png", "选择题 OMR"),
                        ("overlays/fill_blank_overlay.png", "填空题"),
                        ("overlays/subjective_overlay.png", "解答题"),
                        ("overlays/composition_grid_overlay.png", "作文格"),
                    ]

                    cols = st.columns(2)
                    col_idx = 0
                    for fname, title in col_pairs:
                        fp = debug_base / fname
                        if fp.exists():
                            with cols[col_idx % 2]:
                                st.image(str(fp), caption=title, use_container_width=True)
                            col_idx += 1

                    # JSON 文件
                    json_files = [
                        "candidate_regions.json", "grammar_matches.json",
                        "classified_regions.json", "layout_graph.json",
                    ]
                    for jf in json_files:
                        fp = debug_base / jf
                        if fp.exists():
                            with open(fp, "r", encoding="utf-8") as f:
                                data = json.load(f)
                            with st.expander(jf):
                                st.json(data)

                    st.caption(f"Debug 目录: `{debug_base}`")

            # ----------------------------------------------------------------
            # 下载
            # ----------------------------------------------------------------
            st.markdown("---")
            task_id = results[0].task_id if results else ""
            output_dir = config["paths"].get("output_dir", "./output")

            for fname, label in [
                (f"{task_id}_result.csv", "\U0001F4E5 下载 CSV"),
                (f"{task_id}_result.xlsx", "\U0001F4E5 下载 Excel"),
            ]:
                fp = Path(output_dir) / fname
                if fp.exists():
                    with open(fp, "rb") as f:
                        st.download_button(label, f.read(), file_name=fname,
                                           use_container_width=True)
