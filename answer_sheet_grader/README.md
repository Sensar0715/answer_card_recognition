# 答题卡识别系统 — 固定模板模式

2025 上海数学答题卡第 1 页自动识别。基于模板固定坐标 OCR + OMR。

## 功能

- 上传图片/PDF → 自动识别
- 仅处理第 1 页
- 识别字段：班级、姓名、座位号、准考证号（逐格 OCR）
- 选择题：Q13, Q14, Q15, Q16（单选题）
- 导出 CSV + Excel
- Debug 图片保存（方便微调坐标）

## 安装

```bash
pip install -r requirements.txt

# 可选：安装 PaddleOCR
pip install paddlepaddle paddleocr

# Windows 用户 PDF 支持需安装 poppler
# https://github.com/oschwartz10612/poppler-windows/releases/
```

## 运行

### Streamlit

```bash
streamlit run app.py
```

### 命令行

```bash
python main.py --input ./test.jpg
python main.py --input ./test.pdf --template shanghai_math_2025_page1
```

## 微调坐标

1. 上传你的答题卡运行一次
2. 查看 `debug/{task_id}/03_choice_overlay.png`
3. 观察选项框是否对准实际选项
4. 修改 `templates/shanghai_math_2025_page1.yaml` 中的坐标
5. 重新运行验证

## Debug 输出结构

```
debug/{task_id}/
├── 01_normalized.png           # 归一化到 1500x1049 的图片
├── 02_student_info_overlay.png # 学生信息区域标注
├── 03_choice_overlay.png       # 选项框标注（用于微调坐标）
├── 04_choice_area.png          # 选择题区域裁剪
├── 05_omr_scores.json          # 每选项 black_score
├── 06_result.csv               # 结果 CSV
├── 07_result.xlsx              # 结果 Excel
└── logs/run.log                # 运行日志
```

## 新增模板

在 `templates/` 目录创建 `.yaml` 文件，参考 `shanghai_math_2025_page1.yaml` 格式。
