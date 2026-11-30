# Material Surface Defect Detection System (YOLOv8) / 材料表面力学缺陷视觉检测系统

[English](#english) | [中文](#中文)

## English

A surface-defect detection system built on YOLOv8, with a Streamlit web UI for image / video / camera detection and a mechanics-oriented risk assessment of detected defects. Three YOLOv8 variants with attention / lightweight modules were trained and compared against the baseline.

**Defect classes (5):** Chipping, Dirt, Pitting, Rusting, ThermalCracking.

### Repository layout
```
app/          Streamlit application (web.py is the entry point), risk model, logging, installer
ultralytics/  YOLOv8 code base with extra modules (AFPN, Faster-Block, EMA, SCConv, ...)
results/      Training outputs of the 4 models (curves, confusion matrices, results.csv, args.yaml, best.pt)
dataset/      How to get the dataset (hosted in Releases, not in git history)
docs/         Original code notes (Chinese)
```

### Results (validation set, epoch 200, imgsz 640)
| Model | Precision | Recall | mAP@50 | mAP@50-95 |
|---|---|---|---|---|
| YOLOv8s (baseline) | 0.751 | 0.620 | **0.669** | **0.449** |
| YOLOv8-AFPN-P345 | 0.454 | 0.419 | 0.397 | 0.189 |
| YOLOv8-C2f-Faster-EMA | 0.425 | 0.330 | 0.322 | 0.141 |
| YOLOv8-C2f-SCConv | 0.353 | 0.309 | 0.270 | 0.109 |

Values come from the last row of each `results/<model>/results.csv`. In these runs the baseline is clearly the best; the modified variants did not converge as well within 200 epochs. Details and curves are in `results/`.

### Quick start
```bash
pip install -r requirements.txt          # torch 1.13.1 is pinned
# 1) put weights where the app expects them
mkdir -p app/runs/detect/yolov8/weights app/weights
cp results/yolov8/weights/best.pt app/runs/detect/yolov8/weights/best.pt
# also download yolov8n.pt (official Ultralytics release) into app/weights/
cd app && streamlit run web.py
```
Training: download the dataset (see [dataset/README.md](dataset/README.md)), then adjust and run `app/train.py`.

### Known gaps
- The model config files of the three modified variants (`yolov8-AFPN-P345.yaml`, `yolov8-C2f-Faster.yaml`, `yolov8-C2f-SCcConv.yaml`) were not part of the original source folder, and `ultralytics/cfg/models/v8/` is empty. The module implementations are in `ultralytics/nn/`; the exact settings used are recorded in each `results/<model>/args.yaml`.
- `app/` expects the layout used by the original build (`weights/`, `tempDir/`, `icon/`); paths may need adjusting.

### Credits
Built on [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) (AGPL-3.0). Dataset: see `dataset/README.md`.

---

## 中文

基于 YOLOv8 的材料表面缺陷检测系统：提供 Streamlit 网页界面（图片 / 视频 / 摄像头检测），并对检测到的缺陷做力学危险度评估。训练并对比了三种加入注意力 / 轻量化模块的 YOLOv8 改进模型与基线模型。

**缺陷类别（5 类）：** Chipping（剥落）、Dirt（污垢）、Pitting（凹坑）、Rusting（锈蚀）、ThermalCracking（热裂纹）。

### 目录结构
```
app/          Streamlit 应用（入口 web.py）、风险模型、日志、安装脚本
ultralytics/  YOLOv8 代码及扩展模块（AFPN、Faster-Block、EMA、SCConv 等）
results/      4 个模型的训练结果（曲线、混淆矩阵、results.csv、args.yaml、best.pt）
dataset/      数据集获取说明（数据放在 Releases，不在 git 历史中）
docs/         原始代码说明（中文）
```

### 结果（验证集，第 200 轮，imgsz 640）
见上方英文部分的表格，数据取自各模型 `results.csv` 的最后一行。本次训练中基线 YOLOv8s 明显最好，三个改进模型在 200 轮内收敛较差。

### 快速开始
```bash
pip install -r requirements.txt          # 固定 torch 1.13.1
mkdir -p app/runs/detect/yolov8/weights app/weights
cp results/yolov8/weights/best.pt app/runs/detect/yolov8/weights/best.pt
# 另需从 Ultralytics 官方下载 yolov8n.pt 放入 app/weights/
cd app && streamlit run web.py
```
训练：先按 [dataset/README.md](dataset/README.md) 下载数据集，再修改并运行 `app/train.py`。

### 已知缺口
- 三个改进模型的配置文件（`yolov8-AFPN-P345.yaml`、`yolov8-C2f-Faster.yaml`、`yolov8-C2f-SCcConv.yaml`）不在原始源码文件夹中，`ultralytics/cfg/models/v8/` 为空。模块实现在 `ultralytics/nn/`，训练所用参数记录在各 `results/<model>/args.yaml`。
- `app/` 依赖原构建时的目录布局（`weights/`、`tempDir/`、`icon/`），路径可能需要调整。

### 致谢
基于 [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)（AGPL-3.0）。数据集见 `dataset/README.md`。
