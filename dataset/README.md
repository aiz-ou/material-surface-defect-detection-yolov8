# Dataset / 数据集

**EN** — The dataset (YOLO format, 5 classes) is **not stored in the git history** because it is large (~744 MB, ~19k files). Download `dataset.zip` from the repository's [Releases](../../releases) page and unzip it to `datasets/data/` in the project root.

**中文** — 数据集（YOLO 格式，5 类）体积较大（约 744 MB、近 2 万个文件），不放在 git 历史中。请到本仓库 [Releases](../../releases) 页面下载 `dataset.zip`，解压到项目根目录的 `datasets/data/`。

| Split | Images |
|---|---|
| train | 8463 |
| valid | 834 |
| test | 420 |

Classes / 类别: `Chipping, Dirt, Pitting, Rusting, ThermalCracking` (`nc: 5`)

Layout / 目录结构:
```
datasets/data/
├── data.yaml
├── train/{images,labels}
├── valid/{images,labels}
└── test/{images,labels}
```

`data.yaml` example / 示例:
```yaml
path: ./datasets/data
train: train/images
val: valid/images
test: test/images
nc: 5
names: ['Chipping', 'Dirt', 'Pitting', 'Rusting', 'ThermalCracking']
```

## Source / 来源
Collected from the "brightness" surface-defect dataset shared in <https://github.com/VisionMillionDataStudio/brightness786>. That repository does not contain the images itself; the files here are the copy used in this project (the `.rf.` file names indicate augmented exports). Please check the original provider's terms before reuse.

来自 <https://github.com/VisionMillionDataStudio/brightness786> 分享的 “brightness” 表面缺陷数据集。该仓库本身不含图片，此处为本项目实际使用的副本（文件名含 `.rf.`，说明是带增强的导出版本）。再次使用前请确认原提供方的使用条款。
