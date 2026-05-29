# 手写字符识别系统大作业报告

## 1. 项目目标

原项目是 5x5 网格字符识别教学 demo，仅包含少量硬编码样本和简单 BP/MLP 训练脚本。改造目标是形成一个可运行、可训练、可交互使用的手写字符识别系统：

- 保留原教学代码到 `demo/`，避免混入主工程。
- 提供鼠标手写 UI，用户可直接书写并查看识别结果。
- 将分辨率从 5x5 提升到 28x28，使输入更接近常见手写识别任务，同时仍适合个人 PC 训练。
- 代码按数据、模型、训练、推理、UI 分层，便于阅读和维护。
- 交付 README 和报告，说明使用方法、设计思路和实验结果。

## 2. 系统范围

当前系统识别 A-Z 大写英文字母。正式训练默认使用 EMNIST ByClass 中的大写 A-Z 子集，并混合少量本地矢量笔画合成数据来补强鼠标 UI 书写场景。个人在 UI 中保存的手写样本也可叠加到训练集。

合成数据方案的优点是环境轻、可复现、训练快；EMNIST 方案更接近真实手写分布，适合作为正式模型训练来源。

## 3. 总体架构

系统采用分层结构：

```text
鼠标轨迹
  -> strokes.py 坐标清洗与归一化
  -> render.py 栅格化为 28x28 灰度张量
  -> inference.py 加载 CNN 并输出概率
  -> ui.py 显示 Top-K 识别结果
```

训练流程：

```text
synthetic_data.py 生成 A-Z 合成样本
  或 emnist_data.py 读取 EMNIST Letters
  + user_data.py 读取个人样本
  -> train.py 训练 HandwritingCNN
  -> models/handwriting_cnn.pt 保存类别、参数和训练记录
```

## 4. 数据设计

### 4.1 分辨率

输入分辨率设置为 28x28 灰度图。相比原 demo 的 5x5，28x28 能表达笔画粗细、曲线、倾斜和局部变形；相比更高分辨率，28x28 的计算量小，适合课堂作业和个人 PC 训练。

### 4.2 合成数据

`synthetic_data.py` 为每个大写字母定义若干归一化矢量笔画，例如直线、三次贝塞尔曲线和椭圆弧。每次取样时会进行：

- 轻微旋转、缩放、剪切；
- 控制点抖动；
- 随机笔画粗细；
- 轻微噪声和少量像素丢失；
- 居中和保持宽高比的归一化。

这种做法使训练集不需要外部文件，同时让模型见到多种近似手写形态。

### 4.3 EMNIST 数据

`emnist_data.py` 接入 `torchvision.datasets.EMNIST`。需要注意：`letters` split 是大小写合并的 26 类，标签原始范围为 1-26，不适合纯大写识别。当前默认使用 `byclass` split，并通过 `--emnist-case uppercase` 只取标签 10-35 的 A-Z 大写样本，映射为模型需要的 0-25。

EMNIST 原始 IDX 图像的高宽轴与常见显示方向不同，系统默认在 `ToTensor()` 后执行高宽转置，使训练图像方向与鼠标 UI 输入保持一致。训练参数中可通过 `--no-emnist-orientation-fix` 关闭该处理。

### 4.4 个人样本

UI 支持把用户书写的原始笔画保存为 JSON，路径形如：

```text
data/user_samples/A/A_20260529_184500_000000.json
```

训练脚本默认读取这些样本，并通过 `--user-repeats` 重复增强。该功能用于让模型适配用户自己的书写习惯。

## 5. 模型结构

模型文件为 `src/handwriting_recognition/model.py`，核心网络为 `HandwritingCNN`：

```text
Input: 1 x 28 x 28
Conv(1->32) + BN + ReLU
Conv(32->32) + ReLU + MaxPool
Conv(32->64) + BN + ReLU
Conv(64->64) + ReLU + MaxPool
Conv(64->96) + BN + ReLU
Flatten
Dropout + Linear(96*7*7 -> 256) + ReLU
Dropout + Linear(256 -> num_classes)
```

训练参数量约 133 万。该规模对 28x28 字符识别足够，同时不会对个人 PC 造成过高负担。

## 6. 训练方法

训练脚本使用：

- 损失函数：交叉熵损失 `CrossEntropyLoss`
- 优化器：`AdamW`
- 默认学习率：`1e-3`
- 默认类别：A-Z 26 类
- 默认数据：EMNIST ByClass 大写子集 + 鼠标笔画风格合成样本

本次交付模型的训练命令：

```powershell
C:\Users\mydearlong\.conda\envs\pytorch_env\python.exe train.py --epochs 5 --batch-size 512 --samples-per-class 250 --output models\handwriting_cnn.pt --no-user-data --no-download-emnist
```

训练设备识别为 CUDA。训练日志摘要：

```text
Device: cuda
Data source: mixed
EMNIST split: byclass
EMNIST case: uppercase
Train batches: 382, validation batches: 62
Parameters: 1,331,930
Epoch 01/5 train_loss=0.1941 train_acc=0.946 val_loss=0.0879 val_acc=0.976
Epoch 02/5 train_loss=0.0719 train_acc=0.981 val_loss=0.0702 val_acc=0.979
Epoch 03/5 train_loss=0.0600 train_acc=0.984 val_loss=0.0638 val_acc=0.983
Epoch 04/5 train_loss=0.0512 train_acc=0.986 val_loss=0.0588 val_acc=0.984
Epoch 05/5 train_loss=0.0470 train_acc=0.987 val_loss=0.0523 val_acc=0.985
Best validation accuracy: 0.985
```

EMNIST 训练会使用官方 train/test 划分，验证结果比合成验证集更能反映真实手写字母泛化能力。用户自己的鼠标书写仍可能与 EMNIST 分布不同，因此建议继续通过 UI 保存个人样本后微调。

## 7. UI 设计

UI 使用 Python 标准库 Tkinter 实现，入口为 `app.py`。界面分为两部分：

- 左侧黑色画布：鼠标按下、拖动、松开形成笔画。
- 右侧预测面板：显示最高预测字符、置信度、Top-K 概率，并提供清空和保存样本功能；样本标签通过只读下拉框选择，避免随意输入非法类别。

UI 不直接截屏画布，而是记录鼠标轨迹并复用训练时的笔画栅格化逻辑。这保证训练和推理的数据预处理一致。

## 8. 文件与函数划分

主要模块职责如下：

| 文件 | 作用 |
| --- | --- |
| `config.py` | 集中管理项目路径、类别、分辨率 |
| `strokes.py` | 坐标清洗、裁剪、归一化、点采样简化 |
| `render.py` | 将矢量笔画转换为 28x28 灰度张量 |
| `synthetic_data.py` | 定义 A-Z 模板和合成数据集 |
| `emnist_data.py` | 读取 EMNIST Letters 并映射标签 |
| `user_data.py` | 读取 UI 保存的 JSON 样本作为训练数据 |
| `model.py` | CNN 网络结构和参数统计 |
| `train.py` | 参数解析、DataLoader、训练、验证、保存权重 |
| `inference.py` | 加载模型并提供张量/笔画预测接口 |
| `sample_io.py` | 个人样本 JSON 读写 |
| `ui.py` | Tkinter 桌面交互界面 |

## 9. 测试与验证

已执行的验证：

- `python -m compileall .`：所有 Python 文件语法检查通过。
- `pytorch_env` 小样本训练冒烟测试通过。
- 默认模型训练完成并保存到 `models/handwriting_cnn.pt`。
- 使用默认模型对合成 `A` 样本推理，Top-1 输出为 `A`。
- `handwriting_recognition.ui` 模块可在 `pytorch_env` 中正常导入。

推理验证输出示例：

```text
[{'label': 'A', 'probability': 0.9999995}, {'label': 'R', ...}, {'label': 'X', ...}]
```

## 10. 局限与改进方向

当前系统的主要局限：

- 默认模型需要 EMNIST 数据，首次训练需要下载或提前放置数据集。
- 识别范围是大写英文字母，不包含数字、中文或大小写混合。
- 相似字符如 `O/Q`、`I/L`、`S/5` 在真实手写中仍可能混淆。

可继续改进：

- 增加数字 0-9 或中文字符模板与类别配置。
- 收集更多真实个人样本，使用 `--user-data` 进行微调。
- 加入独立真实测试集，评估真实手写准确率。
- 增加模型导出、混淆矩阵和训练曲线可视化。
