# 手写字符识别系统大作业报告

## 1. 项目目标

原项目是 5x5 网格字符识别教学 demo，仅包含少量硬编码样本和简单 BP/MLP 训练脚本。本次改造目标是形成一个可训练、可交互使用的手写识别系统：

- 保留原教学代码到 `demo/`。
- 提供鼠标手写 UI，用户可直接书写并查看识别结果。
- 支持两类任务：大写英文字母 `A-Z` 和数字 `0-9`。
- 大写字母模型只训练和识别大写路径，数字模型使用 MNIST。
- 输入分辨率统一为 28x28，适合个人 PC 训练。
- 删除随机扰动合成笔画训练模块，默认训练均使用标准训练集。

## 2. 系统范围

| 任务     | 类别  | 默认训练数据            | 默认模型                    |
| -------- | ----- | ----------------------- | --------------------------- |
| 大写字母 | `A-Z` | EMNIST ByClass 大写子集 | `models/upperletter_cnn.pt` |
| 数字     | `0-9` | MNIST                   | `models/digit_cnn.pt`       |

UI 通过“识别模式”下拉框切换任务。切换后，系统会加载对应模型，并同步更新保存样本时的标签下拉框。

## 3. 总体架构

推理流程：

```text
鼠标轨迹
  -> strokes.py 坐标清洗与归一化
  -> render.py 栅格化为 28x28 灰度张量
  -> inference.py 按当前模式加载对应 CNN 模型，并使用任务匹配的渲染参数
  -> ui.py 显示 Top-K 识别结果
```

训练流程：

```text
大写字母任务：emnist_data.py + user_data.py
数字任务：mnist_data.py + user_data.py
  -> train.py 训练 HandwritingCNN
  -> models/*.pt 保存类别、参数和训练记录
```

## 4. 数据设计

### 4.1 分辨率

输入分辨率设置为 28x28 灰度图。该分辨率与 MNIST/EMNIST 保持一致，既能表达笔画形态，又能保证个人 PC 上训练速度可接受。

### 4.2 大写字母数据

大写字母识别固定使用 EMNIST ByClass 的大写 A-Z 子集。系统只取 EMNIST ByClass 原始标签 `10-35`，对应 `A-Z`，并映射到模型输出 `0-25`。

训练脚本不提供小写字母或大小写合并训练入口，避免数据分布与“大写字母识别”目标不一致。

### 4.3 数字数据

数字识别使用 MNIST，类别为 `0-9`。`mnist_data.py` 通过 `torchvision.datasets.MNIST` 读取数据，并支持自动下载、限制每类样本数量和类别子集训练。

### 4.4 个人样本

UI 支持保存用户手写笔画为 JSON，路径形如：

```text
data/user_samples/A/A_20260604_153000_000000.json
data/user_samples/7/7_20260604_153000_000000.json
```

训练脚本默认读取这些样本，并按当前任务类别过滤。用户样本不做随机扰动增强，只按原始笔画栅格化。

## 5. 模型结构

两个任务共用 `HandwritingCNN`，但输出类别数量不同：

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

大写字母任务输出 26 类，数字任务输出 10 类。该模型规模适合 28x28 单字符识别。

## 6. 训练方法

训练脚本统一入口为 `train.py`，通过 `--task` 区分任务：

```powershell
python train.py --task letters
python train.py --task digits
```

训练配置：

- 损失函数：交叉熵损失 `CrossEntropyLoss`
- 优化器：`AdamW`
- 默认学习率：`1e-3`
- 设备：`--device auto`，优先使用 CUDA

### 6.1 大写字母模型训练结果

训练命令：

```powershell
python train.py --task letters --epochs 5 --batch-size 512 --output models/upperletter_cnn.pt --no-user-data --no-download-emnist
```

训练日志摘要：

```text
Task: letters
Device: cuda
Data source: emnist
EMNIST split: byclass
EMNIST case: uppercase-only
Train batches: 370, validation batches: 62
Epoch 01/5 train_loss=0.1951 train_acc=0.946 val_loss=0.0914 val_acc=0.973
Epoch 02/5 train_loss=0.0741 train_acc=0.980 val_loss=0.0928 val_acc=0.974
Epoch 03/5 train_loss=0.0645 train_acc=0.982 val_loss=0.0582 val_acc=0.985
Epoch 04/5 train_loss=0.0533 train_acc=0.985 val_loss=0.0622 val_acc=0.983
Epoch 05/5 train_loss=0.0480 train_acc=0.986 val_loss=0.0542 val_acc=0.985
Best validation accuracy: 0.985
```

### 6.2 数字模型训练结果

训练命令：

```powershell
python train.py --task digits --epochs 5 --batch-size 512 --output models/digit_cnn.pt --no-user-data
```

训练日志摘要：

```text
Task: digits
Device: cuda
Data source: mnist
Train batches: 118, validation batches: 20
Epoch 01/5 train_loss=0.1647 train_acc=0.947 val_loss=0.0398 val_acc=0.986
Epoch 02/5 train_loss=0.0376 train_acc=0.988 val_loss=0.0344 val_acc=0.989
Epoch 03/5 train_loss=0.0266 train_acc=0.991 val_loss=0.0276 val_acc=0.991
Epoch 04/5 train_loss=0.0193 train_acc=0.994 val_loss=0.0389 val_acc=0.988
Epoch 05/5 train_loss=0.0156 train_acc=0.995 val_loss=0.0302 val_acc=0.990
Best validation accuracy: 0.991
```

## 7. UI 设计

UI 使用 Tkinter 实现，入口为 `app.py`。界面包含：

- 左侧黑色画布：鼠标按下、拖动、松开形成笔画。
- 右侧识别模式下拉框：选择“大写字母”或“数字”。
- 预测面板：显示最高预测字符、置信度和 Top-K 概率。
- 标签下拉框：保存样本时选择真实标签，选项随识别模式变化，避免手动输入非法类别。
- 保存样本按钮：把当前笔画保存为 JSON，供后续微调。

UI 不截屏画布，而是记录鼠标轨迹并复用训练时的笔画栅格化逻辑，保证训练和推理预处理一致。

![alt text](./picture/ui.png)

## 8. 文件与函数划分

| 文件             | 作用                                     |
| ---------------- | ---------------------------------------- |
| `config.py`      | 集中管理路径、类别、任务和模型默认配置   |
| `strokes.py`     | 坐标清洗、裁剪、归一化、点采样简化       |
| `render.py`      | 将矢量笔画转换为 28x28 灰度张量          |
| `emnist_data.py` | 读取 EMNIST ByClass 并映射大写字母标签   |
| `mnist_data.py`  | 读取 MNIST 并映射数字标签                |
| `user_data.py`   | 读取 UI 保存的 JSON 样本作为训练数据     |
| `model.py`       | CNN 网络结构和参数统计                   |
| `train.py`       | 参数解析、数据构建、训练、验证、保存权重 |
| `inference.py`   | 加载模型并提供张量/笔画预测接口          |
| `sample_io.py`   | 个人样本 JSON 读写                       |
| `ui.py`          | Tkinter 桌面交互界面                     |

## 9. 项目中遇到的问题

### 9.1 数字 9 误判

在数字识别功能测试中，发现 UI 中手写右侧长直下伸的 `9` 时，模型会以很高置信度误判为 `4`。这个问题不能直接归因于模型没有学习数字 `9`，因为在 MNIST 测试集上逐类统计后，数字 `9` 的准确率约为 98.5%，整体训练效果是正常的。

进一步排查时，将同类鼠标笔画复现并分别送入模型和渲染流程。结果显示，旧版 UI 的笔画归一化会把用户书写内容铺得过满，字符边界贴近 28x28 图像边缘；而 MNIST 原始样本通常在数字周围保留明显黑色背景。对于带长竖尾的 `9`，这种过满的栅格化结果会削弱上方闭环特征，并突出右侧竖线结构，模型容易把它解释为 `4`。

因此该问题的根因是推理阶段输入分布和 MNIST 训练分布不一致，而不是 CNN 网络结构或训练集标签错误。修复策略是在数字模式中单独设置更接近 MNIST 的渲染参数：增大归一化留白，并微调笔画粗细；大写字母模式仍保留原来的渲染参数。修复后，同一类 `9` 的回归测试结果恢复为 `9`，且 `4` 的概率显著降低。

该问题说明，手写识别系统不能只关注模型验证集准确率，还必须保证 UI 采集、笔画栅格化、训练样本三者的数据分布尽量一致。对于鼠标手写输入，预处理参数会直接影响模型实际使用效果。

### 9.2 大写字母识别有误

大写字母识别初期也出现过明显误判。排查后发现，主要原因是 EMNIST 数据集图片方向没有处理正确。EMNIST 的 IDX 图像在存储时存在坐标轴转置问题，如果直接按普通 MNIST 图像读取，字母会呈现旋转或镜像后的形态。模型虽然仍能在这种错误方向的数据上收敛，但 UI 中用户书写的是正常方向字母，训练分布和推理分布不一致，最终表现为实际识别效果异常。

为确认正确方向，项目中生成了 EMNIST 方向调试图，对同一批样本分别展示不同旋转、转置处理后的视觉效果：

![alt text](./picture/emnist_orientation_all_debug.png)

通过对比可以看到，只有进行坐标轴转置后的样本符合正常手写字母阅读方向。因此在 `emnist_data.py` 中加入 EMNIST 专用 transform：先使用 `ToTensor()` 转为张量，再对图像执行高宽轴转置。这样训练集中的字母方向与 UI 鼠标手写方向保持一致。

修复后，大写字母训练固定使用 EMNIST ByClass 中的大写标签 `10-35`，并在数据读取阶段完成方向修正和标签映射。训练脚本不再提供小写或大小写合并训练入口，避免再次引入与“大写字母识别”目标不一致的数据分布。最终重新训练得到的大写字母模型验证准确率约为 98.5%，实际 UI 识别方向也与用户书写方向一致。

这个问题的经验是：公开数据集并不总能直接以默认读取方式用于实际项目。对于图像识别任务，除了标签类别正确，还必须检查样本可视化结果，确认图像方向、灰度含义、尺寸归一化方式与实际输入完全一致。
