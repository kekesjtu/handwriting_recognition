# 手写字符识别系统

本项目从 5x5 教学 demo 改造为可训练、可交互使用的手写识别系统。旧 demo 保留在 `demo/`，主系统使用 PyTorch CNN、28x28 灰度输入和 Tkinter 鼠标手写 UI。

## 功能

- 支持鼠标直接书写并识别。
- UI 可在“大写字母”和“数字”两种模式之间切换。
- 大写字母模型只识别 `A-Z`，训练来源固定为 EMNIST ByClass 大写子集。
- 数字模型识别 `0-9`，训练来源固定为 MNIST。
- UI 可保存个人手写样本到 `data/user_samples/`，训练脚本可混合这些样本继续微调。
- 默认大写字母模型：`models/upperletter_cnn.pt`。
- 默认数字模型：`models/digit_cnn.pt`。

## 项目结构

```text
.
├── app.py                         # UI 启动入口
├── train.py                       # 训练入口
├── models/
│   ├── upperletter_cnn.pt         # 大写字母模型
│   └── digit_cnn.pt               # 数字模型
├── data/
│   └── user_samples/              # UI 保存的个人样本
├── demo/                          # 原教学 demo 与旧权重
├── src/handwriting_recognition/
│   ├── config.py                  # 路径、类别、任务配置
│   ├── strokes.py                 # 笔画坐标清洗、归一化
│   ├── render.py                  # 笔画栅格化为 28x28 张量
│   ├── emnist_data.py             # EMNIST ByClass 大写字母数据集适配
│   ├── mnist_data.py              # MNIST 数字数据集适配
│   ├── user_data.py               # 个人样本数据集
│   ├── model.py                   # CNN 网络结构
│   ├── train.py                   # 训练流程
│   ├── inference.py               # 模型加载和推理 API
│   ├── sample_io.py               # 样本 JSON 读写
│   └── ui.py                      # Tkinter 手写 UI
├── requirements.txt
├── environment.yml
└── REPORT.md
```

## 环境

```powershell
conda activate pytorch_env
```

依赖：

```text
torch>=2.0
torchvision
numpy
pillow
tkinter（Python 标准库组件）
```

## 直接使用 UI

```powershell
python app.py
```

UI 右侧“识别模式”下拉框可选择：

- `大写字母`：加载 `models/upperletter_cnn.pt`，识别 `A-Z`。
- `数字`：加载 `models/digit_cnn.pt`，识别 `0-9`。

数字模式使用更接近 MNIST 的输入留白，避免鼠标写得过满时把 `9` 误判成 `4`。

保存个人样本时，“标签”是只读下拉框，选项会随当前识别模式切换，避免输入非法类别。

## 训练大写字母模型

大写字母任务只允许训练 `A-Z`。EMNIST 路径固定为 ByClass 的大写标签 `10-35`，不提供小写或大小写合并训练入口。

```powershell
python train.py --task letters --epochs 12 --batch-size 256
```

等价地，省略 `--task letters` 也可以：

```powershell
python train.py --epochs 12 --batch-size 256
```

## 训练数字模型

数字识别使用 MNIST：

```powershell
python train.py --task digits --epochs 5 --batch-size 512 --output models/digit_cnn.pt
```

首次运行会自动下载 MNIST 到 `data/mnist/`。离线且本地已有数据时可关闭下载：

```powershell
python train.py --task digits --no-download-mnist --epochs 5 --batch-size 512
```

## 常用参数

```text
--task letters|digits                 训练任务，默认 letters
--classes ABC... 或 012...             指定类别子集；字母任务只接受 A-Z
--image-size 28                       输入分辨率
--download-emnist / --no-download-emnist
--download-mnist / --no-download-mnist
--emnist-limit-per-class 2000         限制每类 EMNIST 大写训练样本数
--mnist-limit-per-class 2000          限制每类 MNIST 训练样本数
--user-data data/user_samples          个人样本目录
--no-user-data                         不读取 UI 保存的个人样本
```

## 保存个人样本并微调

1. 启动 UI：`python app.py`
2. 选择识别模式：`大写字母` 或 `数字`。
3. 书写一个字符。
4. 在“标签”下拉框选择真实标签。
5. 点击“保存样本”，样本会保存到 `data/user_samples/<标签>/*.json`。
6. 重新训练时默认会读取 `data/user_samples/`。

示例：微调数字模型：

```powershell
python train.py --task digits --epochs 5 --user-repeats 30 --output models/digit_cnn.pt
```

示例：微调大写字母模型：

```powershell
python train.py --task letters --epochs 8 --user-repeats 30 --output models/upperletter_cnn.pt
```

## 验证命令

```powershell
python -m compileall .
python train.py --task letters --epochs 1 --batch-size 16 --emnist-limit-per-class 1 --output models/smoke_test.pt --no-user-data
python train.py --task digits --epochs 1 --batch-size 16 --mnist-limit-per-class 1 --output models/smoke_test.pt --no-user-data
```

## 数据说明

- 大写字母任务固定使用 `EMNIST ByClass` 的 `A-Z` 大写样本，原始标签为 `10-35`。
- 数字任务固定使用 `MNIST` 的 `0-9` 手写数字样本。
- EMNIST 原始 IDX 图像高宽轴与常见显示方向不一致，代码默认做高宽转置修正。
- 项目中已删除随机扰动合成笔画数据模块，默认训练均来自标准训练集和可选的用户保存样本。
