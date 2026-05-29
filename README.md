# 手写字符识别系统

本项目已从 5x5 教学 demo 改造为可训练、可交互使用的手写大写英文字母识别系统。旧 demo 已移动到 `demo/`，主系统使用 PyTorch CNN、28x28 灰度输入和 Tkinter 鼠标手写 UI。

## 功能

- 支持鼠标直接书写并实时识别 A-Z 大写字母。
- 默认训练使用 EMNIST ByClass 的大写 A-Z 子集，并混合少量鼠标笔画风格合成样本。
- EMNIST 是默认训练的必选数据源，合成数据用于补强 UI 鼠标书写场景。
- 分辨率为 28x28，适合个人 PC 训练。
- UI 可保存个人手写样本到 `data/user_samples/`，训练脚本可混合这些样本继续微调。
- 默认模型已训练并保存到 `models/handwriting_cnn.pt`。

## 项目结构

```text
.
├── app.py                         # UI 启动入口
├── train.py                       # 训练入口
├── models/
│   └── handwriting_cnn.pt         # 默认训练好的模型
├── data/
│   └── user_samples/              # UI 保存的个人样本
├── demo/                          # 原教学 demo 与旧权重
├── src/handwriting_recognition/
│   ├── config.py                  # 路径、类别、分辨率配置
│   ├── strokes.py                 # 笔画坐标清洗、归一化
│   ├── render.py                  # 笔画栅格化为 28x28 张量
│   ├── synthetic_data.py          # A-Z 矢量模板与合成数据集
│   ├── emnist_data.py             # EMNIST ByClass/Letters 数据集适配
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

按要求使用 `pytorch_env`：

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

训练默认会启用 EMNIST，因此需要 `torchvision`、`numpy`、`pillow`。UI 推理只依赖 PyTorch + Tkinter。

## 直接使用 UI

已提供默认模型，可直接启动：

```powershell
conda activate pytorch_env
python app.py
```

在左侧画布书写一个大写英文字母，松开鼠标后会自动识别；右侧显示最高预测和 Top-K 概率。

## 重新训练

默认训练命令已经使用 EMNIST ByClass 大写子集 + 合成样本，并会在缺少 EMNIST 数据时自动下载：

```powershell
python train.py --epochs 12 --batch-size 256 --samples-per-class 250 --output models/handwriting_cnn.pt
```

等价的显式写法：

```powershell
python train.py --data-source mixed --download-emnist --epochs 12 --batch-size 256 --samples-per-class 250 --output models/handwriting_cnn.pt
```

如果处于离线环境且本地已有 `data/emnist/`，可以关闭自动下载：

```powershell
python train.py --no-download-emnist --epochs 12 --batch-size 256
```

只用 EMNIST 训练：

```powershell
python train.py --data-source emnist --epochs 12 --batch-size 256
```

如果想做大小写不区分的 A-Z 识别，可以显式使用大小写合并的 `letters` split：

```powershell
python train.py --data-source emnist --emnist-split letters --emnist-case merged --epochs 12 --batch-size 256
```

显式使用合成数据调试：

```powershell
python train.py --data-source synthetic --epochs 1 --samples-per-class 20
```

CPU 也可训练，但会更慢：

```powershell
python train.py --device cpu --epochs 8 --batch-size 128
```

常用参数：

```text
--classes ABCDEFGHIJKLMNOPQRSTUVWXYZ  训练类别
--image-size 28                       输入分辨率
--data-source mixed|emnist|synthetic  数据来源，默认 mixed
--download-emnist / --no-download-emnist  是否自动下载 EMNIST，默认开启
--emnist-root data/emnist             EMNIST 数据目录
--emnist-split byclass|letters        默认 byclass
--emnist-case uppercase|lowercase|merged  默认 uppercase
--emnist-limit-per-class 2000         限制每类训练样本数，便于快速实验
--samples-per-class 250               每类合成样本数，仅 synthetic/mixed 使用
--epochs 10                           训练轮数
--user-data data/user_samples          个人样本目录
--no-user-data                         不读取 UI 保存的个人样本
```

## 保存个人样本并微调

1. 启动 UI：`python app.py`
2. 书写字符。
3. 在右侧“标签”下拉框选择真实大写字母，例如 `A`。
4. 点击“保存样本”，文件会保存到 `data/user_samples/A/*.json`。
5. 重新训练时默认会读取 `data/user_samples/` 并重复增强这些样本：

```powershell
python train.py --epochs 8 --user-repeats 30 --output models/handwriting_cnn.pt
```

个人样本越多，模型越贴合自己的书写习惯。建议每个常见混淆字符至少保存 10-20 个样本。

## 验证命令

```powershell
python -m compileall .
E:\anaconda\Scripts\conda.exe run -n pytorch_env python train.py --epochs 1 --batch-size 16 --emnist-limit-per-class 1 --samples-per-class 1 --output models/smoke_test.pt --no-user-data
E:\anaconda\Scripts\conda.exe run -n pytorch_env python -c "import sys, random; sys.path.insert(0, 'src'); from handwriting_recognition.inference import Recognizer; from handwriting_recognition.synthetic_data import make_synthetic_image; rec=Recognizer('models/handwriting_cnn.pt', device='cpu'); print(rec.predict_tensor(make_synthetic_image('A', random.Random(7), augment=False), top_k=3))"
```

EMNIST 说明：`letters` split 是大小写合并的 26 类，不适合作为“纯大写”训练集；本项目默认使用 `byclass + uppercase`，只取原始标签 10-35 的 A-Z 大写样本。EMNIST 原始 IDX 图像的高宽轴与常见显示方向不一致，代码默认做高宽转置修正；如需关闭可加 `--no-emnist-orientation-fix`。
