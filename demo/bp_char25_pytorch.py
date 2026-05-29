import torch
import torch.nn as nn
import torch.optim as optim

# ==========================================
# 第一步：构建数据集 (5x5 网格字符)
# 1 代表有笔画，0 代表空白。我们将 5x5 拉平为 25 个元素的列表
# ==========================================
# 字符 'C'
char_C = [1,1,1,1,1, 
          1,0,0,0,0, 
          1,0,0,0,0, 
          1,0,0,0,0, 
          1,1,1,1,1]

# 字符 'L'
char_L = [1,0,0,0,0, 
          1,0,0,0,0, 
          1,0,0,0,0, 
          1,0,0,0,0, 
          1,1,1,1,1]

# 字符 'O'
char_O = [1,1,1,1,1, 
          1,0,0,0,1, 
          1,0,0,0,1, 
          1,0,0,0,1, 
          1,1,1,1,1]

# 字符 'T'
char_T = [1,1,1,1,1, 
          0,0,1,0,0, 
          0,0,1,0,0, 
          0,0,1,0,0, 
          0,0,1,0,0]

# 字符 'Z'
char_Z = [1,1,1,1,1, 
          0,0,0,1,0, 
          0,0,1,0,0, 
          0,1,0,0,0, 
          1,1,1,1,1]

# 将数据转换为 PyTorch 的张量 (Tensor)
# inputs 形状: (5个样本, 25个特征)
inputs = torch.tensor([char_C, char_L, char_O, char_T, char_Z], dtype=torch.float32)

# 定义标签 (标准答案)：0代表C, 1代表L, 2代表O, 3代表T, 4代表Z
# targets 形状: (5个样本)
targets = torch.tensor([0, 1, 2, 3, 4], dtype=torch.long)
classes = ['C', 'L', 'O', 'T', 'Z']

# ==========================================
# 第二步：搭建 BP 神经网络 (多层感知机)
# ==========================================
class CharNet(nn.Module):
    def __init__(self):
        super(CharNet, self).__init__()
        # 输入层 25 -> 隐藏层 16 (16是经验值，你可以随便改试试)
        self.fc1 = nn.Linear(25, 15) 
        self.relu = nn.ReLU()
        # 隐藏层 16 -> 输出层 5 (因为有5个分类)
        self.fc2 = nn.Linear(15, 5)  

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x

model = CharNet()

# ==========================================
# 第三步：定义损失函数和优化器
# ==========================================
# 注意：做“分类”任务时，工程上必须用 CrossEntropyLoss (交叉熵损失)
# 它在底层会自动把输出转换为概率，并计算误差
criterion = nn.CrossEntropyLoss()

# 我们这次用 Adam 优化器，它比基础的 SGD 更智能，收敛更快
optimizer = optim.Adam(model.parameters(), lr=0.01)

# ==========================================
# 第四步：训练网络 (依然是经典的 5 步法)
# ==========================================
print("开始训练网络...")
for epoch in range(100): # 数据简单，看100遍就足够聪明了
    outputs = model(inputs)            # 1. 前向传播
    loss = criterion(outputs, targets) # 2. 算损失
    optimizer.zero_grad()              # 3. 清空梯度
    loss.backward()                    # 4. BP 反向传播
    optimizer.step()                   # 5. 更新权重
    
    if (epoch+1) % 20 == 0:
        print(f'Epoch [{epoch+1}/100], Loss: {loss.item():.4f}')

print("\n训练完成！让我们来考考它。")

# ==========================================
# 第五步：测试模型 (推理阶段 Inference)
# ==========================================
# 我们拿一个有些“瑕疵”的 'C' 去考它 (故意弄错两个像素)
test_char = [1,1,1,1,1,  # 中间断开了
             1,0,1,0,1, 
             0,0,1,1,1, 
             1,0,1,0,1, 
             0,0,1,0,0]

test_tensor = torch.tensor([test_char], dtype=torch.float32)

# 关闭梯度计算，因为测试阶段不需要 BP 算法更新权重，这样能节省算力
with torch.no_grad():
    prediction = model(test_tensor)
    
    # 使用softmax将输出转换为概率
    probabilities = nn.functional.softmax(prediction, dim=1)
    
    # prediction 里面是 5 个神经元的打分，我们用 torch.max 找出得分最高的那个
    _, predicted_index = torch.max(prediction, 1)
    
    result = classes[predicted_index.item()]
    print(f"\n模型预测这个带瑕疵的图案是: {result}")
    
    # 输出所有字符的概率
    print("\n所有字符的概率:")
    for i, char in enumerate(classes):
        prob = probabilities[0][i].item()
        print(f"{char}: {prob:.4f}")

# 将模型当前学到的所有权重参数，保存为一个名为 'char_model.pth' 的文件
torch.save(model.state_dict(), 'char_model.pth')
print("模型参数已成功保存到硬盘！")