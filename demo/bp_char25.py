import numpy as np

# ==========================================
# 第一步：构建数据集 
# ==========================================
char_C = [1,1,1,1,1, 
          1,0,0,0,0, 
          1,0,0,0,0, 
          1,0,0,0,0, 
          1,1,1,1,1]

char_L = [1,0,0,0,0, 
          1,0,0,0,0, 
          1,0,0,0,0, 
          1,0,0,0,0, 
          1,1,1,1,1]

char_O = [1,1,1,1,1, 
          1,0,0,0,1, 
          1,0,0,0,1, 
          1,0,0,0,1, 
          1,1,1,1,1]

char_T = [1,1,1,1,1, 
          0,0,1,0,0, 
          0,0,1,0,0, 
          0,0,1,0,0,
          0,0,1,0,0]

char_Z = [1,1,1,1,1, 
          0,0,0,1,0, 
          0,0,1,0,0, 
          0,1,0,0,0, 
          1,1,1,1,1]

# 形状: (5, 25)
X = np.array([char_C, char_L, char_O, char_T, char_Z], dtype=np.float32)

# 标签原始形状: (5,)
targets = np.array([0, 1, 2, 3, 4])
classes = ['C', 'L', 'O', 'T', 'Z']

# 数学计算需要将标签进行独热编码 (One-Hot Encoding)
# 例如目标 2 (字符'O') 会变成 [0, 0, 1, 0, 0]
num_samples = X.shape[0]
num_classes = len(classes)
Y = np.zeros((num_samples, num_classes))
Y[np.arange(num_samples), targets] = 1

# ==========================================
# 第二步：初始化网络参数 (手动搭建架构)
# ==========================================
input_size = 25
hidden_size = 15
output_size = 5

# 随机初始化权重和偏置项 (使用标准正态分布并缩小方差)
# 设定随机种子保证每次运行结果一致
np.random.seed(42) 

# 第一层参数
W1 = np.random.randn(input_size, hidden_size) * 0.1  # 形状 (25, 15)
b1 = np.zeros((1, hidden_size))                      # 形状 (1, 15)

# 第二层参数
W2 = np.random.randn(hidden_size, output_size) * 0.1 # 形状 (15, 5)
b2 = np.zeros((1, output_size))                      # 形状 (1, 5)

# ==========================================
# 辅助数学函数定义
# ==========================================
def relu(z):
    """ReLU 激活函数: f(x) = max(0, x)"""
    return np.maximum(0, z)

def relu_derivative(z):
    """ReLU 导数: x>0时为1, 否则为0"""
    return (z > 0).astype(np.float32)

def softmax(z):
    """Softmax 函数: 将输出转化为概率分布"""
    # 减去最大值是为了防止指数爆炸（数值稳定性）
    exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)

def cross_entropy_loss(y_pred, y_true):
    """交叉熵损失计算"""
    # 加上 1e-9 防止 log(0) 导致无穷大
    return -np.sum(y_true * np.log(y_pred + 1e-9)) / y_true.shape[0]

# ==========================================
# 第三/四步：手动进行前向与反向传播训练
# ==========================================
learning_rate = 0.5  # 因为没用Adam，我们稍微调大一点学习率
epochs = 200         # 增加迭代次数以保证收敛

print("开始手动矩阵求导训练...")
for epoch in range(epochs):

    Z1 = np.dot(X, W1) + b1       # 线性变换: X*W1 + b1
    A1 = relu(Z1)                 # 激活函数
    
    Z2 = np.dot(A1, W2) + b2      # 线性变换: A1*W2 + b2
    A2 = softmax(Z2)              # Softmax 输出概率分布 (这就是预测值 y_pred)
    
    loss = cross_entropy_loss(A2, Y)
    
    # a. 输出层误差项 (Softmax + CrossEntropy 的导数非常简单：预测概率 - 真实标签)
    dZ2 = A2 - Y                  # 形状 (5, 5)
    
    # b. 输出层参数梯度,批量梯度下降
    # dW2 = A1.T * dZ2 / 样本数
    dW2 = np.dot(A1.T, dZ2) / num_samples     
    db2 = np.sum(dZ2, axis=0, keepdims=True) / num_samples
    
    # c. 隐藏层误差项 (误差反向传给上一层，并乘上激活函数的导数)
    # dA1 = dZ2 * W2.T
    dA1 = np.dot(dZ2, W2.T)                   
    dZ1 = dA1 * relu_derivative(Z1) # 形状 (5, 15)
    
    # d. 隐藏层参数梯度
    # dW1 = X.T * dZ1 / 样本数
    dW1 = np.dot(X.T, dZ1) / num_samples      
    db1 = np.sum(dZ1, axis=0, keepdims=True) / num_samples
    
    # ----------------------------------
    # 4. 更新权重 (Gradient Descent)
    # ----------------------------------
    W2 -= learning_rate * dW2
    b2 -= learning_rate * db2
    W1 -= learning_rate * dW1
    b1 -= learning_rate * db1
    
    if (epoch + 1) % 40 == 0:
        print(f'Epoch [{epoch+1}/{epochs}], Loss: {loss:.4f}')

print("\n训练完成！让我们来考考它。")

# ==========================================
# 第五步：测试模型 (推理阶段)
# ==========================================
test_char = [1,1,1,1,1,  
             1,0,1,0,0, 
             1,0,0,0,0, 
             1,0,1,0,0, 
             1,1,1,1,1]
# 转换为 (1, 25) 的矩阵
test_X = np.array([test_char], dtype=np.float32) 

# 手动前向传播一次
test_Z1 = np.dot(test_X, W1) + b1
test_A1 = relu(test_Z1)
test_Z2 = np.dot(test_A1, W2) + b2
probabilities = softmax(test_Z2)

# 找出概率最大的索引
predicted_index = np.argmax(probabilities, axis=1)[0]
result = classes[predicted_index]

print(f"\n模型预测这个带瑕疵的图案是: {result}")
print("\n所有字符的概率:")
for i, char in enumerate(classes):
    prob = probabilities[0][i]
    print(f"{char}: {prob:.4f}")