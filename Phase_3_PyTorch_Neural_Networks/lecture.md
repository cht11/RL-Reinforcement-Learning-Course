# Phase 3 — PyTorch 构建神经网络（MLP 示例）

## 学习目标

- 掌握多层感知机（MLP）的构建方法
- 理解批处理、优化器、损失函数
- 学习训练循环与验证流程
- 实现手写数字分类任务（简化版）
- 为 RL 中的策略网络打下基础

---

## 1. 为什么学习神经网络？

在深度强化学习中，神经网络是策略和价值函数的核心：

**线性模型的局限**：
- 无法表示复杂的非线性关系
- 表达能力有限

**神经网络的优势**：
- 强大的函数逼近能力
- 可以学习层次化特征
- 适用于高维状态空间

**RL 应用**：
- 策略网络：`state → action_probs`
- 价值网络：`state → value`
- Q 网络：`(state, action) → Q_value`

---

## 2. 多层感知机（MLP）基础

### 2.1 结构

一个 MLP 由多层全连接层组成：

```
输入层 → 隐藏层1 → 隐藏层2 → ... → 输出层
```

每层之间通过激活函数引入非线性。

### 2.2 实现示例

```python
import torch.nn as nn

class SimpleMLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )
    
    def forward(self, x):
        return self.net(x)

# 创建模型
model = SimpleMLP(input_dim=10, hidden_dim=64, output_dim=2)
print(model)
```

**输出**：
```
SimpleMLP(
  (net): Sequential(
    (0): Linear(in_features=10, out_features=64, bias=True)
    (1): ReLU()
    (2): Linear(in_features=64, out_features=64, bias=True)
    (3): ReLU()
    (4): Linear(in_features=64, out_features=2, bias=True)
  )
)
```

---

## 3. 激活函数

激活函数引入非线性，常用的有：

### 3.1 ReLU（最常用）

```python
# ReLU(x) = max(0, x)
relu = nn.ReLU()
x = torch.tensor([-1.0, 0.0, 1.0])
print(relu(x))  # tensor([0., 0., 1.])
```

**优点**：
- 计算简单
- 缓解梯度消失问题
- RL 中最常用

### 3.2 Tanh

```python
# tanh(x) ∈ [-1, 1]
tanh = nn.Tanh()
```

**应用**：连续动作空间的策略网络输出

### 3.3 Softmax

```python
# 将向量转换为概率分布
softmax = nn.Softmax(dim=-1)
x = torch.tensor([1.0, 2.0, 3.0])
probs = softmax(x)
print(probs)  # tensor([0.09, 0.24, 0.67])
print(probs.sum())  # tensor(1.0)
```

**应用**：离散动作空间的策略网络输出

---

## 4. 损失函数

### 4.1 均方误差（MSE）

用于回归任务：

```python
criterion = nn.MSELoss()
y_pred = torch.tensor([1.0, 2.0, 3.0])
y_true = torch.tensor([1.5, 2.5, 2.5])
loss = criterion(y_pred, y_true)
print(loss)  # tensor(0.25)
```

**RL 应用**：价值函数回归

### 4.2 交叉熵损失

用于分类任务：

```python
criterion = nn.CrossEntropyLoss()
logits = torch.tensor([[2.0, 1.0, 0.1],
                       [0.5, 2.0, 0.3]])
labels = torch.tensor([0, 1])
loss = criterion(logits, labels)
print(loss)
```

**注意**：`CrossEntropyLoss` 内部包含 Softmax，输入应该是 logits。

**RL 应用**：策略梯度损失

---

## 5. 优化器

### 5.1 SGD

```python
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
```

### 5.2 Adam（推荐）

```python
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
```

**优点**：
- 自适应学习率
- 收敛速度快
- RL 中广泛使用

### 5.3 RMSprop

```python
optimizer = torch.optim.RMSprop(model.parameters(), lr=0.001)
```

**应用**：某些 RL 算法（如 DQN）中使用

---

## 6. 完整训练循环

```python
import torch
import torch.nn as nn
import torch.optim as optim

# 1. 准备数据
X_train = torch.randn(1000, 10)
y_train = torch.randint(0, 2, (1000,))

X_val = torch.randn(200, 10)
y_val = torch.randint(0, 2, (200,))

# 2. 定义模型
model = SimpleMLP(input_dim=10, hidden_dim=64, output_dim=2)

# 3. 定义损失和优化器
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 4. 训练循环
epochs = 50
batch_size = 32

for epoch in range(epochs):
    # 训练模式
    model.train()
    
    # 批量训练
    for i in range(0, len(X_train), batch_size):
        # 获取批量数据
        batch_X = X_train[i:i+batch_size]
        batch_y = y_train[i:i+batch_size]
        
        # 前向传播
        outputs = model(batch_X)
        loss = criterion(outputs, batch_y)
        
        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    
    # 验证模式
    model.eval()
    with torch.no_grad():
        val_outputs = model(X_val)
        val_loss = criterion(val_outputs, y_val)
        
        # 计算准确率
        _, predicted = torch.max(val_outputs, 1)
        accuracy = (predicted == y_val).float().mean()
    
    if (epoch + 1) % 10 == 0:
        print(f"Epoch {epoch+1}, Val Loss: {val_loss:.4f}, Accuracy: {accuracy:.4f}")
```

---

## 7. 手写数字分类（简化版）

### 7.1 生成模拟数据

由于不依赖 `torchvision`，我们生成简化的模拟数据：

```python
import numpy as np
import torch

def generate_synthetic_mnist():
    """生成模拟的手写数字数据"""
    # 训练集：10000个样本
    X_train = torch.randn(10000, 28*28) * 0.5
    y_train = torch.randint(0, 10, (10000,))
    
    # 测试集：2000个样本
    X_test = torch.randn(2000, 28*28) * 0.5
    y_test = torch.randint(0, 10, (2000,))
    
    return X_train, y_train, X_test, y_test
```

### 7.2 构建分类器

```python
class DigitClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(28*28, 128),
            nn.ReLU(),
            nn.Dropout(0.2),  # 防止过拟合
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 10)
        )
    
    def forward(self, x):
        return self.net(x)
```

### 7.3 训练模型

```python
# 准备数据
X_train, y_train, X_test, y_test = generate_synthetic_mnist()

# 创建模型
model = DigitClassifier()
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 训练
epochs = 20
batch_size = 64

for epoch in range(epochs):
    model.train()
    total_loss = 0
    
    # 随机打乱数据
    indices = torch.randperm(len(X_train))
    X_train = X_train[indices]
    y_train = y_train[indices]
    
    for i in range(0, len(X_train), batch_size):
        batch_X = X_train[i:i+batch_size]
        batch_y = y_train[i:i+batch_size]
        
        outputs = model(batch_X)
        loss = criterion(outputs, batch_y)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
    
    # 测试
    model.eval()
    with torch.no_grad():
        test_outputs = model(X_test)
        _, predicted = torch.max(test_outputs, 1)
        accuracy = (predicted == y_test).float().mean()
    
    print(f"Epoch {epoch+1}, Accuracy: {accuracy:.4f}")
```

---

## 8. RL 中的网络设计

### 8.1 策略网络（离散动作）

```python
class DiscretePolicy(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim)
        )
    
    def forward(self, states):
        logits = self.net(states)
        probs = torch.softmax(logits, dim=-1)
        return probs
    
    def sample_action(self, state):
        """采样动作"""
        probs = self.forward(state)
        action = torch.multinomial(probs, num_samples=1)
        return action.item()
```

### 8.2 策略网络（连续动作）

```python
class ContinuousPolicy(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU()
        )
        self.mean = nn.Linear(64, action_dim)
        self.log_std = nn.Linear(64, action_dim)
    
    def forward(self, states):
        features = self.net(states)
        mean = torch.tanh(self.mean(features))  # [-1, 1]
        log_std = self.log_std(features)
        std = torch.exp(log_std)
        return mean, std
```

### 8.3 价值网络

```python
class ValueNetwork(nn.Module):
    def __init__(self, state_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
    
    def forward(self, states):
        return self.net(states)
```

---

## 9. 训练技巧

### 9.1 Batch Normalization

```python
self.net = nn.Sequential(
    nn.Linear(input_dim, hidden_dim),
    nn.BatchNorm1d(hidden_dim),
    nn.ReLU()
)
```

### 9.2 Dropout

```python
self.net = nn.Sequential(
    nn.Linear(input_dim, hidden_dim),
    nn.ReLU(),
    nn.Dropout(0.5)
)
```

### 9.3 学习率调度

```python
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)

for epoch in range(epochs):
    train(...)
    scheduler.step()
```

---

## 10. 练习题

### 练习 1：多分类任务
构建一个三层 MLP，对一个 5 类分类任务进行训练，并绘制训练曲线。

### 练习 2：策略网络测试
实现一个策略网络，输入状态，输出动作概率，并测试动作采样是否符合概率分布。

### 练习 3：梯度裁剪
实现梯度裁剪（gradient clipping），防止梯度爆炸。

```python
# 提示：
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
```

---

## 11. 总结

本 Phase 学习了：
- ✅ MLP 的构建与训练
- ✅ 激活函数、损失函数、优化器
- ✅ 完整的训练循环
- ✅ 手写数字分类示例
- ✅ RL 中的网络设计

**关键概念**：
- `nn.Sequential`：顺序模块
- `model.train()` / `model.eval()`：训练/评估模式
- `optimizer.zero_grad()`：清空梯度
- `loss.backward()`：反向传播
- `optimizer.step()`：更新参数

**下一步（Phase 4）**：
学习强化学习基础理论和 Gymnasium 环境，进入 RL 实战阶段。

---

## 参考资料

- [PyTorch 神经网络教程](https://pytorch.org/tutorials/beginner/blitz/neural_networks_tutorial.html)
- [Deep Learning Book - Chapter 6: Deep Feedforward Networks](http://www.deeplearningbook.org/)
- [CS231n: Convolutional Neural Networks](http://cs231n.stanford.edu/)

