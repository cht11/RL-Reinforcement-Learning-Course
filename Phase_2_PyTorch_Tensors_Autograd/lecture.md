# Phase 2 — PyTorch 张量与自动微分入门

## 学习目标

- 理解 PyTorch Tensor 与 NumPy 数组的区别与联系
- 掌握 autograd 自动微分机制
- 学习 torch.nn.Module 基础结构
- 实现简单的线性回归模型
- 为深度强化学习中的策略网络训练打基础

---

## 1. 为什么学习 PyTorch？

在强化学习中，PyTorch 是最常用的深度学习框架之一：

**NumPy 的局限**：
- ❌ 不支持 GPU 加速
- ❌ 不支持自动求导
- ❌ 不适合构建复杂神经网络

**PyTorch 的优势**：
- ✅ 自动求导（autograd）
- ✅ GPU 加速
- ✅ 动态计算图
- ✅ 丰富的神经网络模块

**RL 应用场景**：
- 策略网络（Policy Network）训练
- 价值网络（Value Network）训练
- 梯度反向传播
- 批量数据处理

---

## 2. Tensor 基础

### 2.1 创建 Tensor

```python
import torch

# 从列表创建
t = torch.tensor([1, 2, 3, 4, 5])
print(t)  # tensor([1, 2, 3, 4, 5])

# 从 NumPy 创建（共享内存）
import numpy as np
arr = np.array([1, 2, 3])
t = torch.from_numpy(arr)

# 特殊 Tensor
zeros = torch.zeros(3, 4)
ones = torch.ones(2, 3)
rand = torch.rand(2, 3)        # 均匀分布 [0, 1)
randn = torch.randn(2, 3)      # 标准正态分布
```

**与 NumPy 的区别**：
```python
# Tensor 可以指定设备和数据类型
t_cpu = torch.tensor([1, 2, 3], dtype=torch.float32, device='cpu')
t_gpu = torch.tensor([1, 2, 3], dtype=torch.float32, device='cuda')  # 需要 GPU
```

### 2.2 Tensor 与 NumPy 转换

```python
# Tensor → NumPy
t = torch.tensor([1, 2, 3])
arr = t.numpy()

# NumPy → Tensor
arr = np.array([1, 2, 3])
t = torch.from_numpy(arr)

# ⚠️ 注意：from_numpy() 共享内存，修改会相互影响
arr[0] = 999
print(t)  # tensor([999, 2, 3])
```

---

## 3. Tensor 操作

### 3.1 基本运算

```python
a = torch.tensor([1, 2, 3], dtype=torch.float32)
b = torch.tensor([4, 5, 6], dtype=torch.float32)

print(a + b)       # tensor([5., 7., 9.])
print(a * b)       # 元素级乘法
print(torch.dot(a, b))  # 点积：32.0

# 矩阵乘法
A = torch.randn(3, 4)
B = torch.randn(4, 5)
C = A @ B  # 或 torch.mm(A, B)
print(C.shape)  # torch.Size([3, 5])
```

### 3.2 形状操作

```python
t = torch.arange(12)  # [0, 1, 2, ..., 11]

# reshape
t2 = t.reshape(3, 4)  # (3, 4)

# view（要求内存连续）
t3 = t.view(2, 6)     # (2, 6)

# 转置
print(t2.T)

# 增加维度
t4 = t.unsqueeze(0)   # (1, 12)
t5 = t.unsqueeze(1)   # (12, 1)
```

**RL 应用**：
```python
# 将单个状态扩展为批量
state = torch.tensor([0.5, 0.1, 0.02, -0.3])  # (4,)
batch_state = state.unsqueeze(0)              # (1, 4)
```

---

## 4. 自动微分（Autograd）

PyTorch 最核心的特性：**自动计算梯度**。

### 4.1 基本用法

```python
# 创建需要梯度的 Tensor
x = torch.tensor(2.0, requires_grad=True)

# 前向计算
y = x ** 2 + 3 * x + 1
print(y)  # tensor(11., grad_fn=<AddBackward0>)

# 反向传播
y.backward()

# 查看梯度：dy/dx = 2x + 3 = 2*2 + 3 = 7
print(x.grad)  # tensor(7.)
```

### 4.2 向量函数的梯度

```python
x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
y = x ** 2
z = y.sum()  # 标量

z.backward()
print(x.grad)  # tensor([2., 4., 6.]) = [2*1, 2*2, 2*3]
```

**重要概念**：
- `requires_grad=True`：标记需要计算梯度
- `.backward()`：反向传播计算梯度
- `.grad`：存储梯度值
- `grad_fn`：记录计算历史

### 4.3 计算图

PyTorch 自动构建动态计算图：

```python
x = torch.tensor(2.0, requires_grad=True)
a = x * 2
b = a + 3
c = b ** 2

c.backward()
print(x.grad)  # dc/dx = dc/db * db/da * da/dx = 2b * 1 * 2 = 28
```

---

## 5. 简单线性回归

### 5.1 问题设定

拟合函数：$y = 2x + 3 + \text{noise}$

```python
# 生成数据
torch.manual_seed(42)
X = torch.randn(100, 1)
y_true = 2 * X + 3 + torch.randn(100, 1) * 0.3
```

### 5.2 手动实现梯度下降

```python
# 初始化参数
w = torch.randn(1, 1, requires_grad=True)
b = torch.randn(1, requires_grad=True)

# 训练参数
learning_rate = 0.01
epochs = 100

for epoch in range(epochs):
    # 前向传播
    y_pred = X @ w + b
    
    # 计算损失（均方误差）
    loss = ((y_pred - y_true) ** 2).mean()
    
    # 反向传播
    loss.backward()
    
    # 更新参数（不需要梯度）
    with torch.no_grad():
        w -= learning_rate * w.grad
        b -= learning_rate * b.grad
        
        # 清空梯度
        w.grad.zero_()
        b.grad.zero_()
    
    if (epoch + 1) % 20 == 0:
        print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}")

print(f"最终参数: w={w.item():.2f}, b={b.item():.2f}")
```

**输出示例**：
```
Epoch 20, Loss: 0.1234
Epoch 40, Loss: 0.0987
...
最终参数: w=1.98, b=3.05
```

---

## 6. 使用 torch.nn 构建模型

### 6.1 定义模型

```python
import torch.nn as nn

class LinearModel(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.linear = nn.Linear(input_dim, output_dim)
    
    def forward(self, x):
        return self.linear(x)

# 创建模型
model = LinearModel(1, 1)
print(model)
```

**输出**：
```
LinearModel(
  (linear): Linear(in_features=1, out_features=1, bias=True)
)
```

### 6.2 使用优化器训练

```python
import torch.optim as optim

# 损失函数
criterion = nn.MSELoss()

# 优化器
optimizer = optim.SGD(model.parameters(), lr=0.01)

# 训练循环
for epoch in range(100):
    # 前向传播
    y_pred = model(X)
    loss = criterion(y_pred, y_true)
    
    # 反向传播
    optimizer.zero_grad()  # 清空梯度
    loss.backward()        # 计算梯度
    optimizer.step()       # 更新参数
    
    if (epoch + 1) % 20 == 0:
        print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}")
```

---

## 7. RL 中的应用示例

### 7.1 简单价值网络

```python
class ValueNetwork(nn.Module):
    def __init__(self, state_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
    
    def forward(self, states):
        return self.net(states)

# 使用示例
value_net = ValueNetwork(state_dim=4)
states = torch.randn(32, 4)  # 批量状态
values = value_net(states)   # (32, 1)
print(values.shape)
```

### 7.2 策略梯度示例（简化版）

```python
# 假设环境返回
states = torch.randn(10, 4)       # 10个状态
actions = torch.tensor([0, 1, 0, 1, 1, 0, 1, 0, 1, 0])
rewards = torch.tensor([1.0, 1.0, 0.0, 1.0, 1.0, 
                        0.0, 1.0, 1.0, 0.0, 1.0])

# 策略网络输出动作概率
class PolicyNetwork(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim),
            nn.Softmax(dim=-1)
        )
    
    def forward(self, states):
        return self.net(states)

policy_net = PolicyNetwork(state_dim=4, action_dim=2)

# 前向传播
probs = policy_net(states)  # (10, 2)

# 计算策略梯度损失（简化版）
selected_probs = probs[range(len(actions)), actions]
loss = -(torch.log(selected_probs) * rewards).mean()

# 反向传播
optimizer = optim.Adam(policy_net.parameters(), lr=0.001)
optimizer.zero_grad()
loss.backward()
optimizer.step()
```

---

## 8. 常见操作总结

### 8.1 梯度管理

```python
# 暂时禁用梯度（节省内存）
with torch.no_grad():
    y = model(x)

# 或者
@torch.no_grad()
def evaluate(model, data):
    return model(data)
```

### 8.2 设备管理（CPU/GPU）

```python
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 将模型移动到设备
model = model.to(device)

# 将数据移动到设备
x = x.to(device)
```

### 8.3 模型保存与加载

```python
# 保存
torch.save(model.state_dict(), 'model.pth')

# 加载
model.load_state_dict(torch.load('model.pth'))
```

---

## 9. 练习题

### 练习 1：多项式回归
拟合函数 $y = x^3 - 2x^2 + x + 1$，使用一个两层神经网络。

### 练习 2：批量状态价值估计
编写一个函数，输入批量状态，输出批量价值，并计算价值关于状态的梯度。

```python
def compute_value_gradients(states, value_net):
    """
    states: (batch_size, state_dim) 需要梯度
    value_net: 价值网络
    返回: values 和 gradients
    """
    # TODO: 你的代码
    pass
```

### 练习 3：手动实现 Softmax
不使用 `nn.Softmax`，手动实现 softmax 函数并验证梯度正确性。

---

## 10. 总结

本 Phase 学习了：
- ✅ PyTorch Tensor 基础操作
- ✅ 自动微分机制（autograd）
- ✅ nn.Module 模块化编程
- ✅ 简单线性回归实现
- ✅ RL 中的网络结构示例

**关键概念**：
- `requires_grad`：标记需要梯度
- `backward()`：反向传播
- `optimizer.step()`：参数更新
- `torch.no_grad()`：禁用梯度

**下一步（Phase 3）**：
学习构建更复杂的神经网络（MLP/CNN），处理真实数据集，理解训练技巧。

---

## 参考资料

- [PyTorch 官方教程](https://pytorch.org/tutorials/)
- [Deep Learning with PyTorch](https://pytorch.org/assets/deep-learning/Deep-Learning-with-PyTorch.pdf)
- [Understanding Autograd](https://pytorch.org/tutorials/beginner/blitz/autograd_tutorial.html)

