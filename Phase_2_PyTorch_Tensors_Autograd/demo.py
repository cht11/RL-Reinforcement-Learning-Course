"""
Phase 2 Demo - PyTorch 张量与自动微分
演示 PyTorch 在强化学习中的基本应用
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt

print("=" * 60)
print("Phase 2: PyTorch 张量与自动微分演示")
print("=" * 60)

# ============================================================
# 1. Tensor 基础
# ============================================================
print("\n【1. Tensor 创建与操作】")
# 模拟RL状态
state = torch.tensor([0.5, 0.1, 0.02, -0.3], dtype=torch.float32)
print(f"状态: {state}")
print(f"形状: {state.shape}")

# 批量状态
batch_states = torch.randn(64, 4)
print(f"批量状态形状: {batch_states.shape}")

# ============================================================
# 2. Tensor 与 NumPy 转换
# ============================================================
print("\n【2. Tensor 与 NumPy 互转】")
# NumPy → Tensor
np_array = np.array([1, 2, 3, 4, 5])
tensor = torch.from_numpy(np_array)
print(f"NumPy → Tensor: {tensor}")

# Tensor → NumPy
back_to_numpy = tensor.numpy()
print(f"Tensor → NumPy: {back_to_numpy}")

# ============================================================
# 3. 自动微分基础
# ============================================================
print("\n【3. 自动微分示例】")
# 计算 y = x^2 + 3x + 1 在 x=2 处的导数
x = torch.tensor(2.0, requires_grad=True)
y = x ** 2 + 3 * x + 1

y.backward()
print(f"y = x^2 + 3x + 1")
print(f"x = {x.item()}")
print(f"y = {y.item()}")
print(f"dy/dx = {x.grad.item()} (理论值: 2*2+3=7)")

# ============================================================
# 4. 向量函数的梯度
# ============================================================
print("\n【4. 向量梯度计算】")
x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
y = x ** 2
z = y.sum()

z.backward()
print(f"x = {x.data}")
print(f"z = sum(x^2) = {z.item()}")
print(f"dz/dx = {x.grad} (理论值: [2, 4, 6])")

# ============================================================
# 5. 线性回归：手动实现
# ============================================================
print("\n【5. 线性回归（手动梯度下降）】")
torch.manual_seed(42)

# 生成数据: y = 2x + 3 + noise
X = torch.randn(100, 1)
y_true = 2 * X + 3 + torch.randn(100, 1) * 0.3

# 初始化参数
w = torch.randn(1, 1, requires_grad=True)
b = torch.randn(1, requires_grad=True)

learning_rate = 0.01
epochs = 100

for epoch in range(epochs):
    # 前向传播
    y_pred = X @ w + b
    loss = ((y_pred - y_true) ** 2).mean()
    
    # 反向传播
    loss.backward()
    
    # 更新参数
    with torch.no_grad():
        w -= learning_rate * w.grad
        b -= learning_rate * b.grad
        w.grad.zero_()
        b.grad.zero_()
    
    if (epoch + 1) % 25 == 0:
        print(f"  Epoch {epoch+1:3d}, Loss: {loss.item():.4f}")

print(f"最终参数: w={w.item():.3f}, b={b.item():.3f} (真值: w=2, b=3)")

# ============================================================
# 6. 使用 nn.Module 构建模型
# ============================================================
print("\n【6. 使用 nn.Module 构建线性模型】")

class LinearModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(1, 1)
    
    def forward(self, x):
        return self.linear(x)

model = LinearModel()
criterion = nn.MSELoss()
optimizer = optim.SGD(model.parameters(), lr=0.01)

# 训练
for epoch in range(100):
    y_pred = model(X)
    loss = criterion(y_pred, y_true)
    
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    
    if (epoch + 1) % 25 == 0:
        print(f"  Epoch {epoch+1:3d}, Loss: {loss.item():.4f}")

# 提取参数
w_learned = model.linear.weight.item()
b_learned = model.linear.bias.item()
print(f"学习到的参数: w={w_learned:.3f}, b={b_learned:.3f}")

# ============================================================
# 7. RL 应用：简单价值网络
# ============================================================
print("\n【7. 价值网络示例】")

class ValueNetwork(nn.Module):
    def __init__(self, state_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )
    
    def forward(self, states):
        return self.net(states)

value_net = ValueNetwork(state_dim=4)
print(f"价值网络结构:\n{value_net}")

# 批量计算价值
states = torch.randn(32, 4)
values = value_net(states)
print(f"输入形状: {states.shape}")
print(f"输出形状: {values.shape}")
print(f"前5个价值: {values[:5].flatten().detach().numpy()}")

# ============================================================
# 8. RL 应用：策略网络
# ============================================================
print("\n【8. 策略网络示例】")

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

# 单个状态的动作概率
state = torch.randn(1, 4)
probs = policy_net(state)
print(f"状态: {state[0].detach().numpy()}")
print(f"动作概率: {probs[0].detach().numpy()}")

# 采样动作
action = torch.multinomial(probs, num_samples=1)
print(f"采样动作: {action.item()}")

# ============================================================
# 9. 梯度流示例
# ============================================================
print("\n【9. 计算图与梯度流】")

x = torch.tensor(2.0, requires_grad=True)
a = x * 2        # a = 2x
b = a + 3        # b = 2x + 3
c = b ** 2       # c = (2x + 3)^2

print(f"x = {x.item()}")
print(f"c = {c.item()}")

c.backward()
# dc/dx = 2(2x+3) * 2 = 4(2x+3) = 4(4+3) = 28
print(f"dc/dx = {x.grad.item()} (理论值: 28)")

# ============================================================
# 10. 设备管理（CPU/GPU）
# ============================================================
print("\n【10. 设备管理】")
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"当前设备: {device}")

if torch.cuda.is_available():
    print(f"GPU 名称: {torch.cuda.get_device_name(0)}")
    
    # 将数据移动到 GPU
    tensor_gpu = torch.randn(100, 100).to(device)
    print(f"Tensor 设备: {tensor_gpu.device}")
else:
    print("未检测到 GPU，使用 CPU")

# ============================================================
# 总结
# ============================================================
print("\n" + "=" * 60)
print("演示完成！")
print("本 Demo 涵盖了 PyTorch 在 RL 中的核心操作：")
print("- Tensor 基础操作")
print("- 自动微分机制")
print("- 线性回归训练")
print("- 价值网络与策略网络")
print("- 梯度计算与反向传播")
print("=" * 60)

