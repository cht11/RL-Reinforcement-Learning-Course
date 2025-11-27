"""
Phase 3 Demo - PyTorch 神经网络构建
演示 MLP 在分类任务中的应用
"""

import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

print("=" * 60)
print("Phase 3: PyTorch 神经网络演示")
print("=" * 60)

# ============================================================
# 1. 简单 MLP 模型
# ============================================================
print("\n【1. 构建 MLP 模型】")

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

model = SimpleMLP(input_dim=10, hidden_dim=64, output_dim=3)
print(model)
print(f"\n参数数量: {sum(p.numel() for p in model.parameters())}")

# ============================================================
# 2. 生成模拟分类数据
# ============================================================
print("\n【2. 生成模拟数据】")
torch.manual_seed(42)

# 训练集
X_train = torch.randn(1000, 10)
y_train = torch.randint(0, 3, (1000,))

# 测试集
X_test = torch.randn(200, 10)
y_test = torch.randint(0, 3, (200,))

print(f"训练集大小: {X_train.shape}")
print(f"测试集大小: {X_test.shape}")
print(f"类别分布: {torch.bincount(y_train)}")

# ============================================================
# 3. 训练模型
# ============================================================
print("\n【3. 训练分类器】")

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

epochs = 50
batch_size = 32

train_losses = []
test_accuracies = []

for epoch in range(epochs):
    # 训练模式
    model.train()
    total_loss = 0
    
    # 随机打乱
    indices = torch.randperm(len(X_train))
    
    for i in range(0, len(X_train), batch_size):
        batch_indices = indices[i:i+batch_size]
        batch_X = X_train[batch_indices]
        batch_y = y_train[batch_indices]
        
        # 前向传播
        outputs = model(batch_X)
        loss = criterion(outputs, batch_y)
        
        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
    
    avg_loss = total_loss / (len(X_train) // batch_size)
    train_losses.append(avg_loss)
    
    # 评估
    model.eval()
    with torch.no_grad():
        test_outputs = model(X_test)
        _, predicted = torch.max(test_outputs, 1)
        accuracy = (predicted == y_test).float().mean()
        test_accuracies.append(accuracy.item())
    
    if (epoch + 1) % 10 == 0:
        print(f"  Epoch {epoch+1:2d}, Loss: {avg_loss:.4f}, Accuracy: {accuracy:.4f}")

print(f"\n最终测试准确率: {test_accuracies[-1]:.4f}")

# ============================================================
# 4. RL 策略网络示例
# ============================================================
print("\n【4. RL 策略网络】")

class PolicyNetwork(nn.Module):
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
        probs = self.forward(state)
        action = torch.multinomial(probs, num_samples=1)
        return action.item()

policy = PolicyNetwork(state_dim=4, action_dim=2)
print(f"策略网络:\n{policy}")

# 测试动作采样
state = torch.randn(1, 4)
probs = policy(state)
print(f"\n状态: {state[0].detach().numpy()}")
print(f"动作概率: {probs[0].detach().numpy()}")

# 多次采样
actions = [policy.sample_action(state) for _ in range(100)]
print(f"动作0出现次数: {actions.count(0)}")
print(f"动作1出现次数: {actions.count(1)}")

# ============================================================
# 5. RL 价值网络示例
# ============================================================
print("\n【5. RL 价值网络】")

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

value_net = ValueNetwork(state_dim=4)
print(f"价值网络:\n{value_net}")

# 批量计算价值
states = torch.randn(32, 4)
values = value_net(states)
print(f"\n批量状态形状: {states.shape}")
print(f"批量价值形状: {values.shape}")
print(f"价值范围: [{values.min().item():.2f}, {values.max().item():.2f}]")

# ============================================================
# 6. 模型保存与加载
# ============================================================
print("\n【6. 模型保存与加载】")

# 保存
save_path = "/tmp/model_checkpoint.pth"
torch.save(model.state_dict(), save_path)
print(f"模型已保存到: {save_path}")

# 加载
loaded_model = SimpleMLP(input_dim=10, hidden_dim=64, output_dim=3)
loaded_model.load_state_dict(torch.load(save_path))
loaded_model.eval()

# 验证
with torch.no_grad():
    original_output = model(X_test[:5])
    loaded_output = loaded_model(X_test[:5])
    print(f"输出一致性: {torch.allclose(original_output, loaded_output)}")

# ============================================================
# 7. 梯度裁剪示例
# ============================================================
print("\n【7. 梯度裁剪】")

# 创建一个会产生大梯度的样本
large_input = torch.randn(32, 10) * 100
large_output = torch.randint(0, 3, (32,))

outputs = model(large_input)
loss = criterion(outputs, large_output)
loss.backward()

# 检查梯度大小
max_grad_before = max(p.grad.abs().max().item() for p in model.parameters() if p.grad is not None)
print(f"裁剪前最大梯度: {max_grad_before:.2f}")

# 裁剪梯度
optimizer.zero_grad()
loss.backward()
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

max_grad_after = max(p.grad.abs().max().item() for p in model.parameters() if p.grad is not None)
print(f"裁剪后最大梯度: {max_grad_after:.2f}")

# ============================================================
# 总结
# ============================================================
print("\n" + "=" * 60)
print("演示完成！")
print("本 Demo 涵盖了：")
print("- MLP 模型构建")
print("- 分类任务训练")
print("- RL 策略网络与价值网络")
print("- 模型保存与加载")
print("- 梯度裁剪技巧")
print("=" * 60)

