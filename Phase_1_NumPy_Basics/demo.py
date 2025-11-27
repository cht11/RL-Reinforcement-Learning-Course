"""
Phase 1 Demo - NumPy 基础与矩阵计算
演示强化学习中常用的 NumPy 操作
"""

import numpy as np
import time

print("=" * 60)
print("Phase 1: NumPy 基础演示")
print("=" * 60)

# ============================================================
# 1. 数组创建与基本操作
# ============================================================
print("\n【1. 数组创建】")
# 模拟强化学习中的状态
state = np.array([0.5, 0.1, 0.02, -0.3])  # CartPole状态：[位置, 速度, 角度, 角速度]
print(f"单个状态: {state}, shape={state.shape}")

# 批量状态（64个样本）
batch_states = np.random.randn(64, 4)
print(f"批量状态: shape={batch_states.shape}")

# ============================================================
# 2. 索引与切片
# ============================================================
print("\n【2. 批量数据操作】")
# 提取第一个维度（位置信息）
positions = batch_states[:, 0]
print(f"所有样本的位置: {positions[:5]}... (前5个)")

# 选择前10个样本
first_10 = batch_states[:10, :]
print(f"前10个样本: shape={first_10.shape}")

# ============================================================
# 3. 向量化计算：折扣累计奖励
# ============================================================
print("\n【3. 计算折扣累计奖励】")
# 模拟一个episode的奖励序列
rewards = np.array([1.0, 1.0, 1.0, 1.0, 0.0])
gamma = 0.99

# 方法1：反向累积
returns = np.zeros_like(rewards)
returns[-1] = rewards[-1]
for t in range(len(rewards) - 2, -1, -1):
    returns[t] = rewards[t] + gamma * returns[t + 1]

print(f"奖励序列: {rewards}")
print(f"累计回报: {returns}")
print(f"总回报: {returns[0]:.4f}")

# ============================================================
# 4. 广播机制
# ============================================================
print("\n【4. 广播机制应用】")
# 归一化批量状态（零均值，单位方差）
mean = np.mean(batch_states, axis=0, keepdims=True)  # (1, 4)
std = np.std(batch_states, axis=0, keepdims=True)    # (1, 4)
normalized = (batch_states - mean) / (std + 1e-8)

print(f"原始均值: {np.mean(batch_states, axis=0)}")
print(f"归一化后均值: {np.mean(normalized, axis=0)}")
print(f"归一化后标准差: {np.std(normalized, axis=0)}")

# ============================================================
# 5. 矩阵运算：简单价值函数
# ============================================================
print("\n【5. 线性价值函数】")
# V(s) = W^T * s
weights = np.random.randn(4, 1) * 0.1
values = batch_states @ weights  # (64, 1)

print(f"权重: {weights.T}")
print(f"前5个状态的价值: {values[:5].flatten()}")

# ============================================================
# 6. 随机采样：ε-greedy 策略
# ============================================================
print("\n【6. ε-greedy 动作选择】")
rng = np.random.default_rng(seed=42)

# 模拟Q值
q_values = np.array([0.5, 0.8, 0.3, 0.9])
epsilon = 0.1
n_episodes = 1000

random_count = 0
for _ in range(n_episodes):
    if rng.random() < epsilon:
        action = rng.integers(0, len(q_values))  # 随机探索
        random_count += 1
    else:
        action = np.argmax(q_values)  # 贪婪选择

print(f"Q值: {q_values}")
print(f"最优动作: {np.argmax(q_values)}")
print(f"随机探索比例: {random_count / n_episodes:.2%}")

# ============================================================
# 7. 性能对比：向量化 vs 循环
# ============================================================
print("\n【7. 向量化性能对比】")
large_array = np.random.rand(1000000)

# 循环方式
start = time.time()
result_loop = np.zeros_like(large_array)
for i in range(len(large_array)):
    result_loop[i] = large_array[i] ** 2 + 2 * large_array[i] + 1
time_loop = time.time() - start

# 向量化方式
start = time.time()
result_vec = large_array ** 2 + 2 * large_array + 1
time_vec = time.time() - start

print(f"循环方式耗时: {time_loop:.4f}秒")
print(f"向量化耗时: {time_vec:.6f}秒")
print(f"加速比: {time_loop / time_vec:.1f}x")

# ============================================================
# 8. 统计与聚合
# ============================================================
print("\n【8. 训练统计】")
# 模拟多个episode的奖励
episode_rewards = np.array([150, 200, 180, 220, 190, 210, 195, 230, 205, 215])

print(f"平均奖励: {np.mean(episode_rewards):.1f}")
print(f"最大奖励: {np.max(episode_rewards)}")
print(f"最小奖励: {np.min(episode_rewards)}")
print(f"标准差: {np.std(episode_rewards):.2f}")

# ============================================================
# 9. 独热编码（One-hot Encoding）
# ============================================================
print("\n【9. 动作独热编码】")
actions = np.array([0, 2, 1, 3, 0])
n_actions = 4

# 创建独热编码
one_hot = np.eye(n_actions)[actions]
print(f"原始动作: {actions}")
print(f"独热编码:\n{one_hot}")

# ============================================================
# 10. 布尔索引：经验筛选
# ============================================================
print("\n【10. 经验回放筛选】")
# 模拟经验池：[state, action, reward, next_state, done]
rewards = np.array([1.0, -1.0, 0.5, 2.0, -0.5, 1.5, 0.0, 3.0])
dones = np.array([False, True, False, False, True, False, False, True])

# 只选择正奖励且未终止的经验
mask = (rewards > 0) & (~dones)
selected_rewards = rewards[mask]

print(f"所有奖励: {rewards}")
print(f"筛选后奖励: {selected_rewards}")
print(f"筛选比例: {np.sum(mask) / len(rewards):.1%}")

# ============================================================
# 总结
# ============================================================
print("\n" + "=" * 60)
print("演示完成！")
print("本Demo涵盖了RL中最常用的NumPy操作：")
print("- 批量状态处理")
print("- 折扣奖励计算")
print("- 向量化加速")
print("- 价值函数计算")
print("- 随机策略采样")
print("=" * 60)

