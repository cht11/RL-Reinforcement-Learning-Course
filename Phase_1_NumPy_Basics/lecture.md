# Phase 1 — NumPy 基础与矩阵计算

## 学习目标

- 掌握 NumPy 数组（ndarray）的创建与操作
- 理解广播机制（broadcasting）原理
- 熟悉线性代数运算与随机模块
- 理解向量化编程的性能优势
- 为强化学习中的数值计算打下基础

---

## 1. 为什么学习 NumPy？

在强化学习中，我们需要处理大量的数值数据：
- **状态表示**：环境的观察值通常是多维数组
- **批量计算**：同时处理多个样本以提高效率
- **数学运算**：奖励累加、值函数计算、梯度更新等
- **性能优化**：NumPy 的 C 底层实现比纯 Python 快 10-100 倍

**示例场景**：
```
一个 CartPole 环境的状态：[position, velocity, angle, angular_velocity]
一批 64 个样本：shape = (64, 4)
计算所有样本的价值函数：需要矩阵运算
```

---

## 2. NumPy 数组基础

### 2.1 创建数组

```python
import numpy as np

# 从列表创建
arr = np.array([1, 2, 3, 4, 5])
print(arr)  # [1 2 3 4 5]

# 创建多维数组
matrix = np.array([[1, 2, 3], [4, 5, 6]])
print(matrix.shape)  # (2, 3) - 2行3列

# 特殊数组
zeros = np.zeros((3, 4))      # 全0数组
ones = np.ones((2, 3))        # 全1数组
eye = np.eye(3)               # 单位矩阵
arange = np.arange(0, 10, 2)  # [0, 2, 4, 6, 8]
linspace = np.linspace(0, 1, 5)  # 均匀分布的5个点
```

**RL 应用**：
- `np.zeros()` 用于初始化价值函数表
- `np.eye()` 用于独热编码（one-hot）离散动作

### 2.2 数组属性

```python
arr = np.array([[1, 2, 3], [4, 5, 6]])

print(arr.shape)   # (2, 3) - 形状
print(arr.ndim)    # 2 - 维度数
print(arr.dtype)   # int64 - 数据类型
print(arr.size)    # 6 - 元素总数
```

---

## 3. 索引与切片

### 3.1 基本索引

```python
arr = np.array([10, 20, 30, 40, 50])

print(arr[0])      # 10 - 第一个元素
print(arr[-1])     # 50 - 最后一个元素
print(arr[1:4])    # [20 30 40] - 切片
```

### 3.2 多维索引

```python
matrix = np.array([[1, 2, 3],
                   [4, 5, 6],
                   [7, 8, 9]])

print(matrix[0, 0])     # 1 - 第一行第一列
print(matrix[1, :])     # [4 5 6] - 第二行所有列
print(matrix[:, 2])     # [3 6 9] - 所有行的第三列
print(matrix[0:2, 1:3]) # [[2 3] [5 6]] - 切片组合
```

**RL 应用**：
```python
# 从批量状态中选择特定维度
states = np.random.rand(64, 4)  # 64个状态，每个4维
positions = states[:, 0]         # 提取所有样本的位置信息
```

### 3.3 布尔索引

```python
arr = np.array([1, 2, 3, 4, 5])
mask = arr > 3
print(arr[mask])  # [4 5] - 选择大于3的元素
```

---

## 4. 数组运算

### 4.1 元素级运算

```python
a = np.array([1, 2, 3])
b = np.array([4, 5, 6])

print(a + b)  # [5 7 9]
print(a * b)  # [4 10 18] - 元素级乘法
print(a ** 2) # [1 4 9]
print(np.sqrt(a))  # [1. 1.414 1.732]
```

### 4.2 矩阵运算

```python
A = np.array([[1, 2], [3, 4]])
B = np.array([[5, 6], [7, 8]])

# 矩阵乘法
C = np.dot(A, B)  # 或 A @ B
print(C)  # [[19 22] [43 50]]

# 转置
print(A.T)  # [[1 3] [2 4]]
```

**RL 应用**：
```python
# 计算批量状态的价值：V(s) = W^T * s
states = np.random.rand(64, 4)  # 64个状态
weights = np.random.rand(4, 1)  # 权重向量
values = states @ weights        # (64, 1) - 所有状态的价值
```

---

## 5. 广播机制（Broadcasting）

NumPy 可以自动扩展维度，使不同形状的数组可以进行运算：

```python
# 标量广播
arr = np.array([1, 2, 3])
print(arr + 10)  # [11 12 13] - 10被广播到每个元素

# 向量与矩阵广播
matrix = np.array([[1, 2, 3],
                   [4, 5, 6]])
vector = np.array([10, 20, 30])

result = matrix + vector  # vector被广播到每一行
print(result)
# [[11 22 33]
#  [14 25 36]]
```

**广播规则**：
1. 从右向左比对维度
2. 维度相等或其中一个为1时可广播
3. 缺失维度视为1

**RL 应用**：
```python
# 给批量奖励加上折扣因子
rewards = np.array([1.0, 0.5, 0.2, 0.1])  # 4步奖励
gamma = np.array([1, 0.99, 0.99**2, 0.99**3])  # 折扣因子
discounted = rewards * gamma  # 自动广播
```

---

## 6. 聚合与统计

```python
arr = np.array([[1, 2, 3],
                [4, 5, 6]])

print(np.sum(arr))        # 21 - 所有元素求和
print(np.sum(arr, axis=0)) # [5 7 9] - 按列求和
print(np.sum(arr, axis=1)) # [6 15] - 按行求和

print(np.mean(arr))       # 3.5 - 平均值
print(np.std(arr))        # 1.707 - 标准差
print(np.max(arr))        # 6 - 最大值
print(np.argmax(arr))     # 5 - 最大值的索引
```

**RL 应用**：
```python
# 计算一个episode的累计奖励
episode_rewards = np.array([1.0, 1.0, 1.0, 0.0, -1.0])
total_reward = np.sum(episode_rewards)  # 2.0

# 选择最大价值的动作
q_values = np.array([0.5, 0.8, 0.3, 0.9])
best_action = np.argmax(q_values)  # 3
```

---

## 7. 随机数生成

```python
# 新版推荐使用 Generator
rng = np.random.default_rng(seed=42)

# 均匀分布 [0, 1)
uniform = rng.random((3, 3))

# 标准正态分布 N(0, 1)
normal = rng.standard_normal((3, 3))

# 整数随机采样
integers = rng.integers(0, 10, size=5)  # [0, 10) 区间

# 从数组中随机选择
choices = rng.choice([0, 1, 2, 3], size=10, replace=True)
```

**RL 应用**：
```python
# ε-greedy 策略：以 ε 概率随机探索
epsilon = 0.1
if rng.random() < epsilon:
    action = rng.integers(0, 4)  # 随机动作
else:
    action = np.argmax(q_values)  # 贪婪动作
```

---

## 8. 向量化编程

**反例（慢）：使用 Python 循环**
```python
import time

arr = np.random.rand(1000000)
result = np.zeros_like(arr)

start = time.time()
for i in range(len(arr)):
    result[i] = arr[i] ** 2 + 3 * arr[i] + 1
print(f"循环耗时: {time.time() - start:.4f}秒")
```

**正例（快）：使用向量化**
```python
start = time.time()
result = arr ** 2 + 3 * arr + 1
print(f"向量化耗时: {time.time() - start:.6f}秒")
```

**性能差异**：向量化通常快 10-100 倍！

---

## 9. 常用线性代数操作

```python
A = np.array([[1, 2], [3, 4]])
b = np.array([5, 6])

# 求逆
A_inv = np.linalg.inv(A)

# 求解线性方程 Ax = b
x = np.linalg.solve(A, b)

# 特征值与特征向量
eigenvalues, eigenvectors = np.linalg.eig(A)

# 范数
norm = np.linalg.norm(b)  # L2范数
```

**RL 应用**：
```python
# 求解贝尔曼方程的精确解（小状态空间）
# V = R + γ * P * V
# (I - γ*P) * V = R
I = np.eye(n_states)
A = I - gamma * transition_matrix
values = np.linalg.solve(A, rewards)
```

---

## 10. 实战练习

### 练习 1：模拟随机游走
编写代码模拟 1000 步的一维随机游走（每步随机向左或向右），并绘制轨迹。

### 练习 2：批量折扣累计奖励
给定一个形状为 `(batch_size, episode_length)` 的奖励数组，计算每个 episode 的折扣累计奖励。

```python
# 提示：
rewards = np.random.rand(32, 100)  # 32个episode，每个100步
gamma = 0.99
# 计算 G_t = r_t + γ*r_{t+1} + γ^2*r_{t+2} + ...
```

### 练习 3：独热编码
将离散动作 `[0, 2, 1, 3, 0]` 转换为独热编码（假设动作空间大小为 4）。

**期望输出**：
```
[[1, 0, 0, 0],
 [0, 0, 1, 0],
 [0, 1, 0, 0],
 [0, 0, 0, 1],
 [1, 0, 0, 0]]
```

---

## 11. 总结

本 Phase 学习了：
- ✅ NumPy 数组的创建与基本操作
- ✅ 多维数组的索引与切片
- ✅ 广播机制与向量化编程
- ✅ 随机数生成与统计函数
- ✅ 线性代数基础操作

**下一步（Phase 2）**：
学习 PyTorch Tensor，将 NumPy 的思想迁移到深度学习框架中，并引入自动微分机制。

---

## 参考资料

- [NumPy 官方文档](https://numpy.org/doc/stable/)
- [NumPy 广播机制详解](https://numpy.org/doc/stable/user/basics.broadcasting.html)
- [From Python to NumPy](https://www.labri.fr/perso/nrougier/from-python-to-numpy/)

