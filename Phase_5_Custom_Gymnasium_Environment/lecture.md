# Phase 5 — 自定义 Gymnasium 环境

## 学习目标

- 掌握 `gym.Env` 的继承与实现
- 理解 `step()`、`reset()`、`render()` 方法
- 学习定义 `observation_space` 和 `action_space`
- 构建简单的自定义环境
- 理解环境设计对 RL 的影响

---

## 1. Gymnasium 环境结构

一个标准的 Gymnasium 环境需要继承 `gym.Env` 并实现以下方法：

```python
import gymnasium as gym
from gymnasium import spaces

class CustomEnv(gym.Env):
    def __init__(self):
        super().__init__()
        # 定义动作空间和观察空间
        self.action_space = spaces.Discrete(2)
        self.observation_space = spaces.Box(low=0, high=1, shape=(4,), dtype=np.float32)
    
    def reset(self, seed=None, options=None):
        # 重置环境到初始状态
        super().reset(seed=seed)
        observation = ...
        info = {}
        return observation, info
    
    def step(self, action):
        # 执行动作，返回新状态、奖励等
        observation = ...
        reward = ...
        terminated = ...
        truncated = ...
        info = {}
        return observation, reward, terminated, truncated, info
```

---

## 2. 示例：数值调节环境

### 2.1 环境描述

**任务**：将一个数字从初始值调节到目标值。

**状态**：当前数值（单个浮点数）
**动作**：增加（+1）或减少（-1）
**奖励**：越接近目标奖励越高
**终止**：达到目标或超过最大步数

### 2.2 实现

```python
import gymnasium as gym
from gymnasium import spaces
import numpy as np

class NumberAdjustmentEnv(gym.Env):
    """数值调节环境"""
    
    def __init__(self, target=0.0, max_steps=20):
        super().__init__()
        
        self.target = target
        self.max_steps = max_steps
        
        # 动作空间：0=减少，1=增加
        self.action_space = spaces.Discrete(2)
        
        # 观察空间：当前值和目标值的差距
        self.observation_space = spaces.Box(
            low=-10.0, high=10.0, shape=(1,), dtype=np.float32
        )
        
        self.current_value = None
        self.steps = 0
    
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        # 随机初始值
        self.current_value = self.np_random.uniform(-5.0, 5.0)
        self.steps = 0
        
        observation = np.array([self.current_value - self.target], dtype=np.float32)
        info = {}
        return observation, info
    
    def step(self, action):
        # 执行动作
        if action == 0:  # 减少
            self.current_value -= 1.0
        elif action == 1:  # 增加
            self.current_value += 1.0
        
        self.steps += 1
        
        # 计算奖励（越接近目标奖励越高）
        distance = abs(self.current_value - self.target)
        reward = -distance
        
        # 检查终止条件
        terminated = distance < 0.5  # 足够接近目标
        truncated = self.steps >= self.max_steps
        
        observation = np.array([self.current_value - self.target], dtype=np.float32)
        info = {'distance': distance}
        
        return observation, reward, terminated, truncated, info
```

### 2.3 使用示例

```python
env = NumberAdjustmentEnv(target=0.0)
observation, info = env.reset()

for step in range(20):
    action = env.action_space.sample()
    observation, reward, terminated, truncated, info = env.step(action)
    print(f"步骤 {step+1}: 动作={action}, 奖励={reward:.2f}, 距离={info['distance']:.2f}")
    
    if terminated or truncated:
        break
```

---

## 3. Space 类型详解

### 3.1 Discrete（离散空间）

```python
from gymnasium.spaces import Discrete

# n个离散值：0, 1, 2, ..., n-1
action_space = Discrete(4)

# 采样
action = action_space.sample()  # 返回 0-3 之间的整数
```

### 3.2 Box（连续空间）

```python
from gymnasium.spaces import Box

# 1维连续空间 [-1, 1]
space = Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)

# 多维连续空间
space = Box(low=-np.inf, high=np.inf, shape=(4,), dtype=np.float32)

# 不同维度不同范围
space = Box(low=np.array([0, -1]), high=np.array([1, 1]), dtype=np.float32)
```

### 3.3 MultiDiscrete

```python
from gymnasium.spaces import MultiDiscrete

# 两个独立的离散变量
space = MultiDiscrete([3, 4])  # 第一个变量0-2，第二个0-3
```

### 3.4 Dict

```python
from gymnasium.spaces import Dict

# 字典形式的观察空间
space = Dict({
    'image': Box(low=0, high=255, shape=(64, 64, 3), dtype=np.uint8),
    'position': Box(low=-10, high=10, shape=(2,), dtype=np.float32)
})
```

---

## 4. 奖励函数设计

奖励函数是 RL 的核心，直接影响学习效果。

### 4.1 密集奖励 vs 稀疏奖励

**密集奖励**：
```python
# 每步都给予反馈
reward = -distance_to_goal
```

**稀疏奖励**：
```python
# 只在达成目标时给予奖励
reward = 1.0 if reached_goal else 0.0
```

**权衡**：
- 密集奖励：学习快，但可能导致局部最优
- 稀疏奖励：学习慢，但目标更明确

### 4.2 奖励塑形（Reward Shaping）

添加额外的引导信号：

```python
# 原始奖励：到达目标 +100
# 塑形奖励：每步接近目标 +小奖励
reward = 0
if reached_goal:
    reward = 100
else:
    # 鼓励接近目标
    current_distance = distance_to_goal(state)
    previous_distance = distance_to_goal(previous_state)
    reward = previous_distance - current_distance  # 接近则为正
```

---

## 5. 完整示例：网格世界

### 5.1 环境描述

**任务**：在 5x5 网格中从起点移动到终点。

**状态**：(x, y) 坐标
**动作**：上下左右
**奖励**：到达终点 +10，每步 -0.1，撞墙 -1
**终止**：到达终点

### 5.2 实现

```python
class GridWorldEnv(gym.Env):
    def __init__(self, grid_size=5):
        super().__init__()
        
        self.grid_size = grid_size
        self.action_space = spaces.Discrete(4)  # 上下左右
        self.observation_space = spaces.Box(
            low=0, high=grid_size-1, shape=(2,), dtype=np.int32
        )
        
        self.start_pos = np.array([0, 0])
        self.goal_pos = np.array([grid_size-1, grid_size-1])
        self.agent_pos = None
        self.steps = 0
    
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.agent_pos = self.start_pos.copy()
        self.steps = 0
        return self.agent_pos.astype(np.int32), {}
    
    def step(self, action):
        self.steps += 1
        
        # 移动：0=上, 1=下, 2=左, 3=右
        new_pos = self.agent_pos.copy()
        if action == 0:  # 上
            new_pos[1] += 1
        elif action == 1:  # 下
            new_pos[1] -= 1
        elif action == 2:  # 左
            new_pos[0] -= 1
        elif action == 3:  # 右
            new_pos[0] += 1
        
        # 检查边界
        if self._is_valid_pos(new_pos):
            self.agent_pos = new_pos
            reward = -0.1  # 移动惩罚
        else:
            reward = -1.0  # 撞墙惩罚
        
        # 检查是否到达终点
        terminated = np.array_equal(self.agent_pos, self.goal_pos)
        if terminated:
            reward = 10.0
        
        truncated = self.steps >= 100
        
        return self.agent_pos.astype(np.int32), reward, terminated, truncated, {}
    
    def _is_valid_pos(self, pos):
        return 0 <= pos[0] < self.grid_size and 0 <= pos[1] < self.grid_size
```

---

## 6. 环境注册

将自定义环境注册到 Gymnasium：

```python
from gymnasium.envs.registration import register

register(
    id='NumberAdjustment-v0',
    entry_point='your_module:NumberAdjustmentEnv',
    max_episode_steps=20,
)

# 使用
env = gym.make('NumberAdjustment-v0')
```

---

## 7. 练习题

### 练习 1：扩展数值调节环境
为 `NumberAdjustmentEnv` 添加更精细的动作（+0.5, -0.5），观察训练难度的变化。

### 练习 2：创建连续动作环境
实现一个连续动作版本的数值调节环境，动作空间为 `Box(-1, 1, (1,))`。

### 练习 3：网格世界可视化
为 `GridWorldEnv` 实现 `render()` 方法，用 matplotlib 可视化当前状态。

---

## 8. 总结

本 Phase 学习了：
- ✅ 自定义 Gymnasium 环境的结构
- ✅ `step()` 和 `reset()` 方法的实现
- ✅ 观察空间与动作空间的定义
- ✅ 奖励函数设计
- ✅ 完整的自定义环境示例

**关键概念**：
- 继承 `gym.Env`
- `observation_space` 和 `action_space`
- 奖励塑形（Reward Shaping）
- 密集奖励 vs 稀疏奖励

**下一步（Phase 6）**：
学习使用 Stable-Baselines3 训练自定义环境，体验现代 RL 算法的威力。

---

## 参考资料

- [Gymnasium 自定义环境教程](https://gymnasium.farama.org/tutorials/gymnasium_basics/environment_creation/)
- [Reward Shaping](https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/NgHaradaRussell-shaping-ICML1999.pdf)

