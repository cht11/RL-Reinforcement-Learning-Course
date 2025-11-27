# Phase 4 — 强化学习基础理论 + Gymnasium 入门

## 学习目标

- 深入理解马尔可夫决策过程（MDP）
- 掌握强化学习核心概念：state、action、reward、policy
- 学习 Gymnasium API 使用
- 运行经典环境（CartPole）
- 理解 observation space 和 action space

---

## 1. 强化学习基础理论

### 1.1 什么是强化学习？

强化学习是一种通过与环境交互来学习最优行为的机器学习范式。

**核心要素**：
- **Agent（智能体）**：学习者和决策者
- **Environment（环境）**：Agent 交互的对象
- **State（状态）**：环境的当前情况
- **Action（动作）**：Agent 的决策
- **Reward（奖励）**：环境对动作的反馈

**交互流程**：
```
Agent 观察 State → 选择 Action → Environment 返回 Reward 和新 State → 循环
```

### 1.2 马尔可夫决策过程（MDP）

强化学习问题可以形式化为 MDP，定义为五元组：**⟨S, A, P, R, γ⟩**

- **S**: 状态空间（State Space）
- **A**: 动作空间（Action Space）
- **P**: 状态转移概率 `P(s'|s, a)`
- **R**: 奖励函数 `R(s, a, s')`
- **γ**: 折扣因子 `γ ∈ [0, 1]`

**马尔可夫性质**：
```
P(s_{t+1} | s_t, a_t, s_{t-1}, ..., s_0) = P(s_{t+1} | s_t, a_t)
```

当前状态包含了做决策所需的所有信息。

### 1.3 核心概念

**Policy（策略）**：
- 定义：从状态到动作的映射 `π(a|s)`
- 确定性策略：`a = π(s)`
- 随机性策略：`π(a|s)` 是概率分布

**Return（回报）**：
```
G_t = r_t + γ·r_{t+1} + γ²·r_{t+2} + ... = Σ γ^k·r_{t+k}
```

**Value Function（价值函数）**：
- 状态价值：`V^π(s) = E[G_t | s_t=s, π]`
- 动作价值：`Q^π(s,a) = E[G_t | s_t=s, a_t=a, π]`

**Bellman Equation（贝尔曼方程）**：
```
V^π(s) = Σ_a π(a|s) Σ_{s'} P(s'|s,a) [R(s,a,s') + γ·V^π(s')]
```

---

## 2. Gymnasium 入门

### 2.1 安装

```bash
pip install gymnasium
```

### 2.2 基本使用

```python
import gymnasium as gym

# 创建环境
env = gym.make('CartPole-v1', render_mode='rgb_array')

# 重置环境
observation, info = env.reset(seed=42)
print(f"初始状态: {observation}")

# 交互循环
for step in range(100):
    # 随机选择动作
    action = env.action_space.sample()
    
    # 执行动作
    observation, reward, terminated, truncated, info = env.step(action)
    
    # 检查是否结束
    done = terminated or truncated
    if done:
        print(f"Episode 结束于第 {step+1} 步")
        observation, info = env.reset()

env.close()
```

### 2.3 核心 API

**env.reset()**：
- 重置环境到初始状态
- 返回：`(observation, info)`

**env.step(action)**：
- 执行一个动作
- 返回：`(observation, reward, terminated, truncated, info)`
  - `observation`: 新状态
  - `reward`: 奖励
  - `terminated`: 是否因达到终止条件结束
  - `truncated`: 是否因时间限制截断
  - `info`: 额外信息

---

## 3. 观察空间与动作空间

### 3.1 Space 类型

```python
import gymnasium as gym

env = gym.make('CartPole-v1')

print(f"观察空间: {env.observation_space}")
print(f"动作空间: {env.action_space}")
```

**常见 Space 类型**：

**Box（连续空间）**：
```python
# CartPole 的观察空间
Box([-4.8, -inf, -0.418, -inf], [4.8, inf, 0.418, inf], (4,), float32)
# 4维连续向量，每个维度有上下界
```

**Discrete（离散空间）**：
```python
# CartPole 的动作空间
Discrete(2)  # 两个离散动作：0 或 1
```

### 3.2 采样与检查

```python
# 随机采样
action = env.action_space.sample()
observation = env.observation_space.sample()

# 检查是否在空间内
is_valid = env.action_space.contains(action)
```

---

## 4. CartPole 环境详解

### 4.1 环境描述

**任务**：控制小车移动，使杆保持平衡。

**状态（4维）**：
- `position`: 小车位置 [-4.8, 4.8]
- `velocity`: 小车速度 [-∞, ∞]
- `angle`: 杆的角度 [-0.418, 0.418] rad (约 ±24°)
- `angular_velocity`: 杆的角速度 [-∞, ∞]

**动作（离散2个）**：
- `0`: 向左推
- `1`: 向右推

**奖励**：
- 每步 +1（杆保持平衡）

**终止条件**：
- 杆的角度 > ±12°
- 小车位置 > ±2.4
- 步数 > 500

**目标**：最大化累计奖励（即尽可能长时间保持平衡）。

### 4.2 随机策略性能

```python
import gymnasium as gym
import numpy as np

env = gym.make('CartPole-v1')
n_episodes = 100

episode_rewards = []

for episode in range(n_episodes):
    observation, info = env.reset()
    episode_reward = 0
    
    while True:
        # 随机策略
        action = env.action_space.sample()
        observation, reward, terminated, truncated, info = env.step(action)
        episode_reward += reward
        
        if terminated or truncated:
            break
    
    episode_rewards.append(episode_reward)

print(f"平均奖励: {np.mean(episode_rewards):.2f} ± {np.std(episode_rewards):.2f}")
```

**典型结果**：平均奖励约 20-25（远低于 500 的最大值）。

---

## 5. 其他经典环境

### 5.1 MountainCar

```python
env = gym.make('MountainCar-v0')
# 状态：[position, velocity]
# 动作：[左, 不动, 右]
# 目标：到达山顶
```

### 5.2 LunarLander

```python
env = gym.make('LunarLander-v2')
# 状态：8维（位置、速度、角度等）
# 动作：4个离散动作（引擎控制）
# 目标：安全着陆
```

### 5.3 Pendulum

```python
env = gym.make('Pendulum-v1')
# 状态：[cos(θ), sin(θ), angular_velocity]
# 动作：连续值（扭矩）
# 目标：保持倒立
```

---

## 6. 完整 Episode 示例

```python
import gymnasium as gym
import numpy as np

def run_episode(env, policy=None):
    """运行一个 episode"""
    observation, info = env.reset()
    episode_data = {
        'observations': [observation],
        'actions': [],
        'rewards': [],
    }
    
    while True:
        # 选择动作
        if policy is None:
            action = env.action_space.sample()  # 随机策略
        else:
            action = policy(observation)
        
        # 执行动作
        observation, reward, terminated, truncated, info = env.step(action)
        
        # 记录数据
        episode_data['observations'].append(observation)
        episode_data['actions'].append(action)
        episode_data['rewards'].append(reward)
        
        if terminated or truncated:
            break
    
    # 计算累计奖励
    total_reward = sum(episode_data['rewards'])
    return episode_data, total_reward

# 使用示例
env = gym.make('CartPole-v1')
data, reward = run_episode(env)
print(f"Episode 长度: {len(data['rewards'])}")
print(f"累计奖励: {reward}")
```

---

## 7. 简单启发式策略

### 7.1 基于角度的策略

```python
def angle_based_policy(observation):
    """基于杆的角度选择动作"""
    angle = observation[2]  # 第3个元素是角度
    
    if angle > 0:
        return 1  # 向右推
    else:
        return 0  # 向左推

# 测试
env = gym.make('CartPole-v1')
data, reward = run_episode(env, policy=angle_based_policy)
print(f"启发式策略奖励: {reward}")
```

这个简单策略通常能获得 40-100 的奖励，优于随机策略。

---

## 8. 可视化环境

### 8.1 使用 render

```python
env = gym.make('CartPole-v1', render_mode='human')
observation, info = env.reset()

for _ in range(200):
    action = env.action_space.sample()
    observation, reward, terminated, truncated, info = env.step(action)
    
    if terminated or truncated:
        observation, info = env.reset()

env.close()
```

### 8.2 保存为视频

```python
from gymnasium.wrappers import RecordVideo

env = gym.make('CartPole-v1', render_mode='rgb_array')
env = RecordVideo(env, video_folder='./videos', episode_trigger=lambda x: True)

observation, info = env.reset()
for _ in range(100):
    action = env.action_space.sample()
    observation, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        break

env.close()
```

---

## 9. 练习题

### 练习 1：环境探索
探索 `MountainCar-v0` 环境，打印其观察空间、动作空间，并运行 10 个 episode，记录平均奖励。

### 练习 2：改进启发式策略
改进 CartPole 的启发式策略，考虑小车的位置和速度，看能否达到更高奖励。

### 练习 3：数据统计
运行 100 个 CartPole episode，绘制奖励分布直方图，分析随机策略的性能。

---

## 10. 总结

本 Phase 学习了：
- ✅ 强化学习基础理论（MDP、Policy、Value）
- ✅ Gymnasium API 使用
- ✅ 观察空间与动作空间
- ✅ CartPole 环境详解
- ✅ 简单策略实现

**关键概念**：
- MDP 五元组：⟨S, A, P, R, γ⟩
- `env.reset()` 和 `env.step()`
- `observation_space` 和 `action_space`
- Episode、Reward、Return

**下一步（Phase 5）**：
学习如何创建自定义 Gymnasium 环境，为特定问题设计 RL 任务。

---

## 参考资料

- [Sutton & Barto: RL Book - Chapter 3 (MDP)](http://incompleteideas.net/book/the-book.html)
- [Gymnasium 官方文档](https://gymnasium.farama.org/)
- [OpenAI Spinning Up: RL Intro](https://spinningup.openai.com/en/latest/spinningup/rl_intro.html)

