# Phase 6 — Stable-Baselines3 基础使用

## 学习目标

- 掌握 Stable-Baselines3（SB3）的安装与配置
- 学习使用 PPO、DQN 等算法
- 理解 `model.learn()` 与 `model.predict()`
- 学会模型保存与加载
- 在 CartPole 上训练智能体

---

## 1. Stable-Baselines3 简介

SB3 是一个高质量的强化学习算法库，基于 PyTorch 实现。

**优势**：
- 实现了多种经典 RL 算法
- API 简洁易用
- 文档完善，社区活跃
- 支持自定义环境

**支持的算法**：
- **On-policy**: PPO, A2C
- **Off-policy**: DQN, SAC, TD3
- **Multi-process**: SubprocVecEnv

---

## 2. 基本使用流程

### 2.1 训练模型

```python
from stable_baselines3 import PPO
import gymnasium as gym

# 创建环境
env = gym.make('CartPole-v1')

# 创建模型
model = PPO('MlpPolicy', env, verbose=1)

# 训练
model.learn(total_timesteps=10000)

# 保存
model.save("ppo_cartpole")
```

### 2.2 加载和评估

```python
# 加载模型
model = PPO.load("ppo_cartpole")

# 评估
obs, info = env.reset()
for _ in range(1000):
    action, _states = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        obs, info = env.reset()
```

---

## 3. 主要算法

### 3.1 PPO（Proximal Policy Optimization）

最常用的 on-policy 算法。

```python
from stable_baselines3 import PPO

model = PPO(
    'MlpPolicy',
    env,
    learning_rate=3e-4,
    n_steps=2048,
    batch_size=64,
    n_epochs=10,
    gamma=0.99,
    verbose=1
)

model.learn(total_timesteps=50000)
```

**优点**：
- 稳定性好
- 适用范围广
- 易于调参

### 3.2 DQN（Deep Q-Network）

经典的 off-policy 算法，适用于离散动作空间。

```python
from stable_baselines3 import DQN

model = DQN(
    'MlpPolicy',
    env,
    learning_rate=1e-4,
    buffer_size=100000,
    learning_starts=1000,
    batch_size=32,
    gamma=0.99,
    verbose=1
)

model.learn(total_timesteps=50000)
```

### 3.3 SAC（Soft Actor-Critic）

适用于连续动作空间的 off-policy 算法。

```python
from stable_baselines3 import SAC

# 需要连续动作空间的环境
env = gym.make('Pendulum-v1')

model = SAC(
    'MlpPolicy',
    env,
    learning_rate=3e-4,
    buffer_size=300000,
    batch_size=256,
    verbose=1
)

model.learn(total_timesteps=50000)
```

---

## 4. Policy 类型

### 4.1 MlpPolicy

默认的多层感知机策略。

```python
model = PPO('MlpPolicy', env)
```

### 4.2 CnnPolicy

卷积神经网络策略（用于图像输入）。

```python
model = PPO('CnnPolicy', env)
```

### 4.3 MultiInputPolicy

多输入策略（用于字典观察空间）。

```python
model = PPO('MultiInputPolicy', env)
```

---

## 5. 完整训练示例

```python
from stable_baselines3 import PPO
from stable_baselines3.common.evaluation import evaluate_policy
import gymnasium as gym

# 创建环境
env = gym.make('CartPole-v1')

# 创建模型
model = PPO(
    'MlpPolicy',
    env,
    learning_rate=3e-4,
    n_steps=2048,
    batch_size=64,
    verbose=1
)

# 训练前评估
mean_reward, std_reward = evaluate_policy(model, env, n_eval_episodes=10)
print(f"训练前: {mean_reward:.2f} +/- {std_reward:.2f}")

# 训练
model.learn(total_timesteps=50000)

# 训练后评估
mean_reward, std_reward = evaluate_policy(model, env, n_eval_episodes=10)
print(f"训练后: {mean_reward:.2f} +/- {std_reward:.2f}")

# 保存模型
model.save("ppo_cartpole_final")

env.close()
```

---

## 6. 模型预测

### 6.1 确定性预测

```python
obs, info = env.reset()
action, _states = model.predict(obs, deterministic=True)
```

### 6.2 随机性预测

```python
action, _states = model.predict(obs, deterministic=False)
```

### 6.3 批量预测

```python
import numpy as np

obs_batch = np.array([env.observation_space.sample() for _ in range(10)])
actions, _states = model.predict(obs_batch)
```

---

## 7. 超参数调优

### 7.1 学习率

```python
# 较大学习率：收敛快，但可能不稳定
model = PPO('MlpPolicy', env, learning_rate=1e-3)

# 较小学习率：稳定，但收敛慢
model = PPO('MlpPolicy', env, learning_rate=1e-5)
```

### 7.2 折扣因子 γ

```python
# γ 接近 1：更重视长期奖励
model = PPO('MlpPolicy', env, gamma=0.99)

# γ 较小：更重视即时奖励
model = PPO('MlpPolicy', env, gamma=0.9)
```

### 7.3 批大小

```python
# 较大批量：训练稳定，但可能过拟合
model = PPO('MlpPolicy', env, batch_size=128)

# 较小批量：随机性大，泛化能力强
model = PPO('MlpPolicy', env, batch_size=32)
```

---

## 8. 回调函数（Callbacks）

用于训练过程中的监控和控制。

### 8.1 CheckpointCallback

定期保存模型。

```python
from stable_baselines3.common.callbacks import CheckpointCallback

checkpoint_callback = CheckpointCallback(
    save_freq=10000,
    save_path='./models/',
    name_prefix='ppo_model'
)

model.learn(total_timesteps=100000, callback=checkpoint_callback)
```

### 8.2 EvalCallback

定期评估模型。

```python
from stable_baselines3.common.callbacks import EvalCallback

eval_callback = EvalCallback(
    env,
    best_model_save_path='./logs/',
    log_path='./logs/',
    eval_freq=5000,
    n_eval_episodes=10
)

model.learn(total_timesteps=100000, callback=eval_callback)
```

---

## 9. 练习题

### 练习 1：算法对比
在 CartPole 上分别训练 PPO、DQN，比较收敛速度和最终性能。

### 练习 2：超参数搜索
尝试不同的学习率（1e-3, 3e-4, 1e-4），找到最佳配置。

### 练习 3：MountainCar 挑战
使用 SB3 解决 MountainCar-v0 环境（提示：可能需要更多时间步）。

---

## 10. 总结

本 Phase 学习了：
- ✅ Stable-Baselines3 基本使用
- ✅ PPO、DQN、SAC 算法
- ✅ 模型训练、保存、加载
- ✅ 策略评估与预测
- ✅ 回调函数与监控

**关键 API**：
- `model.learn(total_timesteps)`
- `model.predict(obs, deterministic)`
- `model.save()` / `model.load()`
- `evaluate_policy(model, env)`

**下一步（Phase 7）**：
将 SB3 应用于自定义环境，探索奖励塑形和网络架构修改。

---

## 参考资料

- [Stable-Baselines3 文档](https://stable-baselines3.readthedocs.io/)
- [SB3 示例代码](https://github.com/DLR-RM/stable-baselines3)
- [RL Zoo](https://github.com/DLR-RM/rl-baselines3-zoo)

