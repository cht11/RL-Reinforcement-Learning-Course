# Phase 7 — 在自定义环境上训练 RL 模型

## 学习目标

- 将 SB3 应用于自定义环境
- 学习奖励塑形（Reward Shaping）
- 理解策略网络架构的影响
- 进行参数调优
- 分析训练稳定性

## 1. 在自定义环境上使用 SB3

```python
from stable_baselines3 import PPO
from custom_env import NumberAdjustmentEnv

env = NumberAdjustmentEnv(target=0.0)
model = PPO('MlpPolicy', env, verbose=1)
model.learn(total_timesteps=50000)

# 评估
obs, info = env.reset()
for _ in range(100):
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        break
```

## 2. 自定义策略网络

```python
import torch.nn as nn
from stable_baselines3 import PPO

policy_kwargs = dict(
    net_arch=[dict(pi=[64, 64], vf=[64, 64])]
)

model = PPO('MlpPolicy', env, policy_kwargs=policy_kwargs, verbose=1)
```

## 3. 奖励塑形

改进稀疏奖励：

```python
def shaped_reward(self, action):
    # 原始奖励
    distance = abs(self.current_value - self.target)
    reward = -distance
    
    # 添加塑形奖励
    if distance < 0.5:
        reward += 10.0  # 接近目标的额外奖励
    
    return reward
```

## 参考资料

- [SB3 自定义策略](https://stable-baselines3.readthedocs.io/en/master/guide/custom_policy.html)

