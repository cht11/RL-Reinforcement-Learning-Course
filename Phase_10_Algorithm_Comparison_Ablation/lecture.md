# Phase 10 — 算法替换与消融实验

## 学习目标

- 实现 PPO、A2C、SAC 的可切换框架
- 学习消融实验（Ablation Study）设计
- 构建统一的配置管理系统
- 进行算法性能对比

## 1. 算法工厂模式

```python
from stable_baselines3 import PPO, A2C, SAC

def create_model(algorithm_name, env, **kwargs):
    algorithms = {
        'PPO': PPO,
        'A2C': A2C,
        'SAC': SAC
    }
    return algorithms[algorithm_name]('MlpPolicy', env, **kwargs)

# 使用
model = create_model('PPO', env, learning_rate=3e-4)
```

## 2. 批量实验

```python
algorithms = ['PPO', 'A2C', 'DQN']
results = {}

for alg_name in algorithms:
    model = create_model(alg_name, env)
    model.learn(total_timesteps=50000)
    mean_reward = evaluate_policy(model, env, n_eval_episodes=10)[0]
    results[alg_name] = mean_reward

# 可视化对比
import matplotlib.pyplot as plt
plt.bar(results.keys(), results.values())
plt.ylabel('Mean Reward')
plt.title('Algorithm Comparison')
plt.show()
```

## 3. 消融实验

研究每个组件的贡献：

```python
# 基线
model_baseline = PPO('MlpPolicy', env, learning_rate=3e-4, gamma=0.99)

# 消融学习率
model_ablation1 = PPO('MlpPolicy', env, learning_rate=1e-4, gamma=0.99)

# 消融折扣因子
model_ablation2 = PPO('MlpPolicy', env, learning_rate=3e-4, gamma=0.95)

# 对比结果
```

## 参考资料

- [RL Zoo](https://github.com/DLR-RM/rl-baselines3-zoo)
- [Ablation Studies in RL](https://arxiv.org/abs/1906.01930)

