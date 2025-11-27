# Phase 9 — 组合所有工具构建完整 RL 项目

## 学习目标

- 从零搭建完整 RL 项目
- 整合自定义环境、策略、训练、监控
- 实现完整的训练-评估流程
- 构建可扩展的项目结构

## 1. 项目结构设计

```
rl_project/
├── config/
│   └── config.yaml          # 配置文件
├── envs/
│   └── custom_env.py        # 自定义环境
├── models/
│   └── saved_models/        # 保存的模型
├── logs/
│   └── tensorboard/         # TensorBoard 日志
├── train.py                 # 训练脚本
├── evaluate.py              # 评估脚本
├── visualize.py             # 可视化脚本
└── requirements.txt
```

## 2. 配置文件（YAML）

```yaml
env:
  name: "CustomEnv-v0"
  target: 0.0
  max_steps: 20

algorithm:
  name: "PPO"
  policy: "MlpPolicy"
  learning_rate: 0.0003
  n_steps: 2048
  batch_size: 64

training:
  total_timesteps: 100000
  save_freq: 10000
  eval_freq: 5000
```

## 3. 统一训练脚本

```python
import yaml
from stable_baselines3 import PPO
from envs.custom_env import CustomEnv

with open('config/config.yaml', 'r') as f:
    config = yaml.safe_load(f)

env = CustomEnv(**config['env'])
model = PPO(**config['algorithm'], env=env, tensorboard_log='./logs/')
model.learn(total_timesteps=config['training']['total_timesteps'])
model.save(f"models/{config['algorithm']['name']}_final")
```

## 参考资料

- [RL Project Template](https://github.com/DLR-RM/rl-baselines3-zoo)

