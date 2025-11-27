# Phase 8 — 实验追踪与可视化（TensorBoard）

## 学习目标

- 学习使用 TensorBoard 监控训练
- 记录训练曲线（reward、loss等）
- 对比不同算法与超参数
- 构建可复现的实验流程

## 1. TensorBoard 基础

```python
from stable_baselines3 import PPO
import gymnasium as gym

env = gym.make('CartPole-v1')
model = PPO('MlpPolicy', env, verbose=1, tensorboard_log="./tensorboard_logs/")
model.learn(total_timesteps=50000)

# 启动 TensorBoard
# tensorboard --logdir=./tensorboard_logs/
```

## 2. 自定义回调记录

```python
from stable_baselines3.common.callbacks import BaseCallback

class CustomCallback(BaseCallback):
    def _on_step(self):
        self.logger.record('custom_metric', self.training_env.get_attr('some_value')[0])
        return True

model.learn(total_timesteps=50000, callback=CustomCallback())
```

## 参考资料

- [TensorBoard 文档](https://www.tensorflow.org/tensorboard)
- [SB3 Callbacks](https://stable-baselines3.readthedocs.io/en/master/guide/callbacks.html)

