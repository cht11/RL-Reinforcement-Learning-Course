"""
Phase 8 Demo - 实验追踪与可视化
"""

from stable_baselines3 import PPO
import gymnasium as gym

print("=" * 60)
print("Phase 8: 实验追踪与可视化")
print("=" * 60)

print("\n【使用 TensorBoard 记录训练】")

env = gym.make('CartPole-v1')

model = PPO('MlpPolicy', env, verbose=1, tensorboard_log="./tensorboard_logs/")
print("开始训练，日志将保存到 ./tensorboard_logs/")
model.learn(total_timesteps=20000)

print("\n训练完成！")
print("使用以下命令查看日志:")
print("  tensorboard --logdir=./tensorboard_logs/")
print("然后在浏览器访问: http://localhost:6006")

print("\n演示完成！")

