"""
Phase 6 Demo - Stable-Baselines3 基础
演示使用 SB3 训练 RL 智能体
"""

from stable_baselines3 import PPO, DQN
from stable_baselines3.common.evaluation import evaluate_policy
import gymnasium as gym
import numpy as np

print("=" * 60)
print("Phase 6: Stable-Baselines3 基础使用")
print("=" * 60)

# ============================================================
# 1. 使用 PPO 训练 CartPole
# ============================================================
print("\n【1. PPO 训练 CartPole】")

env = gym.make('CartPole-v1')

# 训练前评估随机策略
print("训练前评估随机策略...")
random_rewards = []
for _ in range(10):
    obs, info = env.reset()
    episode_reward = 0
    while True:
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        episode_reward += reward
        if terminated or truncated:
            break
    random_rewards.append(episode_reward)

print(f"随机策略平均奖励: {np.mean(random_rewards):.2f}")

# 创建 PPO 模型
print("\n创建 PPO 模型...")
model = PPO('MlpPolicy', env, verbose=0)

# 训练
print("开始训练 (20000 时间步)...")
model.learn(total_timesteps=20000)

# 评估训练后的模型
print("\n评估训练后的模型...")
mean_reward, std_reward = evaluate_policy(model, env, n_eval_episodes=10)
print(f"PPO 平均奖励: {mean_reward:.2f} +/- {std_reward:.2f}")

# 保存模型
model.save("/tmp/ppo_cartpole")
print("模型已保存到: /tmp/ppo_cartpole.zip")

# ============================================================
# 2. 加载模型并测试
# ============================================================
print("\n【2. 加载模型并测试】")

loaded_model = PPO.load("/tmp/ppo_cartpole")
print("模型加载成功")

# 运行一个 episode
obs, info = env.reset()
episode_reward = 0
steps = 0

print("运行测试 episode:")
while steps < 500:
    action, _states = loaded_model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)
    episode_reward += reward
    steps += 1
    
    if terminated or truncated:
        break

print(f"  Episode 长度: {steps}")
print(f"  累计奖励: {episode_reward}")

# ============================================================
# 3. 使用 DQN 训练
# ============================================================
print("\n【3. DQN 训练 CartPole】")

env = gym.make('CartPole-v1')
dqn_model = DQN('MlpPolicy', env, verbose=0, learning_starts=1000)

print("开始训练 DQN (20000 时间步)...")
dqn_model.learn(total_timesteps=20000)

mean_reward, std_reward = evaluate_policy(dqn_model, env, n_eval_episodes=10)
print(f"DQN 平均奖励: {mean_reward:.2f} +/- {std_reward:.2f}")

# ============================================================
# 4. 算法对比
# ============================================================
print("\n【4. 算法性能对比】")
print(f"随机策略:  {np.mean(random_rewards):.2f}")
print(f"PPO:       {mean_reward:.2f} (最后评估的DQN)")
print(f"训练后智能体显著优于随机策略!")

# ============================================================
# 5. 超参数示例
# ============================================================
print("\n【5. 自定义超参数】")

custom_model = PPO(
    'MlpPolicy',
    env,
    learning_rate=1e-3,
    n_steps=2048,
    batch_size=64,
    n_epochs=10,
    gamma=0.99,
    verbose=0
)

print("自定义超参数模型创建成功")
print(f"  学习率: 1e-3")
print(f"  批大小: 64")
print(f"  折扣因子: 0.99")

env.close()

# ============================================================
# 总结
# ============================================================
print("\n" + "=" * 60)
print("演示完成！")
print("本 Demo 涵盖了：")
print("- PPO 和 DQN 算法训练")
print("- 模型保存与加载")
print("- 策略评估")
print("- 超参数配置")
print("=" * 60)

