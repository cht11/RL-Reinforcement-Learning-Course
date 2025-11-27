"""
Phase 4 Demo - 强化学习基础 + Gymnasium
演示 Gymnasium 环境的基本使用
"""

import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt

print("=" * 60)
print("Phase 4: 强化学习基础与 Gymnasium")
print("=" * 60)

# ============================================================
# 1. 创建环境
# ============================================================
print("\n【1. 创建 CartPole 环境】")
env = gym.make('CartPole-v1')

print(f"环境: CartPole-v1")
print(f"观察空间: {env.observation_space}")
print(f"动作空间: {env.action_space}")
print(f"观察空间维度: {env.observation_space.shape}")
print(f"动作数量: {env.action_space.n}")

# ============================================================
# 2. 基本交互
# ============================================================
print("\n【2. 基本交互流程】")
observation, info = env.reset(seed=42)
print(f"初始观察: {observation}")
print(f"初始信息: {info}")

# 执行几步
for step in range(5):
    action = env.action_space.sample()
    observation, reward, terminated, truncated, info = env.step(action)
    print(f"  步骤 {step+1}: 动作={action}, 奖励={reward}, 结束={terminated or truncated}")
    
    if terminated or truncated:
        print("  Episode 提前结束")
        break

# ============================================================
# 3. 随机策略性能
# ============================================================
print("\n【3. 随机策略性能测试】")
n_episodes = 100
episode_rewards = []

for episode in range(n_episodes):
    observation, info = env.reset()
    episode_reward = 0
    
    while True:
        action = env.action_space.sample()
        observation, reward, terminated, truncated, info = env.step(action)
        episode_reward += reward
        
        if terminated or truncated:
            break
    
    episode_rewards.append(episode_reward)

print(f"运行 {n_episodes} 个 episode")
print(f"平均奖励: {np.mean(episode_rewards):.2f}")
print(f"标准差: {np.std(episode_rewards):.2f}")
print(f"最大奖励: {np.max(episode_rewards):.0f}")
print(f"最小奖励: {np.min(episode_rewards):.0f}")

# ============================================================
# 4. 简单启发式策略
# ============================================================
print("\n【4. 基于角度的启发式策略】")

def angle_based_policy(observation):
    """根据杆的角度选择动作"""
    angle = observation[2]
    return 1 if angle > 0 else 0

heuristic_rewards = []

for episode in range(100):
    observation, info = env.reset()
    episode_reward = 0
    
    while True:
        action = angle_based_policy(observation)
        observation, reward, terminated, truncated, info = env.step(action)
        episode_reward += reward
        
        if terminated or truncated:
            break
    
    heuristic_rewards.append(episode_reward)

print(f"启发式策略平均奖励: {np.mean(heuristic_rewards):.2f}")
print(f"改进: {np.mean(heuristic_rewards) - np.mean(episode_rewards):.2f}")

# ============================================================
# 5. Episode 轨迹分析
# ============================================================
print("\n【5. Episode 轨迹分析】")

observation, info = env.reset(seed=123)
trajectory = {
    'positions': [],
    'angles': [],
    'rewards': []
}

for step in range(100):
    action = angle_based_policy(observation)
    observation, reward, terminated, truncated, info = env.step(action)
    
    trajectory['positions'].append(observation[0])
    trajectory['angles'].append(observation[2])
    trajectory['rewards'].append(reward)
    
    if terminated or truncated:
        break

print(f"Episode 长度: {len(trajectory['rewards'])}")
print(f"累计奖励: {sum(trajectory['rewards'])}")
print(f"位置范围: [{min(trajectory['positions']):.2f}, {max(trajectory['positions']):.2f}]")
print(f"角度范围: [{min(trajectory['angles']):.2f}, {max(trajectory['angles']):.2f}]")

# ============================================================
# 6. 探索其他环境
# ============================================================
print("\n【6. 探索其他 Gymnasium 环境】")

envs_to_test = [
    'MountainCar-v0',
    'Acrobot-v1',
]

for env_name in envs_to_test:
    try:
        test_env = gym.make(env_name)
        print(f"\n{env_name}:")
        print(f"  观察空间: {test_env.observation_space}")
        print(f"  动作空间: {test_env.action_space}")
        
        # 运行一个episode
        obs, info = test_env.reset()
        total_reward = 0
        for _ in range(200):
            action = test_env.action_space.sample()
            obs, reward, terminated, truncated, info = test_env.step(action)
            total_reward += reward
            if terminated or truncated:
                break
        print(f"  随机策略奖励: {total_reward:.2f}")
        test_env.close()
    except Exception as e:
        print(f"{env_name}: 无法加载 ({e})")

# ============================================================
# 7. Space 类型探索
# ============================================================
print("\n【7. Space 类型探索】")

from gymnasium.spaces import Box, Discrete

print(f"CartPole 观察空间类型: {type(env.observation_space)}")
print(f"CartPole 动作空间类型: {type(env.action_space)}")

# 采样
print(f"\n随机观察样本: {env.observation_space.sample()}")
print(f"随机动作样本: {env.action_space.sample()}")

# 检查有效性
valid_obs = np.array([0.0, 0.0, 0.0, 0.0])
invalid_obs = np.array([10.0, 0.0, 0.0, 0.0])

print(f"\n观察 {valid_obs} 有效: {env.observation_space.contains(valid_obs)}")
print(f"观察 {invalid_obs} 有效: {env.observation_space.contains(invalid_obs)}")

env.close()

# ============================================================
# 总结
# ============================================================
print("\n" + "=" * 60)
print("演示完成！")
print("本 Demo 涵盖了：")
print("- Gymnasium 环境创建与交互")
print("- 随机策略与启发式策略对比")
print("- Episode 轨迹分析")
print("- 观察空间与动作空间探索")
print("=" * 60)

