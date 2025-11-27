"""
Phase 7 Demo - 在自定义环境上训练
"""

from stable_baselines3 import PPO
from stable_baselines3.common.evaluation import evaluate_policy
import gymnasium as gym
from gymnasium import spaces
import numpy as np

print("=" * 60)
print("Phase 7: 在自定义环境上训练 RL 模型")
print("=" * 60)

# 定义自定义环境
class NumberAdjustmentEnv(gym.Env):
    def __init__(self, target=0.0):
        super().__init__()
        self.target = target
        self.action_space = spaces.Discrete(2)
        self.observation_space = spaces.Box(low=-10.0, high=10.0, shape=(1,), dtype=np.float32)
        self.current_value = None
        self.steps = 0
    
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_value = self.np_random.uniform(-5.0, 5.0)
        self.steps = 0
        return np.array([self.current_value - self.target], dtype=np.float32), {}
    
    def step(self, action):
        self.current_value += 1.0 if action == 1 else -1.0
        self.steps += 1
        
        distance = abs(self.current_value - self.target)
        reward = -distance
        
        # 奖励塑形
        if distance < 0.5:
            reward += 5.0
        
        terminated = distance < 0.2
        truncated = self.steps >= 20
        
        return np.array([self.current_value - self.target], dtype=np.float32), reward, terminated, truncated, {}

print("\n【训练自定义环境】")
env = NumberAdjustmentEnv()

model = PPO('MlpPolicy', env, verbose=0)
model.learn(total_timesteps=20000)

mean_reward, std_reward = evaluate_policy(model, env, n_eval_episodes=10)
print(f"平均奖励: {mean_reward:.2f} +/- {std_reward:.2f}")

print("\n演示完成！")

