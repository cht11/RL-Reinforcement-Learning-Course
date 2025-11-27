"""
Phase 9 Demo - 完整 RL 项目
"""

from stable_baselines3 import PPO
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.callbacks import EvalCallback
import gymnasium as gym
from gymnasium import spaces
import numpy as np

print("=" * 60)
print("Phase 9: 完整 RL 项目")
print("=" * 60)

# 自定义环境
class CompleteEnv(gym.Env):
    def __init__(self):
        super().__init__()
        self.action_space = spaces.Discrete(2)
        self.observation_space = spaces.Box(low=-5.0, high=5.0, shape=(2,), dtype=np.float32)
        self.state = None
    
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.state = self.np_random.uniform(-3, 3, size=2)
        return self.state.astype(np.float32), {}
    
    def step(self, action):
        self.state += (1 if action == 1 else -1) * 0.5
        reward = -np.linalg.norm(self.state)
        terminated = np.linalg.norm(self.state) < 0.5
        return self.state.astype(np.float32), reward, terminated, False, {}

print("\n【完整训练流程】")
env = CompleteEnv()

# 创建评估回调
eval_callback = EvalCallback(env, eval_freq=5000, verbose=0)

# 训练
model = PPO('MlpPolicy', env, verbose=0, tensorboard_log="./logs/")
model.learn(total_timesteps=20000, callback=eval_callback)

# 评估
mean_reward, std_reward = evaluate_policy(model, env, n_eval_episodes=10)
print(f"最终性能: {mean_reward:.2f} +/- {std_reward:.2f}")

# 保存
model.save("/tmp/complete_model")
print("模型已保存")

print("\n完整项目演示完成！")

