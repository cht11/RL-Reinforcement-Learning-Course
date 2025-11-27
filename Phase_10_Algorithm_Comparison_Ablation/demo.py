"""
Phase 10 Demo - 算法对比与消融实验
"""

from stable_baselines3 import PPO, A2C, DQN
from stable_baselines3.common.evaluation import evaluate_policy
import gymnasium as gym
import matplotlib.pyplot as plt

print("=" * 60)
print("Phase 10: 算法对比与消融实验")
print("=" * 60)

env = gym.make('CartPole-v1')

print("\n【算法对比实验】")

algorithms = {
    'PPO': PPO,
    'A2C': A2C,
    'DQN': DQN
}

results = {}

for alg_name, AlgClass in algorithms.items():
    print(f"\n训练 {alg_name}...")
    model = AlgClass('MlpPolicy', env, verbose=0)
    model.learn(total_timesteps=20000)
    
    mean_reward, std_reward = evaluate_policy(model, env, n_eval_episodes=10)
    results[alg_name] = mean_reward
    print(f"  {alg_name} 平均奖励: {mean_reward:.2f} +/- {std_reward:.2f}")

print("\n【算法性能排名】")
sorted_results = sorted(results.items(), key=lambda x: x[1], reverse=True)
for i, (alg_name, reward) in enumerate(sorted_results, 1):
    print(f"  {i}. {alg_name}: {reward:.2f}")

env.close()

print("\n" + "=" * 60)
print("所有 10 个 Phase 演示完成！")
print("恭喜您完成了完整的强化学习学习项目！")
print("=" * 60)

