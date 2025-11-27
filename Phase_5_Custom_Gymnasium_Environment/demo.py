"""
Phase 5 Demo - 自定义 Gymnasium 环境
演示如何创建自定义 RL 环境
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np

print("=" * 60)
print("Phase 5: 自定义 Gymnasium 环境")
print("=" * 60)

# ============================================================
# 1. 简单数值调节环境
# ============================================================
print("\n【1. 数值调节环境】")

class NumberAdjustmentEnv(gym.Env):
    """将数字调节到目标值"""
    
    def __init__(self, target=0.0, max_steps=20):
        super().__init__()
        self.target = target
        self.max_steps = max_steps
        
        self.action_space = spaces.Discrete(2)  # 0=减少, 1=增加
        self.observation_space = spaces.Box(
            low=-10.0, high=10.0, shape=(1,), dtype=np.float32
        )
        
        self.current_value = None
        self.steps = 0
    
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_value = self.np_random.uniform(-5.0, 5.0)
        self.steps = 0
        return np.array([self.current_value - self.target], dtype=np.float32), {}
    
    def step(self, action):
        if action == 0:
            self.current_value -= 1.0
        else:
            self.current_value += 1.0
        
        self.steps += 1
        distance = abs(self.current_value - self.target)
        reward = -distance
        
        terminated = distance < 0.5
        truncated = self.steps >= self.max_steps
        
        observation = np.array([self.current_value - self.target], dtype=np.float32)
        info = {'distance': distance, 'value': self.current_value}
        
        return observation, reward, terminated, truncated, info

# 测试环境
env = NumberAdjustmentEnv(target=0.0)
print(f"观察空间: {env.observation_space}")
print(f"动作空间: {env.action_space}")

observation, info = env.reset(seed=42)
print(f"\n初始观察: {observation}")

print("\n运行一个 episode:")
for step in range(20):
    action = env.action_space.sample()
    observation, reward, terminated, truncated, info = env.step(action)
    print(f"  步骤 {step+1}: 动作={action}, 当前值={info['value']:.2f}, 距离={info['distance']:.2f}, 奖励={reward:.2f}")
    
    if terminated or truncated:
        print(f"  Episode 结束: {'达到目标' if terminated else '超时'}")
        break

# ============================================================
# 2. 网格世界环境
# ============================================================
print("\n【2. 网格世界环境】")

class GridWorldEnv(gym.Env):
    """5x5 网格世界，从起点到终点"""
    
    def __init__(self, grid_size=5):
        super().__init__()
        self.grid_size = grid_size
        
        self.action_space = spaces.Discrete(4)  # 上下左右
        self.observation_space = spaces.Box(
            low=0, high=grid_size-1, shape=(2,), dtype=np.int32
        )
        
        self.start_pos = np.array([0, 0])
        self.goal_pos = np.array([grid_size-1, grid_size-1])
        self.agent_pos = None
        self.steps = 0
    
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.agent_pos = self.start_pos.copy()
        self.steps = 0
        return self.agent_pos.astype(np.int32), {}
    
    def step(self, action):
        self.steps += 1
        new_pos = self.agent_pos.copy()
        
        # 0=上, 1=下, 2=左, 3=右
        if action == 0:
            new_pos[1] += 1
        elif action == 1:
            new_pos[1] -= 1
        elif action == 2:
            new_pos[0] -= 1
        elif action == 3:
            new_pos[0] += 1
        
        # 检查边界
        if self._is_valid_pos(new_pos):
            self.agent_pos = new_pos
            reward = -0.1
        else:
            reward = -1.0
        
        terminated = np.array_equal(self.agent_pos, self.goal_pos)
        if terminated:
            reward = 10.0
        
        truncated = self.steps >= 100
        
        return self.agent_pos.astype(np.int32), reward, terminated, truncated, {}
    
    def _is_valid_pos(self, pos):
        return 0 <= pos[0] < self.grid_size and 0 <= pos[1] < self.grid_size

# 测试网格世界
grid_env = GridWorldEnv(grid_size=5)
print(f"网格大小: {grid_env.grid_size}x{grid_env.grid_size}")
print(f"起点: {grid_env.start_pos}")
print(f"终点: {grid_env.goal_pos}")

observation, info = grid_env.reset()
print(f"\n初始位置: {observation}")

# 运行随机策略
print("\n运行随机策略:")
total_reward = 0
for step in range(50):
    action = grid_env.action_space.sample()
    observation, reward, terminated, truncated, info = grid_env.step(action)
    total_reward += reward
    
    action_names = ['上', '下', '左', '右']
    print(f"  步骤 {step+1}: {action_names[action]}, 位置={observation}, 奖励={reward:.1f}")
    
    if terminated or truncated:
        print(f"  结束: {'到达终点' if terminated else '超时'}")
        break

print(f"总奖励: {total_reward:.1f}")

# ============================================================
# 3. 连续动作环境
# ============================================================
print("\n【3. 连续动作数值调节环境】")

class ContinuousAdjustmentEnv(gym.Env):
    """连续动作空间的数值调节"""
    
    def __init__(self):
        super().__init__()
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-10.0, high=10.0, shape=(1,), dtype=np.float32)
        self.current_value = None
        self.target = 0.0
        self.steps = 0
    
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_value = self.np_random.uniform(-5.0, 5.0)
        self.steps = 0
        return np.array([self.current_value], dtype=np.float32), {}
    
    def step(self, action):
        self.current_value += action[0]
        self.steps += 1
        
        distance = abs(self.current_value - self.target)
        reward = -distance
        
        terminated = distance < 0.1
        truncated = self.steps >= 20
        
        return np.array([self.current_value], dtype=np.float32), reward, terminated, truncated, {}

cont_env = ContinuousAdjustmentEnv()
print(f"动作空间: {cont_env.action_space}")
print(f"观察空间: {cont_env.observation_space}")

observation, info = cont_env.reset(seed=123)
print(f"初始值: {observation[0]:.2f}")

# ============================================================
# 总结
# ============================================================
print("\n" + "=" * 60)
print("演示完成！")
print("本 Demo 涵盖了：")
print("- 离散动作环境（数值调节、网格世界）")
print("- 连续动作环境")
print("- 观察空间与动作空间定义")
print("- 奖励函数设计")
print("=" * 60)

