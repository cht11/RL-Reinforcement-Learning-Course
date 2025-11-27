# 强化学习系统学习项目 - 总大纲

## 项目概述

本项目是一个完整的、多阶段的强化学习（Reinforcement Learning）学习工程，旨在帮助学习者快速系统地掌握以下五个核心 Python 库：

- **NumPy**: 科学计算基础
- **PyTorch**: 深度学习框架
- **Gymnasium**: 强化学习环境标准接口
- **Stable-Baselines3**: 高质量 RL 算法库
- **Weights & Biases / TensorBoard**: 实验追踪与可视化

## 学习路径设计

项目采用 **渐进式学习路径**，从基础到高级，从理论到实践，共分为 **10 个 Phase**：

```
基础工具 → RL理论 → 环境开发 → 算法训练 → 实验监控 → 综合应用
```

## 各 Phase 详细说明

---

### Phase 1 — NumPy 基础与矩阵计算

**学习目标**：
- 掌握 NumPy 数组（ndarray）的创建与操作
- 理解广播机制（broadcasting）
- 熟悉线性代数运算与随机模块
- 理解向量化编程思想

**核心内容**：
- 数组创建、索引与切片
- 元素级运算与矩阵运算
- 统计函数与聚合操作
- 性能对比：向量化 vs 循环

**预期成果**：
- 能够使用 NumPy 高效处理多维数组
- 理解 RL 中常见的数学操作（如状态批处理、奖励累加等）

---

### Phase 2 — PyTorch 张量与自动微分入门

**学习目标**：
- 理解 PyTorch Tensor 与 NumPy 数组的区别
- 掌握 autograd 自动微分机制
- 学习 nn.Module 基础结构
- 实现简单的线性回归模型

**核心内容**：
- Tensor 创建、设备管理（CPU/GPU）
- 自动求导与反向传播
- 使用 torch.nn 构建简单网络
- 训练循环基本结构

**预期成果**：
- 能够用 PyTorch 实现基础的监督学习任务
- 为后续深度 RL 奠定基础

---

### Phase 3 — PyTorch 构建神经网络（MLP/CNN 示例）

**学习目标**：
- 掌握多层感知机（MLP）架构
- 理解批处理、优化器、损失函数
- 学习训练循环与验证流程
- 实现手写数字分类

**核心内容**：
- nn.Linear、nn.ReLU、nn.Softmax 等模块
- DataLoader 与批处理
- Adam、SGD 等优化器
- 交叉熵损失与分类任务

**预期成果**：
- 能够独立搭建并训练神经网络
- 理解深度 RL 中策略网络的构建方式

---

### Phase 4 — 强化学习基础理论 + Gymnasium 入门

**学习目标**：
- 深入理解 MDP（马尔可夫决策过程）
- 掌握 RL 核心概念：state、action、reward、policy
- 学习 Gymnasium API 使用
- 运行经典环境（CartPole）

**核心内容**：
- MDP 形式化定义
- 回报（Return）、折扣因子（Gamma）
- Gymnasium 的 step() 与 reset() 接口
- 观察空间与动作空间

**预期成果**：
- 理解 RL 问题的数学本质
- 能够使用 Gymnasium 运行标准环境

---

### Phase 5 — 自定义 Gymnasium 环境

**学习目标**：
- 掌握 gym.Env 的继承与实现
- 理解 step()、reset()、render() 方法
- 学习定义 observation_space 和 action_space
- 构建简单的自定义环境

**核心内容**：
- Env 类的必要方法
- Space 类型（Box、Discrete）
- 奖励函数设计
- 终止条件判断

**预期成果**：
- 能够为特定问题构建自定义 RL 环境
- 理解环境设计对训练的影响

---

### Phase 6 — Stable-Baselines3 基础使用

**学习目标**：
- 掌握 SB3 的安装与配置
- 学习使用 PPO、DQN 等算法
- 理解 model.learn() 与 model.predict()
- 学会模型保存与加载

**核心内容**：
- SB3 API 基础
- 在 CartPole 上训练 PPO
- 模型评估与推理
- 超参数配置

**预期成果**：
- 能够快速使用 SB3 训练 RL 智能体
- 理解常见 RL 算法的使用方式

---

### Phase 7 — 在自定义环境上训练 RL 模型

**学习目标**：
- 将 SB3 应用于自定义环境
- 学习奖励塑形（Reward Shaping）
- 理解策略网络架构的影响
- 进行参数调优

**核心内容**：
- 自定义环境与 SB3 集成
- 网络架构修改（policy_kwargs）
- 学习率、批大小等超参数调整
- 训练稳定性分析

**预期成果**：
- 能够端到端地训练自定义任务
- 具备基本的 RL 调试能力

---

### Phase 8 — 实验追踪与可视化（W&B / TensorBoard）

**学习目标**：
- 学习使用 Weights & Biases 或 TensorBoard
- 记录训练曲线（reward、loss 等）
- 对比不同算法与超参数
- 构建可复现的实验流程

**核心内容**：
- W&B 初始化与日志记录
- SB3 回调函数（Callbacks）
- 多次实验对比与可视化
- 模型性能监控

**预期成果**：
- 能够系统地追踪实验结果
- 养成良好的实验管理习惯

---

### Phase 9 — 组合所有工具构建一个小型 RL 项目

**学习目标**：
- 从零搭建完整 RL 项目
- 整合自定义环境、策略、训练、监控
- 实现完整的训练-评估流程
- 构建可扩展的项目结构

**核心内容**：
- 项目目录结构设计
- 配置文件管理
- 统一的训练脚本
- 评估与可视化脚本

**预期成果**：
- 能够独立构建工业级 RL 项目原型
- 理解 RL 项目的最佳实践

---

### Phase 10 — 进一步扩展：算法替换与消融实验

**学习目标**：
- 实现 PPO、A2C、SAC 的可切换框架
- 学习消融实验（Ablation Study）设计
- 构建统一的配置管理系统
- 进行算法性能对比

**核心内容**：
- 算法抽象与工厂模式
- 配置文件（YAML/JSON）管理
- 批量实验运行脚本
- 结果分析与报告生成

**预期成果**：
- 具备 RL 研究的基本能力
- 能够进行科学的算法对比实验

---

## 使用建议

### 学习顺序
1. **线性学习**：按 Phase 1 → Phase 10 顺序学习（推荐）
2. **跳跃学习**：如已有基础，可直接从 Phase 4 开始
3. **主题学习**：选择特定主题深入（如仅学习 Phase 5-7）

### 每个 Phase 的学习流程
1. **阅读 lecture.md**：理解理论与概念
2. **运行 demo.py**：观察完整示例的输出
3. **学习 notebook.ipynb**：交互式理解每个步骤
4. **动手修改**：尝试修改参数、扩展功能
5. **完成练习**：每个 lecture.md 中包含练习题

### 环境准备
- **Python 版本**：3.12+
- **硬件要求**：CPU 即可（Phase 9-10 建议有 GPU）
- **依赖安装**：每个 Phase 目录下有独立的 `requirements.txt`

### 时间规划建议
- **快速通关**：每个 Phase 1-2 天，共 2-3 周
- **深入学习**：每个 Phase 3-5 天，共 1-2 个月
- **研究级别**：每个 Phase 1 周+，深入扩展

---

## 项目结构

```
baseRL2/
├── PROJECT_OUTLINE.md                    # 本文件
├── Phase_1_NumPy_Basics/
│   ├── lecture.md
│   ├── notebook.ipynb
│   ├── demo.py
│   └── requirements.txt
├── Phase_2_PyTorch_Tensors_Autograd/
│   ├── lecture.md
│   ├── notebook.ipynb
│   ├── demo.py
│   └── requirements.txt
├── Phase_3_PyTorch_Neural_Networks/
│   ├── lecture.md
│   ├── notebook.ipynb
│   ├── demo.py
│   └── requirements.txt
├── Phase_4_RL_Basics_Gymnasium/
│   ├── lecture.md
│   ├── notebook.ipynb
│   ├── demo.py
│   └── requirements.txt
├── Phase_5_Custom_Gymnasium_Environment/
│   ├── lecture.md
│   ├── notebook.ipynb
│   ├── demo.py
│   └── requirements.txt
├── Phase_6_Stable_Baselines3_Basics/
│   ├── lecture.md
│   ├── notebook.ipynb
│   ├── demo.py
│   └── requirements.txt
├── Phase_7_Training_on_Custom_Env/
│   ├── lecture.md
│   ├── notebook.ipynb
│   ├── demo.py
│   └── requirements.txt
├── Phase_8_Experiment_Tracking_Visualization/
│   ├── lecture.md
│   ├── notebook.ipynb
│   ├── demo.py
│   └── requirements.txt
├── Phase_9_Complete_RL_Project/
│   ├── lecture.md
│   ├── notebook.ipynb
│   ├── demo.py
│   └── requirements.txt
└── Phase_10_Algorithm_Comparison_Ablation/
    ├── lecture.md
    ├── notebook.ipynb
    ├── demo.py
    └── requirements.txt
```

---

## 学习资源

### 推荐阅读
- **Sutton & Barto: Reinforcement Learning: An Introduction** (RL 圣经)
- **Spinning Up in Deep RL** by OpenAI
- **PyTorch 官方教程**
- **Gymnasium 文档**

### 社区支持
- GitHub Issues（本项目）
- Reddit: r/reinforcementlearning
- Discord: RL 社区

---

## 贡献与反馈

本项目是开源教学项目，欢迎：
- 提出改进建议
- 报告错误
- 贡献新的 Phase
- 分享学习心得

---

**祝学习顺利！Happy Reinforcement Learning! 🚀**

