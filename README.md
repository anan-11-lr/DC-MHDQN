# DC-MHDQN 动态柔性作业车间调度与维护协同优化

## 项目结构

```
DC-MHDQN/
├── README.md                   # 项目说明
├── requirements.txt            # 依赖包列表
├── config/
│   └── config.yaml            # 配置文件
├── environment/
│   ├── __init__.py
│   ├── fjsp_env.py            # 柔性作业车间仿真环境
│   ├── job.py                 # 作业/批次类
│   ├── machine.py             # 机器类
│   └── buffer.py              # 缓冲区类
├── models/
│   ├── __init__.py
│   ├── dc_mhdqn.py            # DC-MHDQN网络
│   ├── multi_head_attention.py # 多头注意力模块
│   └── dueling_network.py     # 决斗网络模块
├── agent/
│   ├── __init__.py
│   ├── dqn_agent.py           # DQN基础智能体
│   ├── dc_mhdqn_agent.py      # DC-MHDQN智能体
│   └── replay_buffer.py       # 经验回放缓冲区
├── baselines/
│   ├── __init__.py
│   ├── pdr_ftm.py             # 启发式基准方法
│   └── ddqn_jsm.py            # DDQN-JSM基准方法
├── utils/
│   ├── __init__.py
│   ├── logger.py              # 日志工具
│   └── metrics.py             # 评估指标计算
├── scripts/
│   ├── train.py               # 训练脚本
│   ├── test.py                # 测试脚本
│   └── evaluate.py            # 评估脚本
└── experiments/
    ├── convergence_analysis.py    # 收敛性分析
    ├── performance_comparison.py  # 综合性能对比
    ├── robustness_test.py        # 动态扰动测试
    └── ablation_study.py         # 消融实验
```

## 主要模块说明

### 1. environment/ - 仿真环境
- `fjsp_env.py`: 动态柔性作业车间环境，支持订单动态到达、设备退化、维护操作
- `job.py`: 作业/批次定义，包含工序、交期等信息
- `machine.py`: 机器定义，包含退化状态、故障概率计算
- `buffer.py`: 缓冲区管理

### 2. models/ - 神经网络模型
- `dc_mhdqn.py`: DC-MHDQN完整网络结构
- `multi_head_attention.py`: 多头注意力机制实现
- `dueling_network.py`: 决斗网络结构实现

### 3. agent/ - 智能体
- `dc_mhdqn_agent.py`: DC-MHDQN智能体，包含训练和决策逻辑
- `replay_buffer.py`: 优先级经验回放缓冲区

### 4. baselines/ - 基准方法
- `pdr_ftm.py`: PDR-FTM启发式方法
- `ddqn_jsm.py`: DDQN-JSM单通道联合优化方法

### 5. scripts/ - 训练和测试脚本
- `train.py`: 训练DC-MHDQN模型
- `test.py`: 测试训练好的模型
- `evaluate.py`: 评估和对比不同方法

### 6. experiments/ - 实验脚本
- `convergence_analysis.py`: 第6.3.1节收敛性分析实验
- `performance_comparison.py`: 第6.3.2节综合性能对比实验
- `robustness_test.py`: 第6.3.3节动态扰动响应测试
- `ablation_study.py`: 第6.3.4节消融实验

## 代码特点

1. **模块化设计**: 每个功能独立成模块，便于维护和扩展
2. **可配置**: 所有超参数通过配置文件管理
3. **可复现**: 设置随机种子，确保实验可复现
4. **可扩展**: 易于添加新的基准方法或网络结构
5. **完整文档**: 每个函数都有详细的注释

## 使用方法

### 1. 安装依赖
```bash
pip install -r requirements.txt
```

### 2. 训练模型
```bash
python scripts/train.py --config config/config.yaml
```

### 3. 测试模型
```bash
python scripts/test.py --model_path checkpoints/best_model.pth
```

### 4. 运行实验
```bash
# 收敛性分析
python experiments/convergence_analysis.py

# 综合性能对比
python experiments/performance_comparison.py

# 鲁棒性测试
python experiments/robustness_test.py

# 消融实验
python experiments/ablation_study.py
```

## 接下来的文件

我将按顺序创建以下核心文件：

1. requirements.txt - 依赖包
2. config/config.yaml - 配置文件
3. environment/machine.py - 机器类
4. environment/job.py - 作业类
5. environment/buffer.py - 缓冲区类
6. environment/fjsp_env.py - 环境主类
7. models/multi_head_attention.py - 多头注意力
8. models/dueling_network.py - 决斗网络
9. models/dc_mhdqn.py - DC-MHDQN网络
10. agent/replay_buffer.py - 经验回放
11. agent/dc_mhdqn_agent.py - DC-MHDQN智能体
12. scripts/train.py - 训练脚本
13. baselines/pdr_ftm.py - PDR-FTM基准
14. baselines/ddqn_jsm.py - DDQN-JSM基准
15. experiments/*.py - 各实验脚本

让我开始创建这些文件...
