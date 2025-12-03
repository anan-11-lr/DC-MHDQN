# DC-MHDQN 完整使用指南

## 📚 目录

1. [项目概述](#项目概述)
2. [安装说明](#安装说明)
3. [快速开始](#快速开始)
4. [详细使用](#详细使用)
5. [实验复现](#实验复现)
6. [代码结构](#代码结构)
7. [常见问题](#常见问题)

---

## 项目概述

这是论文《基于双通道多头决斗深度Q网络的动态柔性作业车间调度与设备维护协同优化》的完整代码实现。

### 主要特性

✅ **完整实现论文算法**
- 双通道架构（短期/长期价值网络）
- 多头注意力机制
- 决斗网络结构
- 自适应融合层
- Double DQN + 优先级经验回放

✅ **动态仿真环境**
- 订单动态到达（泊松过程）
- 设备退化模型
- 故障概率计算
- 预防性/机会性维护
- 缓冲区管理

✅ **实验支持**
- 三种规模场景（小/中/大）
- 基准方法对比（PDR-FTM, DDQN, DDQN-JSM）
- 消融实验支持
- 扰动测试
- TensorBoard可视化

---

## 安装说明

### 系统要求

- Python 3.8+
- PyTorch 2.0+
- CUDA 11.0+ (可选，用于GPU加速)

### 安装步骤

```bash
# 1. 解压代码
tar -xzf DC-MHDQN-code.tar.gz
cd DC-MHDQN

# 2. 安装依赖
pip install -r requirements.txt

# 3. 创建必要目录
mkdir -p logs checkpoints runs results

# 4. 测试安装
python3 quickstart.sh
```

---

## 快速开始

### 方法1: 使用快速启动脚本 (推荐)

```bash
bash quickstart.sh
```

这个脚本会:
1. 检查环境
2. 安装依赖
3. 运行测试
4. 询问是否开始训练

### 方法2: 手动训练

```bash
# 训练 (小规模场景, 快速测试)
python3 scripts/train.py --scenario small --config config/config.yaml

# 训练 (中规模场景, 论文实验)
python3 scripts/train.py --scenario medium --config config/config.yaml

# 测试训练好的模型
python3 scripts/test.py \
    --model checkpoints/dc_mhdqn_medium_final.pth \
    --scenario medium \
    --episodes 30
```

### 监控训练进度

```bash
# 启动TensorBoard
tensorboard --logdir runs/

# 在浏览器打开: http://localhost:6006
```

---

## 详细使用

### 1. 配置参数

所有参数在 `config/config.yaml` 中配置:

```yaml
# 环境参数
environment:
  medium:
    num_machines: 18
    num_stages: 5
    order_arrival_rate: 0.8  # λ (泊松分布)
    simulation_time: 2000

# 成本参数 (表6.3)
costs:
  processing_cost_range: [10, 20]  # 加工成本
  pm_cost: 800  # PM成本
  om_cost: 500  # OM成本
  emergency_cost: 3000  # 应急维修成本
  # ... 更多参数

# 网络架构
network:
  shared_layers: [256, 256]
  num_heads: 4
  attention_dim: 64

# 训练超参数
training:
  num_episodes: 10000
  learning_rate: 0.0001
  gamma: 0.95
  epsilon_start: 1.0
  epsilon_decay: 0.995
```

### 2. 训练模型

#### 基本训练

```bash
python3 scripts/train.py \
    --config config/config.yaml \
    --scenario medium
```

#### 从检查点恢复训练

```bash
python3 scripts/train.py \
    --config config/config.yaml \
    --scenario medium \
    --resume checkpoints/dc_mhdqn_medium_ep5000.pth
```

#### 训练输出

训练过程中会输出:
- Episode奖励
- 利润
- 完工任务数
- 准时交付率
- 故障率
- Epsilon值

每100个episode打印一次统计信息。

### 3. 测试模型

```bash
python3 scripts/test.py \
    --model checkpoints/dc_mhdqn_medium_final.pth \
    --config config/config.yaml \
    --scenario medium \
    --episodes 30
```

测试输出:
- 每个episode的性能指标
- 统计摘要（均值±标准差）
- 结果保存在 `results/test_results_medium.json`

### 4. 基准方法测试

#### PDR-FTM (启发式方法)

```bash
python3 baselines/pdr_ftm.py \
    --config config/config.yaml \
    --scenario medium \
    --episodes 30
```

---

## 实验复现

### 6.3.1 收敛性分析

```bash
# 训练三种方法
python3 scripts/train.py --scenario medium --config config/config.yaml
# DC-MHDQN已经训练完成

# 训练DDQN基准 (修改config.yaml中的网络参数)
# use_dual_channel: false
python3 scripts/train.py --scenario medium --config config/config_ddqn.yaml

# 训练DDQN-JSM基准
python3 scripts/train.py --scenario medium --config config/config_ddqn_jsm.yaml

# 分析学习曲线
# 使用TensorBoard或者运行:
python3 experiments/convergence_analysis.py
```

### 6.3.2 综合性能对比

```bash
# 测试所有方法
python3 scripts/test.py --model checkpoints/dc_mhdqn_medium_final.pth --scenario medium
python3 scripts/test.py --model checkpoints/ddqn_medium_final.pth --scenario medium
python3 scripts/test.py --model checkpoints/ddqn_jsm_medium_final.pth --scenario medium
python3 baselines/pdr_ftm.py --scenario medium

# 对比分析
python3 experiments/performance_comparison.py
```

### 6.3.3 动态扰动响应测试

```bash
python3 experiments/robustness_test.py \
    --model checkpoints/dc_mhdqn_medium_final.pth \
    --config config/config.yaml \
    --scenario medium
```

### 6.3.4 消融实验

消融实验需要训练不同的变体:

```bash
# Variant 1: w/o Dual-Channel
# 在config.yaml中设置: use_dual_channel: false
python3 scripts/train.py --config config/config_ablation1.yaml --scenario medium

# Variant 2: w/o Multi-Head
# 设置: use_multi_head: false
python3 scripts/train.py --config config/config_ablation2.yaml --scenario medium

# Variant 3: w/o Dueling
# 设置: use_dueling: false
python3 scripts/train.py --config config/config_ablation3.yaml --scenario medium

# 运行消融分析
python3 experiments/ablation_study.py
```

---

## 代码结构

```
DC-MHDQN/
├── README.md                      # 项目说明
├── quickstart.sh                  # 快速启动脚本
├── requirements.txt               # 依赖包列表
├── USER_GUIDE.md                  # 本文件
│
├── config/
│   └── config.yaml               # 配置文件
│
├── environment/                   # 仿真环境
│   ├── machine.py                # 机器类（退化、故障、维护）
│   ├── job.py                    # 作业/批次类
│   ├── buffer.py                 # 缓冲区类
│   └── fjsp_env.py               # 环境主类（MDP实现）
│
├── models/                        # 神经网络模型
│   ├── multi_head_attention.py   # 多头注意力模块
│   └── dc_mhdqn.py               # DC-MHDQN网络
│
├── agent/                         # 智能体
│   ├── replay_buffer.py          # 经验回放缓冲区
│   └── dc_mhdqn_agent.py         # DC-MHDQN智能体
│
├── baselines/                     # 基准方法
│   ├── pdr_ftm.py                # PDR-FTM启发式
│   └── ddqn_jsm.py               # DDQN-JSM基准
│
├── scripts/                       # 训练和测试脚本
│   ├── train.py                  # 训练脚本
│   └── test.py                   # 测试脚本
│
├── experiments/                   # 实验脚本
│   ├── convergence_analysis.py   # 6.3.1 收敛性分析
│   ├── performance_comparison.py # 6.3.2 综合性能对比
│   ├── robustness_test.py        # 6.3.3 动态扰动测试
│   └── ablation_study.py         # 6.3.4 消融实验
│
├── logs/                          # 日志文件
├── checkpoints/                   # 模型检查点
├── runs/                          # TensorBoard日志
└── results/                       # 实验结果
```

---

## 代码与论文对应

| 论文内容 | 代码实现 |
|---------|---------|
| **第4章：问题建模** |
| 4.2 MDP建模 | `environment/fjsp_env.py` |
| 4.3.1 状态空间 | `FJSPEnvironment._get_state()` |
| 4.3.2 动作空间 | `FJSPEnvironment.step()`, `_decode_action()` |
| 4.3.3 奖励函数 | `_calculate_short_term_reward()`, `_calculate_long_term_reward()` |
| **第5章：算法设计** |
| 5.1.1 特征提取层 | `DCMHDQN.shared_feature_extractor` |
| 5.1.2 多头注意力 | `models/multi_head_attention.py` |
| 5.1.2 决斗网络 | `DuelingNetwork` in `dc_mhdqn.py` |
| 5.1.2 双通道架构 | `DCMHDQN.short_term_network`, `long_term_network` |
| 5.1.3 自适应融合 | `DCMHDQN.fusion_network` |
| 5.2 训练过程 | `DCMHDQNAgent.train_step()` |
| 5.3 算法流程 | `scripts/train.py` |
| **第6章：实验** |
| 6.1 实验环境 | `config/config.yaml` |
| 6.2 基准方法 | `baselines/*.py` |
| 6.3.1 收敛性分析 | `experiments/convergence_analysis.py` |
| 6.3.2 综合性能对比 | `experiments/performance_comparison.py` |
| 6.3.3 动态扰动测试 | `experiments/robustness_test.py` |
| 6.3.4 消融实验 | `experiments/ablation_study.py` |

---

## 常见问题

### Q1: 训练时间太长？

**解决方案:**
1. 使用GPU训练（在config.yaml中设置 `device: cuda`）
2. 减少episode数量（先用1000个episode快速测试）
3. 使用小规模场景（`--scenario small`）
4. 减少网络大小（修改 `shared_layers: [128, 128]`）

### Q2: 内存不足？

**解决方案:**
1. 减小batch_size（从256降到128或64）
2. 减小replay buffer容量（从50000降到10000）
3. 使用小规模场景

### Q3: 训练不收敛？

**检查:**
1. 学习率是否合适（默认0.0001）
2. Epsilon衰减是否太快
3. 奖励函数是否合理
4. 是否有足够的探索

**调整建议:**
```yaml
training:
  learning_rate: 0.0001  # 尝试0.00005
  epsilon_decay: 0.999   # 减慢衰减
  gamma: 0.95            # 调整折扣因子
```

### Q4: 如何查看训练进度？

```bash
# 方法1: TensorBoard (推荐)
tensorboard --logdir runs/

# 方法2: 查看日志
tail -f logs/training.log

# 方法3: 查看控制台输出
# 每100个episode会打印统计信息
```

### Q5: 如何修改网络结构？

编辑 `config/config.yaml`:

```yaml
network:
  shared_layers: [256, 256]  # 共享层
  num_heads: 4               # 注意力头数
  attention_dim: 64          # 每个头的维度
  value_layers: [128]        # 价值流
  advantage_layers: [128]    # 优势流
  fusion_layers: [64, 32]    # 融合层
```

### Q6: 如何运行消融实验？

需要训练不同的变体模型。修改config.yaml中的网络参数:

```yaml
network:
  use_dual_channel: false      # 移除双通道
  use_multi_head: false        # 移除多头注意力
  use_dueling: false           # 移除决斗网络
  use_adaptive_fusion: false   # 使用固定融合权重
```

### Q7: 如何添加自己的基准方法?

1. 在 `baselines/` 目录下创建新文件
2. 实现 `select_action(env)` 方法
3. 参考 `pdr_ftm.py` 的结构

### Q8: 如何保存和加载模型？

```python
# 保存
agent.save('checkpoints/my_model.pth')

# 加载
agent.load('checkpoints/my_model.pth')

# 或在命令行
python3 scripts/train.py --resume checkpoints/my_model.pth
```

### Q9: 如何修改环境参数？

编辑 `config/config.yaml` 中的environment部分:

```yaml
environment:
  medium:
    num_machines: 18            # 机器数量
    num_stages: 5               # 工序数
    buffer_capacity: 15         # 缓冲区容量
    order_arrival_rate: 0.8     # 订单到达率λ
    simulation_time: 2000       # 仿真时长
```

### Q10: 如何可视化结果？

```python
# 使用matplotlib
import matplotlib.pyplot as plt
import json

# 加载结果
with open('results/test_results_medium.json', 'r') as f:
    results = json.load(f)

# 绘图
plt.figure(figsize=(10, 6))
plt.bar(['Profit', 'Revenue', 'Cost'], 
        [results['total_profit']['mean'],
         results['total_revenue']['mean'],
         results['total_production_cost']['mean']])
plt.title('Performance Metrics')
plt.show()
```

---

## 性能基准

在中规模场景下（18台机器，5道工序），典型性能:

| 指标 | DC-MHDQN | DDQN | PDR-FTM |
|-----|----------|------|---------|
| 总利润 | ~25000 | ~20000 | ~15000 |
| 完成任务数 | ~100 | ~95 | ~90 |
| 准时交付率 | ~85% | ~75% | ~60% |
| 故障率 | ~0.002 | ~0.005 | ~0.008 |
| 机器利用率 | ~75% | ~70% | ~65% |

*注: 具体数值取决于随机种子和配置参数*

---

## 进阶使用

### 分布式训练

如果有多个GPU，可以使用PyTorch的DataParallel:

```python
# 在dc_mhdqn_agent.py中修改
if torch.cuda.device_count() > 1:
    self.policy_net = nn.DataParallel(self.policy_net)
```

### 超参数搜索

使用Optuna进行自动超参数优化:

```python
import optuna

def objective(trial):
    lr = trial.suggest_float('lr', 1e-5, 1e-3, log=True)
    gamma = trial.suggest_float('gamma', 0.9, 0.99)
    
    # 修改config并训练
    # 返回最终性能指标
    return final_profit

study = optuna.create_study(direction='maximize')
study.optimize(objective, n_trials=50)
```

### 多环境并行训练

可以使用多个环境实例加速数据收集:

```python
from torch.multiprocessing import Pool

def collect_data(env_id):
    env = FJSPEnvironment(config)
    # 收集经验
    return experiences

with Pool(4) as p:
    all_experiences = p.map(collect_data, range(4))
```

---

## 引用

如果使用本代码，请引用原论文:

```bibtex
@article{dcmhdqn2024,
  title={基于双通道多头决斗深度Q网络的动态柔性作业车间调度与设备维护协同优化},
  author={...},
  journal={...},
  year={2024}
}
```

---

## 技术支持

如有问题，请:
1. 查看本文档的常见问题部分
2. 检查GitHub Issues
3. 联系作者

---

## 更新日志

### v1.0.0 (2024-12)
- 初始版本发布
- 实现完整的DC-MHDQN算法
- 支持三种规模场景
- 包含基准方法PDR-FTM
- 提供训练和测试脚本

---

祝使用愉快！🎉
