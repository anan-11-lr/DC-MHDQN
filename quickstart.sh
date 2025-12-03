#!/bin/bash
# Quick start script for DC-MHDQN

echo "======================================"
echo "DC-MHDQN Quick Start Script"
echo "======================================"
echo ""

# Check if Python 3 is installed
if ! command -v python3 &> /dev/null; then
    echo "Error: Python 3 is not installed"
    exit 1
fi

echo "Python version:"
python3 --version
echo ""

# Install dependencies
echo "Installing dependencies..."
pip install -r requirements.txt
echo ""

# Create necessary directories
echo "Creating directories..."
mkdir -p logs checkpoints runs results
echo "Directories created: logs/, checkpoints/, runs/, results/"
echo ""

# Run a quick test
echo "======================================"
echo "Running quick test..."
echo "======================================"
echo ""

# Test environment
echo "1. Testing environment..."
python3 << 'PYEOF'
import sys
sys.path.append('.')
from environment.fjsp_env import FJSPEnvironment
import yaml

with open('config/config.yaml', 'r') as f:
    config = yaml.safe_load(f)

env_config = config['environment']['small'].copy()
env_config['costs'] = config['costs']
env_config['degradation'] = config['degradation']

env = FJSPEnvironment(env_config)
state = env.reset()

print(f"   Environment initialized successfully!")
print(f"   State dimension: {env.state_dim}")
print(f"   Action dimension: {env.max_actions}")
print(f"   Number of machines: {env.num_machines}")
print(f"   Number of stages: {env.num_stages}")
PYEOF

if [ $? -eq 0 ]; then
    echo "   ✓ Environment test passed"
else
    echo "   ✗ Environment test failed"
    exit 1
fi
echo ""

# Test network
echo "2. Testing DC-MHDQN network..."
python3 << 'PYEOF'
import sys
sys.path.append('.')
import torch
from models.dc_mhdqn import DCMHDQN

model = DCMHDQN(
    state_dim=200,
    num_actions=50,
    shared_layers=[256, 256],
    num_heads=4,
    attention_dim=64,
    value_layers=[128],
    advantage_layers=[128],
    fusion_layers=[64, 32],
    use_dual_channel=True,
    use_multi_head=True,
    use_dueling=True,
    use_adaptive_fusion=True
)

state = torch.randn(32, 200)
q_values = model(state)

print(f"   Network initialized successfully!")
print(f"   Input shape: {state.shape}")
print(f"   Output shape: {q_values.shape}")

# Test components
q_values, q_short, q_long, (alpha_s, alpha_l) = model(state, return_components=True)
print(f"   Q-values shape: {q_values.shape}")
print(f"   Short-term Q shape: {q_short.shape}")
print(f"   Long-term Q shape: {q_long.shape}")
print(f"   Fusion weights shape: {alpha_s.shape}")
PYEOF

if [ $? -eq 0 ]; then
    echo "   ✓ Network test passed"
else
    echo "   ✗ Network test failed"
    exit 1
fi
echo ""

echo "======================================"
echo "All tests passed!"
echo "======================================"
echo ""

echo "Next steps:"
echo ""
echo "1. Train DC-MHDQN (small scenario, 1000 episodes):"
echo "   python3 scripts/train.py --scenario small --config config/config.yaml"
echo ""
echo "2. Test trained model:"
echo "   python3 scripts/test.py --model checkpoints/dc_mhdqn_small_final.pth --scenario small"
echo ""
echo "3. Test baseline (PDR-FTM):"
echo "   python3 baselines/pdr_ftm.py --scenario small"
echo ""
echo "4. View training progress:"
echo "   tensorboard --logdir runs/"
echo ""
echo "5. For full training (10000 episodes):"
echo "   python3 scripts/train.py --scenario medium --config config/config.yaml"
echo ""

# Ask if user wants to start training
read -p "Do you want to start training now? (y/n) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    echo "Starting training with small scenario (1000 episodes)..."
    python3 scripts/train.py --scenario small --config config/config.yaml
fi
