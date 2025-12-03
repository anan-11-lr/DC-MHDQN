"""
Test script for trained DC-MHDQN model
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import yaml
import torch
import numpy as np
import argparse
import json

from environment.fjsp_env import FJSPEnvironment
from agent.dc_mhdqn_agent import DCMHDQNAgent


def test(model_path: str, config_path: str, scenario: str = 'medium', num_episodes: int = 30):
    """
    Test trained DC-MHDQN model
    
    Args:
        model_path: Path to trained model checkpoint
        config_path: Path to configuration file
        scenario: Which scenario to test on
        num_episodes: Number of test episodes
    """
    # Load configuration
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Set random seeds
    seed = config.get('seed', 42)
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    # Initialize environment
    env_config = config['environment'][scenario].copy()
    env_config['costs'] = config['costs']
    env_config['degradation'] = config['degradation']
    env = FJSPEnvironment(env_config)
    
    # Initialize agent
    agent_config = {
        'state_dim': env.state_dim,
        'num_actions': env.max_actions,
        'network': config['network'],
        'training': config['training'],
        'device': config.get('device', 'cuda')
    }
    agent = DCMHDQNAgent(agent_config)
    
    # Load trained model
    agent.load(model_path)
    agent.set_eval_mode()
    
    print(f"Testing model: {model_path}")
    print(f"Scenario: {scenario}")
    print(f"Number of episodes: {num_episodes}")
    
    # Test loop
    all_metrics = []
    
    for episode in range(num_episodes):
        state = env.reset()
        done = False
        step = 0
        max_steps = config['training']['max_steps_per_episode']
        
        while not done and step < max_steps:
            # Select action (greedy, no exploration)
            valid_actions = env.get_valid_actions()
            action = agent.select_action(state, valid_actions, epsilon=0.0)
            
            # Execute action
            next_state, reward, done, info = env.step(action)
            state = next_state
            step += 1
        
        # Get episode metrics
        metrics = env.get_metrics()
        all_metrics.append(metrics)
        
        print(f"Episode {episode + 1}/{num_episodes}: "
              f"Profit={metrics['total_profit']:.2f}, "
              f"Jobs={metrics['num_completed_jobs']}, "
              f"OnTime={metrics['on_time_delivery_rate']:.2%}")
    
    # Calculate statistics
    results = {}
    for key in all_metrics[0].keys():
        values = [m[key] for m in all_metrics]
        results[key] = {
            'mean': np.mean(values),
            'std': np.std(values),
            'min': np.min(values),
            'max': np.max(values)
        }
    
    # Print summary
    print("\n" + "="*80)
    print("TEST RESULTS SUMMARY")
    print("="*80)
    print(f"Total Profit: {results['total_profit']['mean']:.2f} ± {results['total_profit']['std']:.2f}")
    print(f"Total Revenue: {results['total_revenue']['mean']:.2f}")
    print(f"Production Cost: {results['total_production_cost']['mean']:.2f}")
    print(f"Maintenance Cost: {results['total_maintenance_cost']['mean']:.2f}")
    print(f"Delay Penalty: {results['total_delay_penalty']['mean']:.2f}")
    print(f"Completed Jobs: {results['num_completed_jobs']['mean']:.1f}")
    print(f"Machine Utilization: {results['avg_machine_utilization']['mean']:.2%}")
    print(f"Machine Degradation: {results['avg_machine_degradation']['mean']:.4f}")
    print(f"Failure Rate: {results['failure_rate']['mean']:.4f}")
    print(f"On-time Delivery Rate: {results['on_time_delivery_rate']['mean']:.2%}")
    print(f"PM Maintenances: {results['num_pm']['mean']:.1f}")
    print(f"OM Maintenances: {results['num_om']['mean']:.1f}")
    print(f"OM Ratio: {results['om_ratio']['mean']:.2%}")
    print("="*80)
    
    # Save results
    results_dir = config['logging'].get('results_dir', 'results')
    os.makedirs(results_dir, exist_ok=True)
    results_path = os.path.join(results_dir, f'test_results_{scenario}.json')
    
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nResults saved to {results_path}")
    
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Test DC-MHDQN')
    parser.add_argument('--model', type=str, required=True,
                       help='Path to trained model checkpoint')
    parser.add_argument('--config', type=str, default='../config/config.yaml',
                       help='Path to configuration file')
    parser.add_argument('--scenario', type=str, default='medium',
                       choices=['small', 'medium', 'large'],
                       help='Scenario size')
    parser.add_argument('--episodes', type=int, default=30,
                       help='Number of test episodes')
    
    args = parser.parse_args()
    
    test(args.model, args.config, args.scenario, args.episodes)
