"""
Training script for DC-MHDQN
Implements Algorithm 5.1 from the paper
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import yaml
import torch
import numpy as np
from tqdm import tqdm
import argparse
from torch.utils.tensorboard import SummaryWriter
import matplotlib.pyplot as plt

from environment.fjsp_env import FJSPEnvironment
from agent.dc_mhdqn_agent import DCMHDQNAgent


def train(config_path: str, scenario: str = 'medium', resume: str = None):
    """
    Train DC-MHDQN agent
    
    Args:
        config_path: Path to configuration file
        scenario: Which scenario to use ('small', 'medium', 'large')
        resume: Path to checkpoint to resume from
    """
    # Load configuration
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Set random seeds
    seed = config.get('seed', 42)
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    # Create directories
    os.makedirs(config['logging']['log_dir'], exist_ok=True)
    os.makedirs(config['logging']['checkpoint_dir'], exist_ok=True)
    os.makedirs(config['logging']['tensorboard_dir'], exist_ok=True)
    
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
    
    # Resume from checkpoint if specified
    start_episode = 0
    if resume:
        agent.load(resume)
        start_episode = agent.episodes
    
    # TensorBoard writer
    writer = SummaryWriter(log_dir=config['logging']['tensorboard_dir'])
    
    # Training loop
    num_episodes = config['training']['num_episodes']
    max_steps = config['training']['max_steps_per_episode']
    min_buffer_size = config['training']['min_buffer_size']
    train_freq = config['training']['train_frequency']
    save_freq = config['training']['save_frequency']
    log_freq = config['training']['log_frequency']
    
    print(f"Starting training for {num_episodes} episodes")
    print(f"Scenario: {scenario}")
    print(f"State dim: {env.state_dim}, Action dim: {env.max_actions}")
    
    episode_rewards = []
    episode_profits = []
    
    for episode in tqdm(range(start_episode, num_episodes), desc="Training"):
        state = env.reset()
        episode_reward = 0.0
        episode_short_reward = 0.0
        episode_long_reward = 0.0
        episode_steps = 0
        
        agent.set_train_mode()
        
        for step in range(max_steps):
            # Select action
            valid_actions = env.get_valid_actions()
            action = agent.select_action(state, valid_actions)
            
            # Execute action
            next_state, (reward_short, reward_long), done, info = env.step(action)
            
            # Store transition
            combined_reward = reward_short + reward_long
            agent.store_transition(state, action, (reward_short, reward_long), next_state, done)
            
            # Train agent
            if len(agent.replay_buffer) >= min_buffer_size and step % train_freq == 0:
                metrics = agent.train_step()
                
                if metrics and step % (train_freq * 10) == 0:
                    for key, value in metrics.items():
                        writer.add_scalar(f'Training/{key}', value, 
                                        episode * max_steps + step)
            
            # Update state
            state = next_state
            episode_reward += combined_reward
            episode_short_reward += reward_short
            episode_long_reward += reward_long
            episode_steps += 1
            
            if done:
                break
        
        # Update epsilon
        agent.update_epsilon()
        agent.episodes += 1
        
        # Get episode metrics
        metrics = env.get_metrics()
        episode_rewards.append(episode_reward)
        episode_profits.append(metrics['total_profit'])
        
        # Log to TensorBoard
        if episode % log_freq == 0:
            writer.add_scalar('Episode/Reward', episode_reward, episode)
            writer.add_scalar('Episode/ShortTermReward', episode_short_reward, episode)
            writer.add_scalar('Episode/LongTermReward', episode_long_reward, episode)
            writer.add_scalar('Episode/Profit', metrics['total_profit'], episode)
            writer.add_scalar('Episode/Revenue', metrics['total_revenue'], episode)
            writer.add_scalar('Episode/ProductionCost', metrics['total_production_cost'], episode)
            writer.add_scalar('Episode/MaintenanceCost', metrics['total_maintenance_cost'], episode)
            writer.add_scalar('Episode/DelayPenalty', metrics['total_delay_penalty'], episode)
            writer.add_scalar('Episode/CompletedJobs', metrics['num_completed_jobs'], episode)
            writer.add_scalar('Episode/MachineUtilization', metrics['avg_machine_utilization'], episode)
            writer.add_scalar('Episode/MachineDegradation', metrics['avg_machine_degradation'], episode)
            writer.add_scalar('Episode/FailureRate', metrics['failure_rate'], episode)
            writer.add_scalar('Episode/OnTimeRate', metrics['on_time_delivery_rate'], episode)
            writer.add_scalar('Training/Epsilon', agent.epsilon, episode)
            
            # Print progress
            avg_reward = np.mean(episode_rewards[-100:]) if len(episode_rewards) >= 100 else np.mean(episode_rewards)
            avg_profit = np.mean(episode_profits[-100:]) if len(episode_profits) >= 100 else np.mean(episode_profits)
            
            print(f"\nEpisode {episode}/{num_episodes}")
            print(f"  Avg Reward (last 100): {avg_reward:.2f}")
            print(f"  Avg Profit (last 100): {avg_profit:.2f}")
            print(f"  Epsilon: {agent.epsilon:.4f}")
            print(f"  Completed Jobs: {metrics['num_completed_jobs']}")
            print(f"  On-time Rate: {metrics['on_time_delivery_rate']:.2%}")
            print(f"  Failure Rate: {metrics['failure_rate']:.4f}")
        
        # Save checkpoint
        if episode % save_freq == 0 and episode > 0:
            checkpoint_path = os.path.join(
                config['logging']['checkpoint_dir'],
                f'dc_mhdqn_{scenario}_ep{episode}.pth'
            )
            agent.save(checkpoint_path)
    
    # Save final model
    final_path = os.path.join(
        config['logging']['checkpoint_dir'],
        f'dc_mhdqn_{scenario}_final.pth'
    )
    agent.save(final_path)
    
    # Plot training curves
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(episode_rewards)
    plt.title('Episode Rewards')
    plt.xlabel('Episode')
    plt.ylabel('Total Reward')
    plt.grid(True)
    
    plt.subplot(1, 2, 2)
    plt.plot(episode_profits)
    plt.title('Episode Profits')
    plt.xlabel('Episode')
    plt.ylabel('Total Profit')
    plt.grid(True)
    
    plt.tight_layout()
    plot_path = os.path.join(config['logging']['log_dir'], f'training_curves_{scenario}.png')
    plt.savefig(plot_path)
    print(f"\nTraining curves saved to {plot_path}")
    
    writer.close()
    print("\nTraining completed!")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train DC-MHDQN')
    parser.add_argument('--config', type=str, default='../config/config.yaml',
                       help='Path to configuration file')
    parser.add_argument('--scenario', type=str, default='medium',
                       choices=['small', 'medium', 'large'],
                       help='Scenario size')
    parser.add_argument('--resume', type=str, default=None,
                       help='Path to checkpoint to resume from')
    
    args = parser.parse_args()
    
    train(args.config, args.scenario, args.resume)
