"""
DC-MHDQN Agent
Implements training and inference logic for DC-MHDQN
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import Tuple, Optional
import os

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.dc_mhdqn import DCMHDQN
from agent.replay_buffer import ReplayBuffer, PrioritizedReplayBuffer


class DCMHDQNAgent:
    """
    DC-MHDQN Agent for training and inference
    
    Implements:
    - Epsilon-greedy exploration
    - Double DQN target computation
    - Dual-channel loss calculation
    - Soft target network updates
    - Prioritized Experience Replay (optional)
    """
    
    def __init__(self, config: dict):
        """
        Initialize DC-MHDQN agent
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.device = torch.device(config.get('device', 'cuda' if torch.cuda.is_available() else 'cpu'))
        
        # Training parameters
        self.gamma = config['training']['gamma']
        self.learning_rate = config['training']['learning_rate']
        self.batch_size = config['training']['batch_size']
        self.target_update_freq = config['training']['target_update_frequency']
        self.soft_update_tau = config['training']['soft_update_tau']
        self.train_frequency = config['training'].get('train_frequency', 4)
        
        # Exploration parameters
        self.epsilon = config['training']['epsilon_start']
        self.epsilon_end = config['training']['epsilon_end']
        self.epsilon_decay = config['training']['epsilon_decay']
        
        # Networks
        self.state_dim = config['state_dim']
        self.num_actions = config['num_actions']
        
        # Online network
        self.policy_net = DCMHDQN(
            state_dim=self.state_dim,
            num_actions=self.num_actions,
            **config.get('network', {})
        ).to(self.device)
        
        # Target network
        self.target_net = DCMHDQN(
            state_dim=self.state_dim,
            num_actions=self.num_actions,
            **config.get('network', {})
        ).to(self.device)
        
        # Copy parameters to target network
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()
        
        # Optimizer
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=self.learning_rate)
        
        # Replay buffer
        use_per = config['training'].get('use_per', True)
        buffer_capacity = config['training']['buffer_capacity']
        
        if use_per:
            self.replay_buffer = PrioritizedReplayBuffer(
                capacity=buffer_capacity,
                alpha=config['training'].get('per_alpha', 0.6),
                beta_start=config['training'].get('per_beta_start', 0.4),
                beta_frames=config['training'].get('per_beta_frames', 100000),
                epsilon=config['training'].get('per_epsilon', 0.01)
            )
        else:
            self.replay_buffer = ReplayBuffer(capacity=buffer_capacity)
        
        self.use_per = use_per
        
        # Counters
        self.steps = 0
        self.episodes = 0
        
        # Loss weights for dual channels (if not adaptive)
        self.loss_weight_short = config['training'].get('reward_weight_short', 0.5)
        self.loss_weight_long = config['training'].get('reward_weight_long', 0.5)
    
    def select_action(
        self,
        state: np.ndarray,
        valid_actions: np.ndarray,
        epsilon: Optional[float] = None
    ) -> int:
        """
        Select action using epsilon-greedy policy
        
        Args:
            state: Current state
            valid_actions: Binary mask of valid actions
            epsilon: Exploration rate (if None, use self.epsilon)
            
        Returns:
            Selected action index
        """
        if epsilon is None:
            epsilon = self.epsilon
        
        # Epsilon-greedy
        if np.random.random() < epsilon:
            # Random action from valid actions
            valid_indices = np.where(valid_actions > 0)[0]
            if len(valid_indices) > 0:
                action = np.random.choice(valid_indices)
            else:
                action = 0
        else:
            # Greedy action
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            valid_tensor = torch.FloatTensor(valid_actions).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                q_values = self.policy_net(state_tensor)
                # Mask invalid actions
                q_values = q_values.masked_fill(valid_tensor == 0, float('-inf'))
                action = q_values.argmax(dim=1).item()
        
        return action
    
    def store_transition(
        self,
        state: np.ndarray,
        action: int,
        reward: Tuple[float, float],
        next_state: np.ndarray,
        done: bool
    ):
        """
        Store transition in replay buffer
        
        Args:
            state: Current state
            action: Action taken
            reward: (short_term_reward, long_term_reward)
            next_state: Next state
            done: Whether episode ended
        """
        self.replay_buffer.push(state, action, reward, next_state, done)
    
    def train_step(self) -> dict:
        """
        Perform one training step
        
        Returns:
            Dictionary with training metrics
        """
        if len(self.replay_buffer) < self.batch_size:
            return {}
        
        # Sample batch
        if self.use_per:
            (states, actions, rewards, next_states, dones, 
             indices, weights) = self.replay_buffer.sample(self.batch_size)
            weights_tensor = torch.FloatTensor(weights).to(self.device)
        else:
            states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.batch_size)
            weights_tensor = torch.ones(self.batch_size).to(self.device)
        
        # Convert to tensors
        states_tensor = torch.FloatTensor(states).to(self.device)
        actions_tensor = torch.LongTensor(actions).to(self.device)
        rewards_short_tensor = torch.FloatTensor(rewards[0]).to(self.device)
        rewards_long_tensor = torch.FloatTensor(rewards[1]).to(self.device)
        next_states_tensor = torch.FloatTensor(next_states).to(self.device)
        dones_tensor = torch.FloatTensor(dones).to(self.device)
        
        # Current Q-values
        if self.policy_net.use_dual_channel:
            q_values, q_short, q_long, _ = self.policy_net(states_tensor, return_components=True)
            
            # Get Q-values for taken actions
            q_values_action = q_values.gather(1, actions_tensor.unsqueeze(1)).squeeze(1)
            q_short_action = q_short.gather(1, actions_tensor.unsqueeze(1)).squeeze(1)
            q_long_action = q_long.gather(1, actions_tensor.unsqueeze(1)).squeeze(1)
            
            # Compute target Q-values using Double DQN
            with torch.no_grad():
                # Select actions using online network
                next_q_values = self.policy_net(next_states_tensor)
                next_actions = next_q_values.argmax(dim=1)
                
                # Evaluate using target network
                _, next_q_short_target, next_q_long_target, _ = self.target_net(
                    next_states_tensor, return_components=True
                )
                
                next_q_short_value = next_q_short_target.gather(1, next_actions.unsqueeze(1)).squeeze(1)
                next_q_long_value = next_q_long_target.gather(1, next_actions.unsqueeze(1)).squeeze(1)
                
                # Compute targets
                target_q_short = rewards_short_tensor + self.gamma * next_q_short_value * (1 - dones_tensor)
                target_q_long = rewards_long_tensor + self.gamma * next_q_long_value * (1 - dones_tensor)
            
            # Compute losses for each channel
            td_error_short = target_q_short - q_short_action
            td_error_long = target_q_long - q_long_action
            
            loss_short = (weights_tensor * (td_error_short ** 2)).mean()
            loss_long = (weights_tensor * (td_error_long ** 2)).mean()
            
            # Total loss
            loss = self.loss_weight_short * loss_short + self.loss_weight_long * loss_long
            
            # Update priorities if using PER
            if self.use_per:
                priorities = (torch.abs(td_error_short + td_error_long) / 2).detach().cpu().numpy()
                self.replay_buffer.update_priorities(indices, priorities)
            
            metrics = {
                'loss': loss.item(),
                'loss_short': loss_short.item(),
                'loss_long': loss_long.item(),
                'q_value': q_values_action.mean().item(),
                'q_short': q_short_action.mean().item(),
                'q_long': q_long_action.mean().item()
            }
        else:
            # Single channel (baseline)
            q_values = self.policy_net(states_tensor)
            q_values_action = q_values.gather(1, actions_tensor.unsqueeze(1)).squeeze(1)
            
            # Combined reward for single channel
            combined_rewards = (self.loss_weight_short * rewards_short_tensor + 
                               self.loss_weight_long * rewards_long_tensor)
            
            # Compute target Q-values using Double DQN
            with torch.no_grad():
                next_q_values = self.policy_net(next_states_tensor)
                next_actions = next_q_values.argmax(dim=1)
                
                next_q_target = self.target_net(next_states_tensor)
                next_q_value = next_q_target.gather(1, next_actions.unsqueeze(1)).squeeze(1)
                
                target_q = combined_rewards + self.gamma * next_q_value * (1 - dones_tensor)
            
            # Compute loss
            td_error = target_q - q_values_action
            loss = (weights_tensor * (td_error ** 2)).mean()
            
            # Update priorities if using PER
            if self.use_per:
                priorities = torch.abs(td_error).detach().cpu().numpy()
                self.replay_buffer.update_priorities(indices, priorities)
            
            metrics = {
                'loss': loss.item(),
                'q_value': q_values_action.mean().item()
            }
        
        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=10.0)
        self.optimizer.step()
        
        # Update target network
        self.steps += 1
        if self.steps % self.target_update_freq == 0:
            self._soft_update_target_network()
        
        return metrics
    
    def _soft_update_target_network(self):
        """
        Soft update target network parameters
        θ_target = τ * θ_policy + (1 - τ) * θ_target
        """
        for target_param, policy_param in zip(self.target_net.parameters(), 
                                              self.policy_net.parameters()):
            target_param.data.copy_(
                self.soft_update_tau * policy_param.data + 
                (1.0 - self.soft_update_tau) * target_param.data
            )
    
    def update_epsilon(self):
        """Decay epsilon for exploration"""
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
    
    def save(self, path: str):
        """
        Save model checkpoint
        
        Args:
            path: Path to save checkpoint
        """
        checkpoint = {
            'policy_net_state_dict': self.policy_net.state_dict(),
            'target_net_state_dict': self.target_net.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'steps': self.steps,
            'episodes': self.episodes,
            'config': self.config
        }
        torch.save(checkpoint, path)
        print(f"Model saved to {path}")
    
    def load(self, path: str):
        """
        Load model checkpoint
        
        Args:
            path: Path to load checkpoint from
        """
        checkpoint = torch.load(path, map_location=self.device)
        self.policy_net.load_state_dict(checkpoint['policy_net_state_dict'])
        self.target_net.load_state_dict(checkpoint['target_net_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.epsilon = checkpoint['epsilon']
        self.steps = checkpoint['steps']
        self.episodes = checkpoint['episodes']
        print(f"Model loaded from {path}")
    
    def set_train_mode(self):
        """Set networks to training mode"""
        self.policy_net.train()
    
    def set_eval_mode(self):
        """Set networks to evaluation mode"""
        self.policy_net.eval()
