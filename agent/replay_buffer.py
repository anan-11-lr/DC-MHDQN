"""
Experience Replay Buffer with Prioritized Experience Replay (PER)
"""

import numpy as np
import random
from typing import List, Tuple
from collections import deque


class ReplayBuffer:
    """
    Standard Experience Replay Buffer
    Stores transitions (s, a, r, s', done) for off-policy learning
    """
    
    def __init__(self, capacity: int = 50000):
        """
        Initialize replay buffer
        
        Args:
            capacity: Maximum number of transitions to store
        """
        self.capacity = capacity
        self.buffer = deque(maxlen=capacity)
    
    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: Tuple[float, float],  # (short_term, long_term)
        next_state: np.ndarray,
        done: bool
    ):
        """
        Add a transition to the buffer
        
        Args:
            state: Current state
            action: Action taken
            reward: (short_term_reward, long_term_reward)
            next_state: Next state
            done: Whether episode ended
        """
        self.buffer.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size: int) -> Tuple:
        """
        Sample a batch of transitions
        
        Args:
            batch_size: Number of transitions to sample
            
        Returns:
            Tuple of (states, actions, rewards, next_states, dones)
        """
        batch = random.sample(self.buffer, batch_size)
        
        states = np.array([t[0] for t in batch], dtype=np.float32)
        actions = np.array([t[1] for t in batch], dtype=np.int64)
        
        # Separate short-term and long-term rewards
        rewards_short = np.array([t[2][0] for t in batch], dtype=np.float32)
        rewards_long = np.array([t[2][1] for t in batch], dtype=np.float32)
        
        next_states = np.array([t[3] for t in batch], dtype=np.float32)
        dones = np.array([t[4] for t in batch], dtype=np.float32)
        
        return states, actions, (rewards_short, rewards_long), next_states, dones
    
    def __len__(self) -> int:
        return len(self.buffer)
    
    def clear(self):
        """Clear all transitions"""
        self.buffer.clear()


class PrioritizedReplayBuffer:
    """
    Prioritized Experience Replay (PER)
    Samples transitions based on their TD-error priority
    
    Reference: Schaul et al. "Prioritized Experience Replay" (2016)
    """
    
    def __init__(
        self,
        capacity: int = 50000,
        alpha: float = 0.6,
        beta_start: float = 0.4,
        beta_frames: int = 100000,
        epsilon: float = 0.01
    ):
        """
        Initialize prioritized replay buffer
        
        Args:
            capacity: Maximum buffer size
            alpha: Priority exponent (0 = uniform, 1 = full prioritization)
            beta_start: Initial importance sampling weight
            beta_frames: Number of frames to anneal beta to 1.0
            epsilon: Small constant added to priorities
        """
        self.capacity = capacity
        self.alpha = alpha
        self.beta_start = beta_start
        self.beta_frames = beta_frames
        self.epsilon = epsilon
        self.frame = 1
        
        # Storage
        self.buffer = []
        self.priorities = np.zeros((capacity,), dtype=np.float32)
        self.position = 0
        self.size = 0
    
    def get_beta(self) -> float:
        """
        Get current beta value (annealed from beta_start to 1.0)
        
        Returns:
            Current beta value
        """
        beta = min(1.0, self.beta_start + self.frame * (1.0 - self.beta_start) / self.beta_frames)
        return beta
    
    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: Tuple[float, float],
        next_state: np.ndarray,
        done: bool
    ):
        """
        Add a transition with maximum priority
        
        Args:
            state: Current state
            action: Action taken
            reward: (short_term_reward, long_term_reward)
            next_state: Next state
            done: Whether episode ended
        """
        max_priority = self.priorities.max() if self.size > 0 else 1.0
        
        if len(self.buffer) < self.capacity:
            self.buffer.append((state, action, reward, next_state, done))
        else:
            self.buffer[self.position] = (state, action, reward, next_state, done)
        
        self.priorities[self.position] = max_priority
        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
    
    def sample(self, batch_size: int) -> Tuple:
        """
        Sample a batch of transitions based on priorities
        
        Args:
            batch_size: Number of transitions to sample
            
        Returns:
            Tuple of (states, actions, rewards, next_states, dones, indices, weights)
        """
        if self.size < batch_size:
            batch_size = self.size
        
        # Calculate sampling probabilities
        priorities = self.priorities[:self.size]
        probs = priorities ** self.alpha
        probs /= probs.sum()
        
        # Sample indices based on probabilities
        indices = np.random.choice(self.size, batch_size, p=probs, replace=False)
        
        # Calculate importance sampling weights
        beta = self.get_beta()
        weights = (self.size * probs[indices]) ** (-beta)
        weights /= weights.max()  # Normalize
        
        # Get samples
        samples = [self.buffer[idx] for idx in indices]
        
        states = np.array([s[0] for s in samples], dtype=np.float32)
        actions = np.array([s[1] for s in samples], dtype=np.int64)
        rewards_short = np.array([s[2][0] for s in samples], dtype=np.float32)
        rewards_long = np.array([s[2][1] for s in samples], dtype=np.float32)
        next_states = np.array([s[3] for s in samples], dtype=np.float32)
        dones = np.array([s[4] for s in samples], dtype=np.float32)
        
        # Increment frame counter
        self.frame += 1
        
        return (states, actions, (rewards_short, rewards_long), next_states, dones, 
                indices, weights)
    
    def update_priorities(self, indices: np.ndarray, priorities: np.ndarray):
        """
        Update priorities for sampled transitions
        
        Args:
            indices: Indices of sampled transitions
            priorities: New priority values (TD-errors)
        """
        for idx, priority in zip(indices, priorities):
            self.priorities[idx] = priority + self.epsilon
    
    def __len__(self) -> int:
        return self.size
    
    def clear(self):
        """Clear all transitions"""
        self.buffer.clear()
        self.priorities = np.zeros((self.capacity,), dtype=np.float32)
        self.position = 0
        self.size = 0
        self.frame = 1
