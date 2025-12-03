"""
DC-MHDQN: Dual-Channel Multi-Head Dueling Deep Q-Network
Core network architecture for joint scheduling and maintenance optimization
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from .multi_head_attention import MultiHeadAttention, PositionwiseFeedForward


class DuelingNetwork(nn.Module):
    """
    Dueling Network structure that separates state value V(s) and action advantage A(s,a)
    Q(s,a) = V(s) + (A(s,a) - mean(A(s)))
    """
    
    def __init__(self, input_dim: int, num_actions: int, hidden_dims: list = [128]):
        super(DuelingNetwork, self).__init__()
        
        # Value stream
        value_layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            value_layers.append(nn.Linear(prev_dim, hidden_dim))
            value_layers.append(nn.ReLU())
            prev_dim = hidden_dim
        value_layers.append(nn.Linear(prev_dim, 1))
        self.value_stream = nn.Sequential(*value_layers)
        
        # Advantage stream
        advantage_layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            advantage_layers.append(nn.Linear(prev_dim, hidden_dim))
            advantage_layers.append(nn.ReLU())
            prev_dim = hidden_dim
        advantage_layers.append(nn.Linear(prev_dim, num_actions))
        self.advantage_stream = nn.Sequential(*advantage_layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            x: Feature tensor
            
        Returns:
            Q-values for all actions
        """
        value = self.value_stream(x)
        advantage = self.advantage_stream(x)
        
        # Q(s,a) = V(s) + (A(s,a) - mean(A(s)))
        q_values = value + (advantage - advantage.mean(dim=-1, keepdim=True))
        
        return q_values


class DCMHDQN(nn.Module):
    """
    DC-MHDQN: Dual-Channel Multi-Head Dueling Deep Q-Network
    
    Architecture:
    1. Shared Feature Extraction Layer
    2. Dual Channels with Multi-Head Attention:
       - Short-term Value Network (for immediate production efficiency)
       - Long-term Value Network (for equipment health)
    3. Adaptive Fusion Layer to combine both channels
    """
    
    def __init__(
        self,
        state_dim: int,
        num_actions: int,
        shared_layers: list = [256, 256],
        num_heads: int = 4,
        attention_dim: int = 64,
        value_layers: list = [128],
        advantage_layers: list = [128],
        fusion_layers: list = [64, 32],
        use_dual_channel: bool = True,
        use_multi_head: bool = True,
        use_dueling: bool = True,
        use_adaptive_fusion: bool = True
    ):
        """
        Initialize DC-MHDQN
        
        Args:
            state_dim: Dimension of state space
            num_actions: Number of possible actions
            shared_layers: Hidden dimensions for shared feature extraction
            num_heads: Number of attention heads
            attention_dim: Dimension for each attention head
            value_layers: Hidden dimensions for value stream in dueling network
            advantage_layers: Hidden dimensions for advantage stream
            fusion_layers: Hidden dimensions for adaptive fusion network
            use_dual_channel: Whether to use dual-channel architecture
            use_multi_head: Whether to use multi-head attention
            use_dueling: Whether to use dueling network structure
            use_adaptive_fusion: Whether to use adaptive fusion (vs fixed weights)
        """
        super(DCMHDQN, self).__init__()
        
        self.state_dim = state_dim
        self.num_actions = num_actions
        self.use_dual_channel = use_dual_channel
        self.use_multi_head = use_multi_head
        self.use_dueling = use_dueling
        self.use_adaptive_fusion = use_adaptive_fusion
        
        # 1. Shared Feature Extraction Layer
        shared_net = []
        prev_dim = state_dim
        for hidden_dim in shared_layers:
            shared_net.append(nn.Linear(prev_dim, hidden_dim))
            shared_net.append(nn.ReLU())
            shared_net.append(nn.LayerNorm(hidden_dim))
            prev_dim = hidden_dim
        self.shared_feature_extractor = nn.Sequential(*shared_net)
        self.feature_dim = prev_dim
        
        # 2. Multi-Head Attention (if enabled)
        if self.use_multi_head:
            self.short_term_attention = MultiHeadAttention(
                input_dim=self.feature_dim,
                num_heads=num_heads,
                attention_dim=attention_dim
            )
            self.long_term_attention = MultiHeadAttention(
                input_dim=self.feature_dim,
                num_heads=num_heads,
                attention_dim=attention_dim
            )
            self.feedforward = PositionwiseFeedForward(self.feature_dim)
        
        # 3. Dual Channel Value Networks
        if self.use_dual_channel:
            # Short-term value network
            if self.use_dueling:
                self.short_term_network = DuelingNetwork(
                    input_dim=self.feature_dim,
                    num_actions=num_actions,
                    hidden_dims=value_layers
                )
            else:
                # Standard Q-network without dueling
                layers = []
                prev_dim = self.feature_dim
                for hidden_dim in value_layers:
                    layers.append(nn.Linear(prev_dim, hidden_dim))
                    layers.append(nn.ReLU())
                    prev_dim = hidden_dim
                layers.append(nn.Linear(prev_dim, num_actions))
                self.short_term_network = nn.Sequential(*layers)
            
            # Long-term value network
            if self.use_dueling:
                self.long_term_network = DuelingNetwork(
                    input_dim=self.feature_dim,
                    num_actions=num_actions,
                    hidden_dims=value_layers
                )
            else:
                layers = []
                prev_dim = self.feature_dim
                for hidden_dim in value_layers:
                    layers.append(nn.Linear(prev_dim, hidden_dim))
                    layers.append(nn.ReLU())
                    prev_dim = hidden_dim
                layers.append(nn.Linear(prev_dim, num_actions))
                self.long_term_network = nn.Sequential(*layers)
        else:
            # Single channel (for baseline comparison)
            if self.use_dueling:
                self.q_network = DuelingNetwork(
                    input_dim=self.feature_dim,
                    num_actions=num_actions,
                    hidden_dims=value_layers
                )
            else:
                layers = []
                prev_dim = self.feature_dim
                for hidden_dim in value_layers:
                    layers.append(nn.Linear(prev_dim, hidden_dim))
                    layers.append(nn.ReLU())
                    prev_dim = hidden_dim
                layers.append(nn.Linear(prev_dim, num_actions))
                self.q_network = nn.Sequential(*layers)
        
        # 4. Adaptive Fusion Layer (if dual channel and adaptive fusion enabled)
        if self.use_dual_channel and self.use_adaptive_fusion:
            fusion_net = []
            prev_dim = self.feature_dim
            for hidden_dim in fusion_layers:
                fusion_net.append(nn.Linear(prev_dim, hidden_dim))
                fusion_net.append(nn.ReLU())
                prev_dim = hidden_dim
            fusion_net.append(nn.Linear(prev_dim, 2))  # Output: [α_s, α_l]
            fusion_net.append(nn.Softmax(dim=-1))
            self.fusion_network = nn.Sequential(*fusion_net)
        elif self.use_dual_channel:
            # Fixed weights (for ablation study)
            self.register_buffer('fusion_weights', torch.tensor([0.6, 0.4]))
    
    def forward(self, state: torch.Tensor, return_components: bool = False):
        """
        Forward pass
        
        Args:
            state: State tensor (batch_size, state_dim)
            return_components: If True, return Q_s, Q_l, and fusion weights
            
        Returns:
            Q-values (batch_size, num_actions)
            or (Q_values, Q_short, Q_long, fusion_weights) if return_components=True
        """
        # 1. Shared feature extraction
        features = self.shared_feature_extractor(state)
        
        if not self.use_dual_channel:
            # Single channel baseline
            if self.use_multi_head:
                features = self.short_term_attention(features)
                features = self.feedforward(features)
            q_values = self.q_network(features)
            return q_values
        
        # 2. Apply multi-head attention for each channel
        if self.use_multi_head:
            short_term_features = self.short_term_attention(features)
            short_term_features = self.feedforward(short_term_features)
            
            long_term_features = self.long_term_attention(features)
            long_term_features = self.feedforward(long_term_features)
        else:
            short_term_features = features
            long_term_features = features
        
        # 3. Compute Q-values for each channel
        q_short = self.short_term_network(short_term_features)
        q_long = self.long_term_network(long_term_features)
        
        # 4. Adaptive fusion
        if self.use_adaptive_fusion:
            fusion_weights = self.fusion_network(features)
            alpha_s = fusion_weights[:, 0:1]
            alpha_l = fusion_weights[:, 1:2]
        else:
            # Fixed weights
            batch_size = state.size(0)
            alpha_s = self.fusion_weights[0].expand(batch_size, 1)
            alpha_l = self.fusion_weights[1].expand(batch_size, 1)
        
        # Fuse Q-values
        q_values = alpha_s * q_short + alpha_l * q_long
        
        if return_components:
            return q_values, q_short, q_long, (alpha_s, alpha_l)
        else:
            return q_values
    
    def get_action(self, state: torch.Tensor, valid_actions: torch.Tensor = None) -> int:
        """
        Get greedy action for a single state
        
        Args:
            state: State tensor (state_dim,) or (1, state_dim)
            valid_actions: Binary mask for valid actions (1=valid, 0=invalid)
            
        Returns:
            Action index
        """
        if state.dim() == 1:
            state = state.unsqueeze(0)
        
        with torch.no_grad():
            q_values = self.forward(state)
            
            # Mask invalid actions
            if valid_actions is not None:
                if valid_actions.dim() == 1:
                    valid_actions = valid_actions.unsqueeze(0)
                q_values = q_values.masked_fill(valid_actions == 0, float('-inf'))
            
            action = q_values.argmax(dim=-1).item()
        
        return action


def create_dc_mhdqn(config: dict) -> DCMHDQN:
    """
    Factory function to create DC-MHDQN from config
    
    Args:
        config: Configuration dictionary
        
    Returns:
        DC-MHDQN instance
    """
    network_config = config.get('network', {})
    
    model = DCMHDQN(
        state_dim=config['state_dim'],
        num_actions=config['num_actions'],
        shared_layers=network_config.get('shared_layers', [256, 256]),
        num_heads=network_config.get('num_heads', 4),
        attention_dim=network_config.get('attention_dim', 64),
        value_layers=network_config.get('value_layers', [128]),
        advantage_layers=network_config.get('advantage_layers', [128]),
        fusion_layers=network_config.get('fusion_layers', [64, 32]),
        use_dual_channel=network_config.get('use_dual_channel', True),
        use_multi_head=network_config.get('use_multi_head', True),
        use_dueling=network_config.get('use_dueling', True),
        use_adaptive_fusion=network_config.get('use_adaptive_fusion', True)
    )
    
    return model
