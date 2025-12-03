"""
Multi-Head Attention Mechanism for DC-MHDQN
Extracts features from different subspaces in parallel
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class MultiHeadAttention(nn.Module):
    """
    Multi-Head Attention mechanism for state feature extraction
    
    This allows the network to attend to different aspects of the state
    from multiple representation subspaces simultaneously.
    """
    
    def __init__(self, input_dim: int, num_heads: int = 4, attention_dim: int = 64):
        """
        Initialize Multi-Head Attention
        
        Args:
            input_dim: Dimension of input features
            num_heads: Number of attention heads
            attention_dim: Dimension of each attention head
        """
        super(MultiHeadAttention, self).__init__()
        
        self.num_heads = num_heads
        self.attention_dim = attention_dim
        self.input_dim = input_dim
        
        # Total dimension must be divisible by number of heads
        assert attention_dim * num_heads == input_dim or attention_dim == input_dim // num_heads, \
            "attention_dim * num_heads must equal input_dim or attention_dim must be input_dim // num_heads"
        
        if attention_dim * num_heads != input_dim:
            self.attention_dim = input_dim // num_heads
        
        self.d_k = self.attention_dim
        
        # Linear projections for Query, Key, Value
        self.W_q = nn.Linear(input_dim, self.attention_dim * num_heads)
        self.W_k = nn.Linear(input_dim, self.attention_dim * num_heads)
        self.W_v = nn.Linear(input_dim, self.attention_dim * num_heads)
        
        # Output projection
        self.W_o = nn.Linear(self.attention_dim * num_heads, input_dim)
        
        # Layer normalization
        self.layer_norm = nn.LayerNorm(input_dim)
        
        # Dropout
        self.dropout = nn.Dropout(0.1)
    
    def split_heads(self, x: torch.Tensor) -> torch.Tensor:
        """
        Split the last dimension into (num_heads, attention_dim)
        
        Args:
            x: Tensor of shape (batch_size, seq_len, num_heads * attention_dim)
            
        Returns:
            Tensor of shape (batch_size, num_heads, seq_len, attention_dim)
        """
        batch_size, seq_len, _ = x.size()
        x = x.view(batch_size, seq_len, self.num_heads, self.attention_dim)
        return x.transpose(1, 2)  # (batch, num_heads, seq_len, d_k)
    
    def combine_heads(self, x: torch.Tensor) -> torch.Tensor:
        """
        Combine heads back
        
        Args:
            x: Tensor of shape (batch_size, num_heads, seq_len, attention_dim)
            
        Returns:
            Tensor of shape (batch_size, seq_len, num_heads * attention_dim)
        """
        batch_size, _, seq_len, _ = x.size()
        x = x.transpose(1, 2).contiguous()  # (batch, seq_len, num_heads, d_k)
        return x.view(batch_size, seq_len, self.num_heads * self.attention_dim)
    
    def scaled_dot_product_attention(
        self,
        Q: torch.Tensor,
        K: torch.Tensor,
        V: torch.Tensor,
        mask: torch.Tensor = None
    ) -> torch.Tensor:
        """
        Compute scaled dot-product attention
        
        Args:
            Q: Query tensor (batch, num_heads, seq_len, d_k)
            K: Key tensor (batch, num_heads, seq_len, d_k)
            V: Value tensor (batch, num_heads, seq_len, d_k)
            mask: Optional mask tensor
            
        Returns:
            Attention output tensor
        """
        # Compute attention scores
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        
        # Apply mask if provided
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        
        # Softmax to get attention weights
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        # Apply attention to values
        output = torch.matmul(attention_weights, V)
        
        return output
    
    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            x: Input tensor (batch_size, seq_len, input_dim)
               For single state vector: (batch_size, 1, input_dim)
            mask: Optional mask tensor
            
        Returns:
            Output tensor (batch_size, seq_len, input_dim)
        """
        batch_size = x.size(0)
        
        # Handle single state vector (no sequence dimension)
        if x.dim() == 2:
            x = x.unsqueeze(1)  # Add sequence dimension
            squeeze_output = True
        else:
            squeeze_output = False
        
        # Residual connection
        residual = x
        
        # Linear projections
        Q = self.split_heads(self.W_q(x))  # (batch, num_heads, seq_len, d_k)
        K = self.split_heads(self.W_k(x))
        V = self.split_heads(self.W_v(x))
        
        # Apply attention
        attention_output = self.scaled_dot_product_attention(Q, K, V, mask)
        
        # Combine heads
        attention_output = self.combine_heads(attention_output)  # (batch, seq_len, input_dim)
        
        # Output projection
        output = self.W_o(attention_output)
        output = self.dropout(output)
        
        # Add residual connection and apply layer norm
        output = self.layer_norm(output + residual)
        
        # Remove sequence dimension if it was added
        if squeeze_output:
            output = output.squeeze(1)
        
        return output


class PositionwiseFeedForward(nn.Module):
    """
    Position-wise Feed-Forward Network
    Used after attention to add non-linearity
    """
    
    def __init__(self, input_dim: int, hidden_dim: int = None):
        """
        Initialize feed-forward network
        
        Args:
            input_dim: Input dimension
            hidden_dim: Hidden layer dimension (default: 4 * input_dim)
        """
        super(PositionwiseFeedForward, self).__init__()
        
        if hidden_dim is None:
            hidden_dim = 4 * input_dim
        
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, input_dim)
        self.dropout = nn.Dropout(0.1)
        self.layer_norm = nn.LayerNorm(input_dim)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            x: Input tensor
            
        Returns:
            Output tensor
        """
        residual = x
        
        x = self.fc1(x)
        x = F.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.dropout(x)
        
        # Residual connection and layer norm
        output = self.layer_norm(x + residual)
        
        return output
