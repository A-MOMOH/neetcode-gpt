import torch
import torch.nn as nn
from torchtyping import TensorType

class MultiHeadedSelfAttention(nn.Module):

    def __init__(self, embedding_dim: int, attention_dim: int, num_heads: int):
        super().__init__()
        torch.manual_seed(0)
        # Create num_heads SingleHeadAttention instances using nn.ModuleList
        # Each head size = attention_dim // num_heads
        # Use: self.SingleHeadAttention(embedding_dim, head_size)
        # After the heads, add an output projection: nn.Linear(attention_dim, attention_dim, bias = False)
        head_size = attention_dim // num_heads
        self.heads = nn.ModuleList(
            [
                self.SingleHeadAttention(embedding_dim, head_size)
                for _ in range(num_heads)
            ]
        )
        self.proj = nn.Linear(attention_dim, attention_dim, bias = False)

    def forward(self, embedded: TensorType[float]) -> TensorType[float]:
        # Run each head on the input, concatenate outputs along dim = 2
        attention_heads = torch.cat([head(embedded) for head in self.heads], dim = 2)

        # Pass concatenated result through the output projection (W_O)
        output = self.proj(attention_heads)

        # Return result rounded to 4 decimal places
        return torch.round(output, decimals = 4)

    class SingleHeadAttention(nn.Module):
        def __init__(self, embedding_dim: int, attention_dim: int):
            super().__init__()
            torch.manual_seed(0)

            # Create three linear projections (Key, Query, Value) with bias = False
            # Instantiation order matters for reproducible weights: key, query, value
            self.key = nn.Linear(embedding_dim, attention_dim, bias = False)
            self.query = nn.Linear(embedding_dim, attention_dim, bias = False)
            self.value = nn.Linear(embedding_dim, attention_dim, bias = False)

        def forward(self, embedded: TensorType[float]) -> TensorType[float]:
            # 1. Project input through K, Q, V linear layers
            K = self.key(embedded)
            Q = self.query(embedded)
            V = self.value(embedded)

            # 2. Compute attention scores: (Q @ K^T) / sqrt(attention_dim)
            attention_dim = K.shape[-1]
            scores = (Q @ K.mT) / (attention_dim) ** 0.5

            # 3. Apply causal mask: use torch.tril(torch.ones(...)) to build lower-triangular matrix,
            #    then masked_fill positions where mask == 0 with float('-inf')
            context_length = embedded.shape[1]
            mask = torch.tril(torch.ones(context_length, context_length))
            scores = scores.masked_fill(mask == 0, float('-inf'))
        
            # 4. Apply softmax(dim = 2) to masked scores
            scores = torch.softmax(scores, dim = 2)             # Normalize attention weights

            # 5. Return scores @ V 
            return scores @ V    
