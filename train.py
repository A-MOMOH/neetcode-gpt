import torch
import torch.nn as nn
import torch.nn.functional as F

class Solution:
    def train(self, model: nn.Module, data: torch.Tensor, epochs: int, context_length: int, batch_size: int, lr: float) -> float:

        # 1. Initialize the AdamW optimizer
        optimizer = torch.optim.AdamW(model.parameters(), lr = lr)
        n_data = len(data)
        
        for epoch in range(epochs):
            torch.manual_seed(epoch)

            n_data = len(data)

            # 2. Sample random start indices and build X, Y batches
            # Range: [0, len(tokens) - context_length)
            start_indices = torch.randint(0, n_data - context_length, (batch_size,))
            X, Y = [], []

            for i in start_indices:
                X.append(data[i : i + context_length])
                Y.append(data[i + 1 : i + context_length + 1])

            X = torch.stack(X)  # Shape: (batch_size, context_length)
            Y = torch.stack(Y)  # Shape: (batch_size, context_length)

            # 3. Forward pass
            logits = model(X)   # Shape: (batch_size, context_length, vocab_size)
            
            # 4. Reshape for cross-entropy using B, T, C
            B, T, C = logits.shape
            logits_flat = logits.view(B * T, C)
            targets_flat = Y.view(B * T)
            loss = F.cross_entropy(logits_flat, targets_flat)

            # 5. Backward pass and weight update
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        # Return the final loss rounded to 4 decimals.
        return round(loss.item(), 4)

