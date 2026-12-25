import torch
import torch.nn as nn
from typing import List, Dict


class Solution:

    def compute_activation_stats(self, model: nn.Module, x: torch.Tensor) -> List[Dict[str, float]]:
        # Forward pass through model layer by layer
        # After each nn.Linear, record: mean, std, dead_fraction
        # Run with torch.no_grad(). Round to 4 decimals.
        activation_stats = []

        with torch.no_grad():

            for layer in model:
                x = layer(x)
                
                if isinstance(layer, nn.Linear):
                    mean_val = round(x.mean().item(), 4)
                    std_val = round(x.std().item(), 4)
                    dead_val = round((x <= 0).all(dim = 0).float().mean().item(), 4)

                    activation_stats.append(
                        {"mean": mean_val, "std": std_val, "dead_fraction": dead_val}
                    )

        return activation_stats


    def compute_gradient_stats(self, model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> List[Dict[str, float]]:
        # Forward + backward pass with nn.MSELoss
        # For each nn.Linear layer's weight gradient, record: mean, std, norm
        # Call model.zero_grad() first. Round to 4 decimals.
        
        model.zero_grad()

        # Forward and backward pass
        output = model(x)
        loss = nn.MSELoss()(output, y)
        loss.backward()

        gradient_stats = []

        for layer in model.modules():
            if isinstance(layer, nn.Linear) and layer.weight.grad is not None:
                grad = layer.weight.grad

                mean_val = round(grad.mean().item(), 4)
                std_val = round(grad.std().item(), 4)
                norm_val = round(grad.norm().item(), 4)

                gradient_stats.append({"mean": mean_val, "std": std_val, "norm": norm_val})
        
        return gradient_stats


    def diagnose(self, activation_stats: List[Dict[str, float]], gradient_stats: List[Dict[str, float]]) -> str:
        # Classify network health based on the stats
        # Return: 'dead_neurons', 'exploding_gradients', 'vanishing_gradients', or 'healthy'
        # Check in priority order (see problem description for thresholds)
        
        # Check for dead neurons across any layer
        for stat in activation_stats:
            if stat["dead_fraction"] > 0.5:
                return "dead_neurons"

        # Check for exploding gradients across any layer
        for stat in gradient_stats:
            if stat["norm"] > 1000:
                return "exploding_gradients"

        # Check for vanishing gradients in the last layer
        if gradient_stats[-1]["norm"] < 1e-5:
            return "vanishing_gradients"

        # Check activation standard deviation across all layers
        for stat in activation_stats:
            if stat["std"] < 0.1:
                return "vanishing_gradients"

        for stat in activation_stats:
            if stat["std"] > 10.0:
                return "exploding_gradients"

        
        # If all checks pass, return as healthy
        return "healthy"