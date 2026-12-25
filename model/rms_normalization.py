import numpy as np
from typing import List


class Solution:
    def rms_norm(self, x: List[float], gamma: List[float], eps: float) -> List[float]:
        # Implement RMS Normalization (similar to LayerNorm but without mean centering or beta)
        # Normalize x, then scale by gamma
        # Return result rounded to 4 decimal places as a list

        # Convert inputs to numpy arrays for vectorized operations
        x = np.array(x, dtype = float)
        gamma = np.array(gamma, dtype = float)

        n = len(x)
        
        x_rms = (np.mean(x ** 2) + eps) ** 0.5
        x_hat = x / x_rms

        output = gamma * x_hat

        return np.round(output, 4).tolist()