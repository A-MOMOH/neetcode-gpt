import numpy as np
from numpy.typing import NDArray
from typing import Tuple

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

class Solution:
    def backward(self, x: NDArray[np.float64], w: NDArray[np.float64], b: float, y_true: float) -> Tuple[NDArray[np.float64], float]:
        # x: 1D input array
        # w: 1D weight array
        # b: scalar bias
        # y_true: true target value
        #
        # Forward: z = dot(x, w) + b, y_hat = sigmoid(z)
        # Loss: L = 0.5 * (y_hat - y_true)^2
        # Return: (dL_dw rounded to 5 decimals, dL_db rounded to 5 decimals)

        # Forward Pass
        z_forward = np.dot(x, w) + b
        y_pred = sigmoid(z_forward)

        # Backward Pass
        dL_dyPred = y_pred - y_true
        dyPred_dz = y_pred * (1 - y_pred)

        dL_dz = dL_dyPred * dyPred_dz

        dL_dw = dL_dz * x
        dL_db = dL_dz * 1.0

        return np.round(dL_dw, 5), np.round(dL_db, 5)