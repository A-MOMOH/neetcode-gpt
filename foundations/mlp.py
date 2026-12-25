import numpy as np
from numpy.typing import NDArray
from typing import List

def relu(z):
    return np.maximum(0, z)

class Solution:
    def forward(self, x: NDArray[np.float64], weights: List[NDArray[np.float64]], biases: List[NDArray[np.float64]]) -> NDArray[np.float64]:
        # x: 1D input array
        # weights: list of 2D weight matrices
        # biases: list of 1D bias vectors
        # Apply ReLU after each hidden layer, no activation on output layer
        # return np.round(your_answer, 5)

        """
        n = len(weights)

        # Edge case: single-layer network (no hidden layers, no ReLU)
        if n == 1:
            y_pred = np.dot(weights[0].T, x) + biases[0]
            return np.round(y_pred, 5)

        # Multi-layer network (n >= 2)
        z_list = []
        a_list = []

        z_list.append(np.dot(weights[0].T, x) + biases[0])
        a_list.append(relu(z_list[0]))

        for i in range(1, n - 1):
            z_list.append(np.dot(weights[i].T, a_list[i - 1]) + biases[i])
            a_list.append(relu(z_list[i]))

        y_pred = np.dot(weights[n - 1].T, a_list[n - 2]) + biases[n - 1]

        return np.round(y_pred, 5)
        """
        
        a = x
        
        # Loop through all the hidden layers (all layers except the last one)
        for W, b in zip(weights[:-1], biases[:-1]):
            z = np.dot(W.T, a) + b
            a = relu(z)

        y_pred = np.dot(weights[-1].T, a) + biases[-1]

        return np.round(y_pred, 5)
