import numpy as np
from numpy.typing import NDArray
import math


class Solution:

    def binary_cross_entropy(self, y_true: NDArray[np.float64], y_pred: NDArray[np.float64]) -> float:
        # y_true: true labels (0 or 1)
        # y_pred: predicted probabilities
        # Hint: add a small epsilon (1e-7) to y_pred to avoid log(0)
        # return round(your_answer, 4)
        """
        p_func = lambda y, p: y * np.log(p + 1e-7)
        q_func = lambda y, p: (1 - y) * np.log(1 - p + 1e-7)
        p = np.vectorize(p_func)(y_true, y_pred)
        q = np.vectorize(q_func)(y_true, y_pred)

        total_loss = np.sum(p + q) / len(y_true)

        return np.round(-total_loss, 4)
        """
        epsilon = 1e-7
        y_pred = np.clip(y_pred, epsilon, 1.0 - epsilon)
        
        entropy_arr = (y_true * np.log(y_pred)) + ((1.0 - y_true) * np.log(1.0 - y_pred))
    
        return np.round(-np.mean(entropy_arr), 4)
        

    def categorical_cross_entropy(self, y_true: NDArray[np.float64], y_pred: NDArray[np.float64]) -> float:
        # y_true: one-hot encoded true labels (shape: n_samples x n_classes)
        # y_pred: predicted probabilities (shape: n_samples x n_classes)
        # Hint: add a small epsilon (1e-7) to y_pred to avoid log(0)
        # return round(your_answer, 4)

        epsilon = 1e-7

        y_pred = np.clip(y_pred, epsilon, 1.0 - epsilon)

        entropy_arr = y_true * np.log(y_pred)

        sum_entropy_arr = -np.sum(entropy_arr, axis = -1)

        return np.round(np.mean(sum_entropy_arr), 4)