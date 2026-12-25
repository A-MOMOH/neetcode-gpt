import numpy as np
from numpy.typing import NDArray
import math

class Solution:

    def softmax(self, z: NDArray[np.float64]) -> NDArray[np.float64]:
        # z is a 1D NumPy array of logits
        # Hint: subtract max(z) for numerical stability before computing exp
        # return np.round(your_answer, 4)

        # max_z = max(z)
        # e_z = lambda x: math.exp(x - max_z)
        # sum_e = sum(np.vectorize(e_z)(z))
        # logits = (np.vectorize(e_z)(z)) / sum_e
        # return np.round(logits, 4)

        e_z = np.exp(z - np.max(z))
        sum_e_z = sum(e_z)

        return np.round(e_z / sum_e_z, 4)

