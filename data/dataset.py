import torch
from typing import List, Tuple

class Solution:
    def batch_loader(self, raw_dataset: str, context_length: int, batch_size: int) -> Tuple[List[List[str]], List[List[str]]]:

        torch.manual_seed(0)
        
        # 1. Tokenize by splitting on whitespace: raw_dataset.split()
        dataset = raw_dataset.split()
        n_data = len(dataset)

        # 2. Generate batch_size random start indices using torch.randint()
        #    Range: [0, len(tokens) - context_length)
        start_indices = torch.randint(0, n_data - context_length, (batch_size,))

        # 3. For each index i, X = tokens[i:i+context_length], Y = tokens[i+1:i+1+context_length]
        X, Y = [], []

        for i in start_indices:
            X.append(dataset[i : i + context_length])
            Y.append(dataset[i + 1 : i + context_length + 1])

        return X, Y