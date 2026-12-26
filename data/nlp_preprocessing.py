import torch
import torch.nn as nn
from torchtyping import TensorType
from typing import List

class Solution:
    def get_dataset(self, positive: List[str], negative: List[str]) -> TensorType[float]:
        
        # Split sentences into unique words first
        unique_words = {word for sentence in positive + negative for word in sentence.split()}
        
        # Sort the set afterward
        sorted_words = sorted(unique_words)

        # Build vocabulary: collect all unique words, sort them, assign integer IDs starting at 1
        vocab = {word: index for index, word in enumerate(sorted_words, start = 1)}

        # Encode each sentence by replacing words with their IDs
        positive_encode = [[vocab[word] for word in sentence.split()] for sentence in positive]
        negative_encode = [[vocab[word] for word in sentence.split()] for sentence in negative]

        # Combine positive + negative into one list of tensors
        tensors = [torch.tensor(sentence_ids, dtype = torch.float) for sentence_ids in positive_encode + negative_encode]

        # Pad shorter sequences with 0s using nn.utils.rnn.pad_sequence(tensors, batch_first = True)
        return nn.utils.rnn.pad_sequence(tensors, batch_first = True)