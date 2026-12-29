from typing import Dict, List, Tuple

class Solution:
    def build_vocab(self, text: str) -> Tuple[Dict[str, int], Dict[int, str]]:
        # Return (stoi, itos) where:
        # - stoi maps each unique character to a unique integer (sorted alphabetically)
        # - itos is the reverse mapping (integer to character)
        char_set = sorted(set(text))
        stoi, itos = {}, {}
        uniq_id = 0

        for char in char_set:
            stoi[char] = uniq_id
            itos[uniq_id] = char

            uniq_id += 1

        return (stoi, itos)

    def encode(self, text: str, stoi: Dict[str, int]) -> List[int]:
        # Convert a string to a list of integers using stoi mapping
        return [stoi[char] for char in text if char in stoi]

    def decode(self, ids: List[int], itos: Dict[int, str]) -> str:
        # Convert a list of integers back to a string using itos mapping
        return "".join(itos[an_id] for an_id in ids if an_id in itos)
