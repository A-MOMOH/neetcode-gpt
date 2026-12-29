from typing import List, Dict

class Solution:
    def tokenize_numbers(self, numbers: List[int], vocab: Dict[str, int]) -> List[List[str]]:
        # Tokenize each number using greedy left-to-right longest match.
        # Return a list of token lists showing how each number gets split.
        result = []
        
        for num in numbers:
            text = str(num)
            tokens = []
            i = 0
            n = len(text)

            while i < n:
                token_found = False
            
                for end in range(n, i, -1):
                    if text[i:end] in vocab:
                        tokens.append(text[i:end])
                        i = end
                        token_found = True
                        break
                    
                if not token_found:
                    tokens.append(text[i])
                    i += 1
            
            result.append(tokens)

        return result
            

    def count_tokens(self, text: str, vocab: Dict[str, int]) -> int:
        # Count how many tokens the text uses with greedy tokenization.
        # Use greedy left-to-right longest match.
        i, count = 0, 0
        n = len(text)

        while i < n:
            token_found = False
            
            for end in range(n, i, -1):
                if text[i:end] in vocab:
                    count += 1
                    i = end
                    token_found = True
                    break

            if not token_found:
                count += 1
                i += 1

        return count

    def fertility_score(self, text: str, vocab: Dict[str, int]) -> float:
        # Compute tokens-per-word ratio (fertility).
        # Higher = more expensive and less efficient.
        # Round to 4 decimal places.
        words = text.split()

        if not words:
            return 0.0

        return round(self.count_tokens(text, vocab) / len(words), 4)