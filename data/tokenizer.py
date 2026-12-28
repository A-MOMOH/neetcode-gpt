from typing import List


class Solution:
    def get_merges(self, corpus: str, num_merges: int) -> List[List[str]]:
        # 1. Split corpus into a list of individual characters
        corpus_list = list(corpus)
        merge = []

        # 2. For each merge step:
        for _ in range(num_merges):
            
            # Early stopping (if there is no other element to merge with)
            if len(corpus_list) <= 1:
                break 
            
            # a. Count frequency of all adjacent token pairs
            n = len(corpus_list)
            token_pair_freq = {}

            for i in range(n - 1):
                byte_a = corpus_list[i]
                byte_b = corpus_list[i + 1]

                if (byte_a, byte_b) not in token_pair_freq:
                    token_pair_freq[(byte_a, byte_b)] = 1

                else:
                    token_pair_freq[(byte_a, byte_b)] += 1

            # b. Find the most frequent pair (break ties lexicographically)
            best_pair = None
            max_freq = 0
            
            for pair, freq in token_pair_freq.items():
                if freq > max_freq or (freq == max_freq and pair < best_pair):
                    best_pair = pair
                    max_freq = freq
            
            # c. Merge all non-overlapping occurrences left to right
            new_corpus_list = []
            i = 0
            
            while i < len(corpus_list):
                # Check if we have a pair left and it matches best_pair
                if i < len(corpus_list) - 1 and (corpus_list[i], corpus_list[i + 1]) == best_pair:
                    new_corpus_list.append(corpus_list[i] + corpus_list[i + 1])
                    i += 2  # Skip both merged tokens (handles non-overlapping automatically)
                    
                else:
                    new_corpus_list.append(corpus_list[i])
                    i += 1
                    
            corpus_list = new_corpus_list
            
            # d. Record the merge as [token_a, token_b]
            merge.append(list(best_pair))

        
        # 3. Return the list of merges performed
        return merge