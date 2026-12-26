"""STEP 2 - Tokenizer (character level, so you can see every move).
Real LLMs use subword BPE (see demo_tokens.py), the idea is identical:
text -> pieces -> integer IDs, and IDs -> text."""


class CharTokenizer:
    def __init__(self, chars):
        self.chars = list(chars)
        self.stoi = {c: i for i, c in enumerate(self.chars)}   # char -> id
        self.itos = {i: c for i, c in enumerate(self.chars)}   # id -> char

    @classmethod
    def from_text(cls, text):
        return cls(sorted(set(text)))

    @property
    def vocab_size(self):
        return len(self.chars)

    def encode(self, s):
        missing = [c for c in s if c not in self.stoi]
        if missing:
            raise KeyError(f"Characters not in vocabulary: {sorted(set(missing))}")
        return [self.stoi[c] for c in s]

    def decode(self, ids):
        return "".join(self.itos[int(i)] for i in ids)
