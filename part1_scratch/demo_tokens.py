"""Char-level vs real BPE tokenizers (what ChatGPT-style models use)."""
import tiktoken

enc = tiktoken.get_encoding("cl100k_base")
for text in ["Hello ChatGPT", "learning", "unbelievably", "Machine Learning!", "नमस्ते", "😀"]:
    ids = enc.encode(text)
    print(f"{text!r:22} -> {len(ids)} tokens: {[enc.decode([i]) for i in ids]}  ids={ids}")
print("\nNotice: common words = 1 token, rare words split into pieces, non-English/emoji cost more tokens.")
