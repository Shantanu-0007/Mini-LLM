"""LLM API basics: messages, roles, usage (tokens), streaming, time-to-first-token."""
import time

from common import MODEL, client

messages = [
    {"role": "system", "content": "You are a concise tutor."},
    {"role": "user", "content": "Explain tokenization in 2 lines."},
]

print("--- normal call ---")
r = client.chat.completions.create(model=MODEL, messages=messages)
print(r.choices[0].message.content)
print("\nusage reported by the API:", r.usage)

try:  # compare with a LOCAL token count (different tokenizer, so only approximately equal)
    import tiktoken
    enc = tiktoken.get_encoding("cl100k_base")
    local = sum(len(enc.encode(m["content"])) for m in messages)
    print(f"local tiktoken estimate of prompt tokens: ~{local} (API adds a few for chat formatting)")
except Exception:
    pass

print("\n--- streaming ---")
t0, first = time.time(), None
for chunk in client.chat.completions.create(model=MODEL, messages=messages, stream=True):
    if not chunk.choices:
        continue
    piece = chunk.choices[0].delta.content
    if piece:
        if first is None:
            first = time.time() - t0
        print(piece, end="", flush=True)
print(f"\n\ntime to first token: {first:.2f}s | total: {time.time() - t0:.2f}s")
