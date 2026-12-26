"""LLMs are STATELESS. 'Memory' = you re-send the history. Plus trimming."""
from common import MODEL, client


def ask(messages):
    r = client.chat.completions.create(model=MODEL, messages=messages, max_tokens=60, temperature=0)
    return r.choices[0].message.content.strip()


print("1) No history sent:")
print("  ", ask([{"role": "user", "content": "What is my name?"}]))

print("\n2) History sent:")
history = [
    {"role": "user", "content": "Hi, my name is Shantanu."},
    {"role": "assistant", "content": "Nice to meet you, Shantanu!"},
    {"role": "user", "content": "What is my name?"},
]
print("  ", ask(history))


def trim(messages, keep_last=6):
    """Cheap context management: keep the system prompt + the last N messages."""
    system = [m for m in messages if m["role"] == "system"]
    rest = [m for m in messages if m["role"] != "system"]
    return system + rest[-keep_last:]


def summarize(messages):
    """Better context management: compress old turns into a summary."""
    text = "\n".join(f"{m['role']}: {m['content']}" for m in messages)
    return ask([{"role": "user", "content": f"Summarize this chat in 2 lines, keep names and facts:\n{text}"}])


print("\n3) Summary of the old turns:")
print("  ", summarize(history[:2]))
print("\n4) After trimming to the last 2 messages the model sees", len(trim(history, 2)), "messages")
