"""Temperature and top_p on a real model. Same prompt, several runs."""
from common import MODEL, client

PROMPT = [{"role": "user", "content": "Give me a one-line startup name for a chai-delivery drone company."}]


def run(label, n=3, **kw):
    print(f"\n{label}")
    for _ in range(n):
        r = client.chat.completions.create(model=MODEL, messages=PROMPT, max_tokens=40, **kw)
        print("  -", r.choices[0].message.content.strip().replace("\n", " "))


run("temperature=0   (near-deterministic: answers should match)", temperature=0)
run("temperature=1.2 (creative: answers should differ)", temperature=1.2)
run("temperature=1.0, top_p=0.1 (only the most likely tokens allowed)", temperature=1.0, top_p=0.1)
