"""Mini capstone: streaming chatbot = RAG + conversation memory + trimming.
Run: python app.py      (type 'exit' to quit)"""
from common import MODEL, client
from rag import SYSTEM_RAG, Index, build_context, load_chunks

index = Index(load_chunks("kb"))
history = []                                               # short-term memory

print("DevDesk mini-bot ready. Ask about the refund policy or VPN.")
while True:
    q = input("\nyou> ").strip()
    if q.lower() in {"exit", "quit"}:
        break
    hits = index.search(q, k=3)                            # RETRIEVE
    system = {"role": "system", "content": SYSTEM_RAG.format(context=build_context(hits))}
    messages = [system] + history[-8:] + [{"role": "user", "content": q}]   # TRIM + AUGMENT
    print("bot> ", end="", flush=True)
    answer = ""
    for chunk in client.chat.completions.create(model=MODEL, messages=messages, stream=True, temperature=0.2):
        if chunk.choices and chunk.choices[0].delta.content:
            piece = chunk.choices[0].delta.content
            answer += piece
            print(piece, end="", flush=True)
    print()
    history += [{"role": "user", "content": q}, {"role": "assistant", "content": answer}]
