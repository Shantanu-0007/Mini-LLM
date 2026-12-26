"""See RAG fix hallucination: same question WITHOUT and WITH retrieved context."""
from common import MODEL, client
from rag import SYSTEM_RAG, Index, build_context, load_chunks

chunks = load_chunks("kb")
print(f"loaded {len(chunks)} chunks")
index = Index(chunks)

q = "How many days do I have to ask for a refund?"
hits = index.search(q, k=3)
print("\nTop matches (cosine similarity):")
for score, c in hits:
    print(f"  {score:.3f}  [{c['source']}]  {c['text'][:70]!r}...")


def ask(messages):
    return client.chat.completions.create(model=MODEL, messages=messages, temperature=0).choices[0].message.content


print("\n--- WITHOUT context (model guesses) ---")
print(ask([{"role": "user", "content": q}]))
print("\n--- WITH context (open-book exam) ---")
print(ask([{"role": "system", "content": SYSTEM_RAG.format(context=build_context(hits))},
           {"role": "user", "content": q}]))
