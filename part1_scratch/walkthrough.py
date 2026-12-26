"""See EVERY step from your notes with real numbers.   python walkthrough.py --text "First Cit" """
import argparse

import torch
import torch.nn.functional as F

from model import load_checkpoint, pick_device

p = argparse.ArgumentParser()
p.add_argument("--text", default="First Cit")
a = p.parse_args()

device = pick_device()
model, tok = load_checkpoint("ckpt.pt", device)
torch.set_printoptions(precision=3, sci_mode=False, linewidth=160)


def title(s):
    print("\n" + "=" * 70 + f"\n{s}\n" + "=" * 70)


with torch.no_grad():
    title("STEP 1-2  text -> tokens -> integer IDs")
    ids = tok.encode(a.text)
    print("text   :", repr(a.text))
    print("tokens :", list(a.text))
    print("ids    :", ids)
    idx = torch.tensor([ids], device=device)
    T = idx.size(1)

    title("STEP 3  token embedding (lookup table row per ID)")
    te = model.tok_emb(idx)
    print("shape:", tuple(te.shape), " = (batch, tokens, d_model)")
    print(f"vector of token {a.text[0]!r}, first 6 numbers:", te[0, 0, :6])

    title("STEP 4  add positional information")
    pe = model.pos_emb(torch.arange(T, device=device))
    x = te + pe
    print("embedding + position = input, shape:", tuple(x.shape))

    title("STEP 5-6  transformer blocks")
    for i, blk in enumerate(model.blocks):
        a_out, _ = blk.attn(blk.ln1(x))          # LayerNorm -> Attention
        x = x + a_out                            # residual ADD
        x = x + blk.mlp(blk.ln2(x))              # LayerNorm -> MLP -> residual ADD
        print(f"block {i}: output shape {tuple(x.shape)}  (same shape in, same shape out)")

    title("STEP 6  attention weights, block 0 / head 0 (rows = who is looking, cols = who is seen)")
    w = model.blocks[0].attn.last_weights[0, 0]
    shown = min(T, 10)
    print("      " + " ".join(f"{c!r:>6}" for c in list(a.text)[:shown]))
    for r in range(shown):
        print(f"{a.text[r]!r:>5} " + " ".join(f"{w[r, c].item():6.2f}" for c in range(shown)))
    print("-> zeros above the diagonal = CAUSAL MASK (no peeking at the future). Each row sums to 1.")

    title("STEP 7  final norm -> LM head -> logits -> softmax -> probabilities")
    logits = model.lm_head(model.ln_f(x))[0, -1]
    print("logits shape:", tuple(logits.shape), "= one score for every token in the vocabulary")
    probs = F.softmax(logits, dim=-1)
    top = torch.topk(probs, 5)
    print("top-5 next tokens:")
    for pr, i in zip(top.values, top.indices):
        print(f"   {tok.itos[int(i)]!r:>6}  {pr.item() * 100:5.1f}%")

    print("\nTemperature reshapes the SAME logits:")
    for temp in (0.3, 1.0, 2.0):
        pt = F.softmax(logits / temp, dim=-1)
        print(f"   temperature {temp}: top-1 probability = {pt.max().item() * 100:5.1f}%  (higher temp = flatter = more random)")

    title("STEP 8  KV cache")
    _, _, caches = model(idx)
    k, v = caches[0]
    print(f"after prefill, block 0 stores K and V of shape {tuple(k.shape)} = (batch, heads, tokens, head_dim)")
    print("each new token only computes ITS OWN q, k, v and appends k, v to this cache.")
