"""STEPS 7-8: sampling and the KV cache.
  python generate.py --prompt "ROMEO:" --temperature 0.8 --top_k 40
  python generate.py --compare          # proves KV cache gives the SAME text, faster"""
import argparse
import time

import torch

from model import load_checkpoint, pick_device


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prompt", default="First Citizen:\n")
    p.add_argument("--max_new", type=int, default=300)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top_k", type=int, default=None)
    p.add_argument("--top_p", type=float, default=None)
    p.add_argument("--no_cache", action="store_true")
    p.add_argument("--compare", action="store_true")
    a = p.parse_args()

    device = pick_device()
    model, tok = load_checkpoint("ckpt.pt", device)
    idx = torch.tensor([tok.encode(a.prompt)], device=device)

    if a.compare:
        n = min(a.max_new, model.c.block_size - idx.size(1) - 1)
        t = time.time(); slow = model.generate(idx, n, temperature=0, use_cache=False); t_slow = time.time() - t
        t = time.time(); fast = model.generate(idx, n, temperature=0, use_cache=True); t_fast = time.time() - t
        print(f"without KV cache: {t_slow:.2f}s | with KV cache: {t_fast:.2f}s | speedup x{t_slow / max(t_fast, 1e-9):.1f}")
        print("identical output:", torch.equal(slow, fast))
        return

    out = model.generate(idx, a.max_new, a.temperature, a.top_k, a.top_p, use_cache=not a.no_cache)
    print(tok.decode(out[0]))


if __name__ == "__main__":
    main()
