"""TRAINING: teach the model to predict the next character.
Run:  python train.py            (about 5-10 min on a normal laptop CPU)
      python train.py --steps 500   (quick test)
Loss starts near ln(65) = 4.17 (pure guessing) and should fall to roughly 1.6-2.0."""
import argparse
import math
import pathlib
import urllib.request
from dataclasses import asdict

import torch

from model import GPT, Config, pick_device
from tokenizer import CharTokenizer

URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
DATA = pathlib.Path("data/input.txt")


def get_text():
    if not DATA.exists():
        DATA.parent.mkdir(exist_ok=True)
        print("Downloading tiny-shakespeare (~1 MB)...")
        urllib.request.urlretrieve(URL, DATA)
    return DATA.read_text(encoding="utf-8")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--block", type=int, default=128)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--embd", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    a = p.parse_args()

    device = pick_device()
    torch.manual_seed(1337)
    text = get_text()
    tok = CharTokenizer.from_text(text)
    data = torch.tensor(tok.encode(text), dtype=torch.long)
    n = int(0.9 * len(data))
    train, val = data[:n], data[n:]

    cfg = Config(vocab_size=tok.vocab_size, block_size=a.block, n_layer=a.layers, n_head=a.heads, n_embd=a.embd)
    model = GPT(cfg).to(device)
    print(f"device={device}  vocab={tok.vocab_size}  params={sum(p.numel() for p in model.parameters())/1e6:.2f}M")
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)

    def batch(split):
        d = train if split == "train" else val
        ix = torch.randint(len(d) - cfg.block_size - 1, (a.batch,))
        x = torch.stack([d[i:i + cfg.block_size] for i in ix])          # input tokens
        y = torch.stack([d[i + 1:i + 1 + cfg.block_size] for i in ix])  # same text shifted by 1 = the "answers"
        return x.to(device), y.to(device)

    @torch.no_grad()
    def evaluate():
        model.eval()
        out = {s: sum(model(*batch(s))[1].item() for _ in range(20)) / 20 for s in ("train", "val")}
        model.train()
        return out

    model.train()
    for step in range(a.steps + 1):
        warm = min(1.0, (step + 1) / 100)
        cosine = 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / max(1, a.steps)))
        for g in opt.param_groups:
            g["lr"] = a.lr * warm * cosine
        if step % 200 == 0:
            e = evaluate()
            print(f"step {step:5d} | train loss {e['train']:.3f} | val loss {e['val']:.3f}")
        x, y = batch("train")
        _, loss, _ = model(x, y)                       # forward pass + loss
        opt.zero_grad(set_to_none=True)
        loss.backward()                                # backpropagation
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()                                     # update the weights

    torch.save({"model": model.state_dict(), "config": asdict(cfg), "chars": tok.chars}, "ckpt.pt")
    print("Saved ckpt.pt  ->  now run: python generate.py  and  python walkthrough.py")


if __name__ == "__main__":
    main()
