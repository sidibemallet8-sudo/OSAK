import argparse
import csv
import os

import torch
import torch.nn.functional as F

from osak import OSAK


def make_xor(seed: int, n: int = 256):
    generator = torch.Generator().manual_seed(seed)
    x = torch.randint(0, 2, (n, 2), generator=generator).float()
    return x, (x[:, 0] != x[:, 1]).long()


def main():
    parser = argparse.ArgumentParser(description="Single-seed XOR smoke experiment")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--epochs", type=int, default=201)
    parser.add_argument("--output", default="results/xor_smoke.csv")
    args = parser.parse_args()
    if args.epochs < 1: parser.error("epochs must be positive")
    torch.manual_seed(args.seed); torch.set_num_threads(1)
    x, y = make_xor(args.seed)
    model = OSAK(2, 2, latent_dim=16, num_units=4, max_steps=3, k_neighbors=2)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
    for _ in range(args.epochs):
        model.train(); loss = F.cross_entropy(model(x)["logits"], y)
        optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
    model.eval()
    with torch.no_grad():
        logits = model(x)["logits"]
        accuracy = (logits.argmax(-1) == y).float().mean().item()
        final_loss = F.cross_entropy(logits, y).item()
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["seed", "epochs", "loss", "accuracy"])
        writer.writeheader(); writer.writerow({"seed": args.seed, "epochs": args.epochs,
                                                 "loss": final_loss, "accuracy": accuracy})
    print(f"seed={args.seed} epochs={args.epochs} loss={final_loss:.6f} accuracy={accuracy:.4f}")


if __name__ == "__main__":
    main()
