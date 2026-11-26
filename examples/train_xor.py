import torch
import torch.nn.functional as F

from osak import OSAK


def xor_dataset(seed: int = 7, n: int = 128):
    generator = torch.Generator().manual_seed(seed)
    x = torch.randint(0, 2, (n, 2), generator=generator).float()
    y = (x[:, 0] != x[:, 1]).long()
    return x, y


def main():
    torch.manual_seed(7)
    torch.set_num_threads(1)
    x, y = xor_dataset()
    model = OSAK(input_dim=2, output_dim=2, latent_dim=16, num_units=4, max_steps=3)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.02)

    for epoch in range(201):
        model.train()
        result = model(x)
        loss = F.cross_entropy(result["logits"], y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if epoch % 50 == 0:
            with torch.no_grad():
                accuracy = (model(x)["logits"].argmax(dim=-1) == y).float().mean().item()
            print(f"epoch={epoch:03d} loss={loss.item():.6f} accuracy={accuracy:.4f}")


if __name__ == "__main__":
    main()
