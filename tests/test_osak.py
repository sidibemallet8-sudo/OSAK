import torch

from osak import OSAK


def test_forward_shape():
    model = OSAK(input_dim=4, output_dim=3, latent_dim=16, num_units=4, max_steps=3)
    x = torch.randn(8, 4)
    result = model(x)
    assert result["logits"].shape == (8, 3)


def test_backward_has_gradients():
    model = OSAK(input_dim=4, output_dim=2, latent_dim=16, num_units=4, max_steps=3)
    x = torch.randn(5, 4)
    result = model(x)
    result["logits"].sum().backward()
    assert model.encoder.projection.weight.grad is not None


def test_structural_trace_exists():
    model = OSAK(input_dim=2, output_dim=2, latent_dim=16, num_units=4, max_steps=2)
    result = model(torch.tensor([[0.0, 1.0]], dtype=torch.float32))
    trace = result["trace"]
    assert trace["active_edges"].shape == (1, 4, 4)
    assert len(trace["operator_weights"]) == 2
