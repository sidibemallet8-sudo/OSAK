import torch

from osak import OSAK


def test_forward_shape_vector_and_sequence():
    model = OSAK(input_dim=4, output_dim=3, latent_dim=16, num_units=4, max_steps=3)
    assert model(torch.randn(8, 4))["logits"].shape == (8, 3)
    assert model(torch.randn(8, 5, 4))["logits"].shape == (8, 3)


def test_masked_sequence_pooling_and_validation():
    model = OSAK(input_dim=2, output_dim=2, latent_dim=8, num_units=3, max_steps=2)
    x = torch.randn(2, 4, 2)
    mask = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 1]], dtype=torch.bool)
    assert model(x, mask=mask)["logits"].shape == (2, 2)


def test_backward_reaches_adaptive_modules():
    model = OSAK(input_dim=4, output_dim=2, latent_dim=12, num_units=3, max_steps=3)
    result = model(torch.randn(5, 4))
    result["logits"].square().mean().backward()
    for module in (model.encoder, model.topology, model.operators, model.controller):
        assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in module.parameters())


def test_trace_is_normalized_and_bounded():
    model = OSAK(input_dim=2, output_dim=2, latent_dim=8, num_units=4, max_steps=4)
    trace = model(torch.randn(6, 2))["trace"]
    assert trace["halt_weights"].shape == (6, 4)
    assert torch.allclose(trace["halt_weights"].sum(dim=1), torch.ones(6), atol=1e-5)
    assert torch.all((trace["expected_steps"] >= 1) & (trace["expected_steps"] <= 4))
    assert trace["active_edge_counts"].shape == (6, 4)
    assert trace["operator_weights"].shape == (6, 4, 4, 4)


def test_deterministic_eval_and_parameter_count():
    model = OSAK(input_dim=2, output_dim=2, latent_dim=8, num_units=3, max_steps=2).eval()
    x = torch.randn(2, 2)
    with torch.no_grad():
        first, second = model(x), model(x)
    assert torch.equal(first["logits"], second["logits"])
    assert OSAK.parameter_count(model) > 0
