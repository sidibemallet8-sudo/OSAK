import torch
import torch.nn.functional as F

from osak import DynamicTopologyGenerator, OSAK, sparse_neighbor_aggregate


def test_forward_and_shapes_cpu():
    model = OSAK(4, 3, latent_dim=12, num_units=5, max_steps=3, k_neighbors=2)
    result = model(torch.randn(7, 4))
    assert result["logits"].shape == (7, 3)
    assert result["trace"]["neighbor_indices"].shape == (7, 3, 5, 2)
    assert result["trace"]["steps_executed"].eq(3).all()


def test_topk_clamps_and_indices_valid():
    topology = DynamicTopologyGenerator(8, 4, 99)
    indices, weights, _ = topology(torch.randn(2, 4, 8))
    assert indices.shape == (2, 4, 4)
    assert torch.all((indices >= 0) & (indices < 4))
    assert torch.allclose(weights.sum(-1), torch.ones(2, 4), atol=1e-6)


def test_k_zero_and_sparse_zero_weight_edges():
    states = torch.randn(2, 3, 4)
    ids = torch.empty(2, 3, 0, dtype=torch.long)
    weights = torch.empty(2, 3, 0)
    assert torch.equal(sparse_neighbor_aggregate(states, ids, weights), torch.zeros_like(states))
    ids = torch.zeros(2, 3, 2, dtype=torch.long)
    weights = torch.zeros(2, 3, 2)
    assert torch.equal(sparse_neighbor_aggregate(states, ids, weights), torch.zeros_like(states))


def test_sparse_aggregate_gather_and_gradients():
    states = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4).requires_grad_()
    indices = torch.tensor([[[0, 2], [1, 0], [2, 1]], [[2, 1], [0, 1], [1, 2]]])
    weights = torch.full((2, 3, 2), 0.5, requires_grad=True)
    output = sparse_neighbor_aggregate(states, indices, weights)
    expected = torch.stack([states[b, indices[b]].mean(1) for b in range(2)])
    assert torch.allclose(output, expected)
    output.square().sum().backward()
    assert states.grad is not None and weights.grad is not None


def test_bad_indices_and_nonfinite_raise():
    states = torch.randn(1, 2, 3)
    try:
        sparse_neighbor_aggregate(states, torch.tensor([[[3], [0]]]), torch.ones(1, 2, 1))
        assert False, "expected out-of-range exception"
    except IndexError:
        pass
    invalid = states.clone(); invalid[0, 0, 0] = float("inf")
    try:
        sparse_neighbor_aggregate(invalid, torch.zeros(1, 2, 1, dtype=torch.long), torch.ones(1, 2, 1))
        assert False, "expected nonfinite exception"
    except ValueError:
        pass


def test_topology_gradient_reaches_and_updates_edge_logits():
    torch.manual_seed(19)
    model = OSAK(3, 2, latent_dim=8, num_units=4, max_steps=2, k_neighbors=2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    before = model.topology.edge_logits.weight.detach().clone()
    loss = model(torch.randn(5, 3))["logits"].square().mean()
    loss.backward()
    grad = model.topology.edge_logits.weight.grad
    assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0
    optimizer.step()
    assert not torch.equal(before, model.topology.edge_logits.weight)


def test_controller_current_state_and_eval_early_stop():
    model = OSAK(2, 2, latent_dim=8, num_units=3, max_steps=4, k_neighbors=1).eval()
    with torch.no_grad():
        model.controller.predictor[-1].weight.zero_()
        model.controller.predictor[-1].bias.fill_(10)
    result = model(torch.randn(3, 2))
    assert torch.equal(result["trace"]["steps_executed"], torch.ones(3, dtype=torch.long))
    assert result["trace"]["neighbor_indices"].shape[1] == 1
    assert torch.isfinite(result["logits"]).all()


def test_controller_forces_max_step_and_trace_padding():
    model = OSAK(2, 2, latent_dim=8, num_units=3, max_steps=3, k_neighbors=2).eval()
    with torch.no_grad():
        model.controller.predictor[-1].weight.zero_()
        model.controller.predictor[-1].bias.fill_(-10)
    trace = model(torch.randn(2, 2))["trace"]
    assert torch.equal(trace["steps_executed"], torch.full((2,), 3))
    assert torch.all(trace["neighbor_indices"] >= 0)


def test_xor_cpu_optimizer_update_smoke():
    torch.manual_seed(7)
    x = torch.tensor([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
    y = torch.tensor([0, 1, 1, 0])
    model = OSAK(2, 2, latent_dim=12, num_units=4, max_steps=3, k_neighbors=2)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    loss = F.cross_entropy(model(x)["logits"], y)
    optimizer.zero_grad(); loss.backward(); optimizer.step()
    assert torch.isfinite(loss)
    assert model.topology.edge_logits.weight.grad is not None
