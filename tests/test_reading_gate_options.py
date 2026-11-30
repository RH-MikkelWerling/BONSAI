"""Exploratory reading-gate check (29 November 2026): opt-in options for the
outcome-specific attention reading. Defaults must reproduce the registered
initialisation, checkpoint layout and optimizer bit-for-bit."""
import math
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from opera.modules.lightningmodules.OperaContrastiveModule import OperaContrastiveModule
from opera.modules.networks.opera_nets import OperaContrastiveModel, OutcomeAttentionReadout
from test_router_axis_separation import _Encoder

GATE = math.atanh(0.5)


def _same(a, b):
    # Bitwise, with unset (NaN) buffers counted equal.
    return a.shape == b.shape and a.dtype == b.dtype and torch.equal(
        torch.nan_to_num(a, nan=1234.5), torch.nan_to_num(b, nan=1234.5)) and torch.equal(a.isnan(), b.isnan())


def _settings(**options):
    settings = {"loss_weight": 1.0, "contrastive_loss_weight": 0.0, "objective": "horizon_bce",
                "head_mode": "linear", "readout_mode": "outcome_attention",
                "interval_boundaries_days": [30, 365], "no_competing_outcomes": [],
                "fine_names": ["A", "B", "C"], "attention_own_corrections": True,
                "attention_own_rank": 4, "adapter_residual_scale": 0.7}
    settings.update(options)
    return settings


def _build(seed=0, **options):
    torch.manual_seed(seed)
    model = OperaContrastiveModel(
        encoder=_Encoder(), outcome_names=["x", "y"], hidden_size=16, projection_hidden_dim=16,
        projection_dim=8, pooling="cls_last", dapt_anchor_weight=0,
        outcome_sorted_event_times={"x": torch.tensor([10.0]), "y": torch.tensor([10.0])},
        cohort_names=["C1", "C2"], competing_risk_config=_settings(**options))
    return model, torch.get_rng_state()


def test_default_readout_matches_the_registered_initialisation_sequence():
    torch.manual_seed(7)
    readout = OutcomeAttentionReadout(16, ["x", "y", "z"], num_heads=4)
    after_new = torch.get_rng_state()
    # The registered construction, written out: queries N(0, 0.02), attention, zero gates.
    torch.manual_seed(7)
    queries = nn.init.normal_(torch.empty(3, 16), mean=0.0, std=0.02)
    attention = nn.MultiheadAttention(16, 4, dropout=0.1, batch_first=True)
    assert torch.equal(torch.get_rng_state(), after_new)
    assert torch.equal(readout.queries, queries)
    assert torch.equal(readout.residual_gates, torch.zeros(3))
    for name, value in attention.state_dict().items():
        assert torch.equal(readout.attention.state_dict()[name], value)


def test_defaults_are_bit_identical_to_explicit_defaults_and_keep_the_layout():
    implicit, rng_implicit = _build()
    explicit, rng_explicit = _build(outcome_attention_gate_init=0.0, outcome_attention_query_init_std=0.02,
                                    outcome_attention_no_weight_decay=False)
    assert torch.equal(rng_implicit, rng_explicit)
    a, b = implicit.state_dict(), explicit.state_dict()
    assert list(a) == list(b)
    for name in a:
        assert _same(a[name], b[name]), name
    assert implicit.no_weight_decay_parameter_names == ()


def test_options_change_only_gates_and_queries_and_not_the_rng_stream():
    baseline, rng_baseline = _build()
    candidate, rng_candidate = _build(outcome_attention_gate_init=GATE, outcome_attention_query_init_std=1.0,
                                      outcome_attention_no_weight_decay=True)
    # Every later parameter draws the same random numbers.
    assert torch.equal(rng_baseline, rng_candidate)
    old, new = baseline.state_dict(), candidate.state_dict()
    assert list(old) == list(new)
    changed = {name for name in old if not _same(old[name], new[name])}
    assert changed == {"outcome_attention_readout.queries", "outcome_attention_readout.residual_gates"}
    torch.testing.assert_close(torch.tanh(candidate.outcome_attention_readout.residual_gates),
                               torch.full((2,), 0.5))
    # Same draws, token scale: exactly 50x the registered 0.02-scale queries.
    torch.testing.assert_close(new["outcome_attention_readout.queries"],
                               old["outcome_attention_readout.queries"] * 50.0)
    # A registered checkpoint loads strictly into the opt-in network.
    candidate.load_state_dict(old, strict=True)


def _optimizer(model):
    module = OperaContrastiveModule(model, ["x", "y"], dapt_anchor_weight=0, learning_rate=5e-4,
                                    encoder_lr_multiplier=.05, optimizer_epsilon=1e-6,
                                    scheduler_warmup_epochs=0)
    module._trainer = SimpleNamespace(estimated_stepping_batches=30, max_epochs=30)
    result = module.configure_optimizers()
    return result["optimizer"] if isinstance(result, dict) else result


def test_default_optimizer_groups_are_unchanged():
    model, _ = _build()
    optimizer = _optimizer(model)
    assert all(g["weight_decay"] == pytest.approx(0.01) for g in optimizer.param_groups)
    # One head group (the test encoder has no trainable parameters), no exempt group.
    assert len(optimizer.param_groups) == 1
    assert sum(len(g["params"]) for g in optimizer.param_groups) == sum(
        p.requires_grad for p in model.parameters())


def test_no_weight_decay_group_holds_exactly_the_reading_gates_and_queries():
    model, _ = _build(outcome_attention_no_weight_decay=True)
    optimizer = _optimizer(model)
    names = {id(p): n for n, p in model.named_parameters()}
    groups = {names[id(p)]: g for g in optimizer.param_groups for p in g["params"]}
    assert len(groups) == sum(p.requires_grad for p in model.parameters())
    exempt = {"outcome_attention_readout.queries", "outcome_attention_readout.residual_gates"}
    for name, group in groups.items():
        assert group["weight_decay"] == (0.0 if name in exempt else pytest.approx(0.01)), name
        assert group["lr"] == pytest.approx(5e-4 * (.05 if name.startswith("encoder.") else 1)), name
    # Zero gradients: decayed parameters shrink, the exempt reading does not move.
    model.outcome_attention_readout.residual_gates.data.fill_(GATE)
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    for parameter in model.parameters():
        parameter.grad = torch.zeros_like(parameter)
    optimizer.step()
    for name, parameter in model.named_parameters():
        if name in exempt:
            assert torch.equal(parameter, before[name]), name


def test_options_are_rejected_outside_the_outcome_attention_reading():
    with pytest.raises(ValueError, match="readout_mode='outcome_attention'"):
        _build(readout_mode="shared", attention_own_corrections=False, outcome_attention_gate_init=GATE)
    with pytest.raises(ValueError, match="query_rank 0"):
        _build(outcome_attention_query_rank=2, outcome_attention_query_init_std=1.0)
    with pytest.raises(ValueError, match="positive"):
        _build(outcome_attention_query_init_std=0.0)
