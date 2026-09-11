"""Loss equivalence, score orientation, and internal-access smoke controls."""

from pathlib import Path

import numpy as np
import pytest
import torch

from summit_la.evaluation.whitebox import (
    _conditioned_rows,
    diffusion_row_losses,
    evaluate_internal,
    tvae_row_loss,
)


def test_tvae_per_record_objective_equals_upstream_batch_loss():
    from ctgan.data_transformer import SpanInfo
    from ctgan.synthesizers.tvae import _loss_function

    torch.manual_seed(22)
    x = torch.tensor(
        [[0.1, 1, 0, 0], [-0.3, 0, 1, 0], [0.2, 0, 0, 1]], dtype=torch.float32
    )
    reconstruction = torch.randn_like(x)
    sigma = torch.full((4,), 0.2)
    mu, logvar = torch.randn(3, 2), torch.randn(3, 2)
    spans = [[SpanInfo(1, "tanh"), SpanInfo(3, "softmax")]]
    actual = tvae_row_loss(reconstruction, x, sigma, mu, logvar, spans, 2)
    expected = _loss_function(reconstruction, x, sigma, mu, logvar, spans, 2)
    torch.testing.assert_close(actual[0].mean(), expected[0])
    torch.testing.assert_close(actual[1].mean(), expected[1])


def test_ctgan_conditions_use_candidate_values_not_membership():
    from ctgan.data_transformer import SpanInfo

    x = np.array([[1, 0, 0.2, 0, 1], [0, 1, 0.4, 1, 0]], dtype=np.float32)
    spans = [[SpanInfo(2, "softmax")], [SpanInfo(1, "tanh"), SpanInfo(2, "softmax")]]
    out = _conditioned_rows(x, spans, np.random.default_rng(0))
    np.testing.assert_array_equal(out[:, -2:], x[:, :2])
    np.testing.assert_array_equal(out[:, :5], x)


def test_whitebox_prespecified_score_not_flipped_and_invalid_coverage():
    y = np.tile([0, 1], 30)
    features = np.column_stack([-y.astype(float), np.arange(len(y)) % 3])
    features[0] = np.nan
    rows, valid, oof = evaluate_internal(features, y, np.arange(len(y)), 0)
    assert rows[0]["auroc"] == 0
    assert rows[0]["valid_member_fraction"] == 1
    assert rows[0]["valid_control_fraction"] == pytest.approx(29 / 30)
    assert valid.sum() == 59 and np.isfinite(oof).all()


def test_diffusion_row_loss_equals_upstream_and_uses_weights(monkeypatch):
    from synthyverse.generators.tabddpm_generator.gaussian_multinomial_diffsuion import (
        GaussianMultinomialDiffusion,
    )

    torch.manual_seed(8)
    model = GaussianMultinomialDiffusion(
        num_categorical_features=[2],
        num_numerical_features=1,
        num_timesteps=100,
        num_classes=2,
        conditional=True,
        device="cpu",
        model_params={"n_layers_hidden": 1, "n_units_hidden": 32, "dropout": 0.0},
    ).eval()
    x = torch.tensor([[0.1, 0], [0.4, 1], [-0.7, 0]])
    y = torch.tensor([0, 1, 0])
    t = torch.tensor([0, 10, 50])
    monkeypatch.setattr(model, "sample_time", lambda *args: (t, torch.full((3,), 0.01)))
    torch.manual_seed(55)
    expected = model.mixed_loss(x, y)
    torch.manual_seed(55)
    actual = diffusion_row_losses(model, x, y, t)
    torch.testing.assert_close(actual[0].mean(), expected[0])
    torch.testing.assert_close(actual[1].mean(), expected[1])
    with torch.no_grad():
        for parameter in model.denoise_fn.parameters():
            parameter.zero_()
    torch.manual_seed(55)
    changed = diffusion_row_losses(model, x, y, t)
    assert not torch.allclose(actual[1], changed[1])


def test_saved_smoke_checkpoints_have_real_modules_but_no_row_sampler():
    root = Path(__file__).resolve().parents[1] / ".venv/whitebox_smoke/private"
    if not root.exists():
        pytest.skip("Optional integration control requires --smoke")
    for method in ("ctgan", "tvae", "tabddpm"):
        state = torch.load(
            root / f"uci_both_early_seed0_{method}.pt",
            map_location="cpu",
            weights_only=False,
        )
        bundle = state["bundle"]
        assert not {"data", "train", "dataloader", "_data_sampler"} & bundle.keys()
        modules = [v for v in bundle.values() if isinstance(v, torch.nn.Module)]
        assert (
            modules and sum(p.numel() for m in modules for p in m.parameters()) > 1000
        )
        assert bundle["method"] == method
