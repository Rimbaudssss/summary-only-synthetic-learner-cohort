import random
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import run_experiment
from run_experiment import _coerce_to_spec_columns, _failed_model_row
from summit_la.config import DatasetSpec
from summit_la.data.toy import make_toy_dataset
from summit_la.generation import raw_oracles
from summit_la.generation.raw_oracles import (
    _resolve_oracle_batch_size,
    _seed_everything,
    generate_raw_oracle,
    target_support_diagnostics,
)


def _spec() -> DatasetSpec:
    return DatasetSpec(
        name="oracle_test",
        target_col="target",
        id_col="id",
        categorical_cols=["group"],
        numeric_cols=["score"],
        protected_cols=["group"],
    )


def test_small_data_tvae_uses_even_batch_at_most_128():
    assert _resolve_oracle_batch_size("tvae", 731, None) == 128
    assert _resolve_oracle_batch_size("tvae", 101, None) == 100
    assert _resolve_oracle_batch_size("tvae", 2_000, None) == 500
    assert _resolve_oracle_batch_size("tvae", 731, 64) == 64


def test_invalid_oracle_batch_sizes_fail_early():
    with pytest.raises(ValueError, match="even"):
        _resolve_oracle_batch_size("tvae", 731, 63)
    with pytest.raises(ValueError, match="pac=10"):
        _resolve_oracle_batch_size("ctgan", 731, 64)


def test_target_support_diagnostics_expose_single_class_collapse():
    spec = _spec()
    train = pd.DataFrame({"target": [0, 0, 1, 1]})
    generated = pd.DataFrame({"target": [0, 0, 0]})

    diagnostics = target_support_diagnostics(train, generated, spec)

    assert diagnostics["generated_target_nunique"] == 1
    assert diagnostics["generated_target_support"] == "[0]"
    assert diagnostics["generated_target_counts"] == '{"0": 3}'
    assert diagnostics["target_support_complete"] is False
    assert "missing training target classes: [1]" in diagnostics["target_support_reason"]
    assert generated["target"].tolist() == [0, 0, 0]


def test_target_coercion_does_not_flip_invalid_labels_to_zero():
    frame = pd.DataFrame({"target": ["invalid", "1"], "group": ["a", "b"], "score": [1, 2]})

    coerced = _coerce_to_spec_columns(frame, _spec())

    assert pd.isna(coerced.loc[0, "target"])
    assert coerced.loc[1, "target"] == 1


def test_seed_everything_repeats_python_and_numpy_sequences():
    _seed_everything(19)
    first = (random.random(), np.random.random())
    _seed_everything(19)
    second = (random.random(), np.random.random())
    assert first == second


def test_tabddpm_oracle_uses_fixed_gpu_wrapper_protocol(monkeypatch):
    spec = _spec()
    train = pd.DataFrame(
        {
            "target": [0, 1, 0, 1],
            "group": ["a", "b", "a", "b"],
            "score": [1.0, np.nan, 3.0, 4.0],
        }
    )
    calls = {}

    class FakeDevice:
        type = "cuda"

        def __str__(self):
            return "cuda:0"

    class FakeInnerGenerator:
        device = FakeDevice()

    class FakeSynthyverseGenerator:
        def __init__(self, generator, **kwargs):
            calls["generator"] = generator
            calls["kwargs"] = kwargs
            self.generator = FakeInnerGenerator()

        def fit(self, frame, discrete_features):
            calls["fit_frame"] = frame.copy()
            calls["discrete_features"] = list(discrete_features)
            return self

        def generate(self, n, random_state):
            calls["generate"] = (n, random_state)
            repeats = int(np.ceil(n / len(train)))
            return pd.concat([train] * repeats, ignore_index=True).iloc[:n].copy()

    monkeypatch.setattr(raw_oracles, "_require_tabddpm_cuda", lambda: None)
    monkeypatch.setattr(
        raw_oracles,
        "_load_synthyverse_tabddpm",
        lambda: (FakeSynthyverseGenerator, "0.2.6"),
    )

    generated = generate_raw_oracle(
        "tabddpm",
        train,
        spec,
        n=6,
        seed=17,
        tabddpm_training_steps=123,
        tabddpm_batch_size=32,
        tabddpm_num_timesteps=50,
    )

    assert calls["generator"] == "tabddpm"
    assert calls["kwargs"] == {
        "target_column": "target",
        "conditional_generation": True,
        "training_steps": 123,
        "batch_size": 32,
        "num_timesteps": 50,
        "missing_imputation_method": "median",
        "random_state": 17,
        "full_determinism": True,
    }
    assert calls["discrete_features"] == ["group", "target"]
    assert list(calls["fit_frame"].columns) == ["target", "group", "score"]
    expected_fit = train[["target", "group", "score"]].sample(
        frac=1.0, random_state=17
    ).reset_index(drop=True)
    pd.testing.assert_frame_equal(calls["fit_frame"], expected_fit)
    assert calls["generate"] == (6, 17)
    assert generated["synthetic_id"].str.startswith("SYN_tabddpm_17_").all()
    diagnostics = generated.attrs["oracle_diagnostics"]
    assert diagnostics["oracle_backend"] == "synthyverse"
    assert diagnostics["oracle_backend_version"] == "0.2.6"
    assert diagnostics["oracle_upstream"] == "https://github.com/vanderschaarlab/synthcity"
    assert diagnostics["oracle_upstream_commit"] == "23f322f"
    assert diagnostics["oracle_algorithm_reference"] == "https://github.com/yandex-research/tab-ddpm"
    assert diagnostics["oracle_training_steps"] == 123
    assert diagnostics["oracle_batch_size"] == 32
    assert diagnostics["oracle_num_timesteps"] == 50
    assert diagnostics["oracle_device"] == "cuda:0"
    assert diagnostics["oracle_gpu_used"] is True
    assert diagnostics["oracle_missing_imputation"] == "median"
    assert diagnostics["oracle_conditional_generation"] is True
    assert diagnostics["oracle_full_determinism"] is True
    assert diagnostics["oracle_training_row_order"] == "seeded_permutation_before_fit"
    assert diagnostics["oracle_training_row_shuffle_seed"] == 17
    assert diagnostics["target_support_complete"] is True


def test_tabddpm_rejects_cpu_before_loading_backend(monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(raw_oracles.OracleUnavailable, match="CUDA GPU"):
        raw_oracles._require_tabddpm_cuda()


def test_cli_exposes_tabddpm_fixed_defaults(monkeypatch):
    monkeypatch.setattr(
        "sys.argv",
        ["run_experiment.py", "--dataset", "toy", "--methods", "tabddpm"],
    )

    args = run_experiment.parse_args()

    assert args.tabddpm_training_steps == 5_000
    assert args.tabddpm_batch_size == 1_024
    assert args.tabddpm_num_timesteps == 1_000


def test_failed_model_row_retains_natural_key_and_reason():
    extra = {
        "dataset_instance": "uci",
        "seed": 2,
        "summary_level": "S4",
        "method": "tvae",
    }

    row = _failed_model_row(extra, 731, 314, "failed_single_class", "observed support [0]")

    assert row["method"] == "tvae"
    assert row["evaluation_status"] == "failed_single_class"
    assert row["failure_reason"] == "observed support [0]"
    assert row["n_train"] == 731


def test_single_class_oracle_keeps_fidelity_and_explicit_failure_rows(tmp_path, monkeypatch):
    frame, spec = make_toy_dataset(n=300, seed=5)

    def collapsed_oracle(method, train, dataset_spec, n, **kwargs):
        columns = [dataset_spec.target_col] + dataset_spec.categorical_cols + dataset_spec.numeric_cols
        generated = train[columns].iloc[:n].copy().reset_index(drop=True)
        generated[dataset_spec.target_col] = 0
        return generated

    monkeypatch.setattr(run_experiment, "generate_raw_oracle", collapsed_oracle)
    args = SimpleNamespace(
        seeds=[0],
        test_size=0.3,
        model="logistic",
        min_cell=5,
        summary_levels=["S4"],
        methods=["tvae"],
        include_oracles=True,
        no_coarsen=False,
        n_synthetic_multiplier=1.0,
        oracle_epochs=1,
        oracle_batch_size=None,
        save_synthetic=False,
        compute_privacy=False,
        privacy_batch_size=128,
    )
    dirs = run_experiment._prepare_output_dirs(tmp_path)

    run_experiment.run_one_dataset_instance(frame, spec, spec.name, args, dirs)

    model = pd.read_csv(dirs["tables"] / "model_metrics.csv")
    result = pd.read_csv(dirs["tables"] / "results_long.csv")
    disclosure = pd.read_csv(dirs["tables"] / "disclosure_metrics.csv")
    fairness = pd.read_csv(dirs["tables"] / "fairness_metrics.csv")
    tvae_model = model.loc[model["method"].eq("tvae")].iloc[0]
    tvae_fairness = fairness.loc[fairness["method"].eq("tvae")].iloc[0]

    assert tvae_model["evaluation_status"] == "failed_single_class"
    assert pd.isna(tvae_model["auroc"])
    assert result.loc[0, "evaluation_status"] == "failed_single_class"
    assert len(disclosure) == 1
    assert tvae_fairness["grouping"] == "__not_evaluated__"
    assert (dirs["tables"] / "summary_fidelity.csv").exists()
    assert (dirs["tables"] / "numeric_fidelity.csv").exists()
