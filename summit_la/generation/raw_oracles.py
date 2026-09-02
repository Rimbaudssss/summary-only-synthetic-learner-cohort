from __future__ import annotations

import json
import os
import random
from importlib.metadata import PackageNotFoundError, version
from typing import Optional

import numpy as np
import pandas as pd

from summit_la.config import DatasetSpec


class OracleUnavailable(RuntimeError):
    pass


TABDDPM_UPSTREAM = "https://github.com/vanderschaarlab/synthcity"
TABDDPM_UPSTREAM_COMMIT = "23f322f"
TABDDPM_ALGORITHM_REFERENCE = "https://github.com/yandex-research/tab-ddpm"
TABDDPM_IMPUTATION = "median"
TABDDPM_TRAINING_ROW_ORDER = "seeded_permutation_before_fit"
SDV_TRANSFORM_EXECUTION = "joblib_sequential_in_process"


def _seed_everything(seed: int) -> None:
    """Seed every RNG used by the SDV neural synthesizers."""
    seed = int(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def _resolve_oracle_batch_size(kind: str, n_train: int, batch_size: Optional[int]) -> int:
    """Resolve an SDV-compatible batch size, with a small-data TVAE default."""
    if batch_size is None:
        if kind == "tvae" and n_train < 2_000:
            # TVAE requires an even batch size. Avoid a batch larger than a very
            # small training set while retaining the requested <=128 default.
            return max(2, min(128, int(n_train) - (int(n_train) % 2)))
        return 500

    resolved = int(batch_size)
    if resolved <= 0:
        raise ValueError("oracle batch size must be positive")
    if resolved % 2:
        raise ValueError("SDV CTGAN/TVAE require an even oracle batch size")
    if kind == "ctgan" and resolved % 10:
        raise ValueError("CTGAN oracle batch size must be divisible by pac=10")
    return resolved


def target_support_diagnostics(
    train: pd.DataFrame,
    generated: pd.DataFrame,
    spec: DatasetSpec,
) -> dict:
    """Describe generated target support without modifying generated labels."""
    train_target = pd.to_numeric(train[spec.target_col], errors="coerce")
    generated_target = pd.to_numeric(generated[spec.target_col], errors="coerce")
    train_valid = train_target.dropna().round().astype(int)
    generated_valid = generated_target.dropna().round().astype(int)

    train_support = sorted(int(value) for value in train_valid.unique())
    generated_support = sorted(int(value) for value in generated_valid.unique())
    missing_classes = sorted(set(train_support) - set(generated_support))
    unexpected_classes = sorted(set(generated_support) - set(train_support))
    invalid_count = int(generated_target.isna().sum())
    counts = {
        str(int(label)): int(count)
        for label, count in generated_valid.value_counts().sort_index().items()
    }

    reasons = []
    if missing_classes:
        reasons.append(f"missing training target classes: {missing_classes}")
    if unexpected_classes:
        reasons.append(f"unexpected target classes: {unexpected_classes}")
    if invalid_count:
        reasons.append(f"non-numeric/missing generated targets: {invalid_count}")

    return {
        "generated_target_nunique": len(generated_support),
        "generated_target_support": json.dumps(generated_support),
        "generated_target_counts": json.dumps(counts, sort_keys=True),
        "generated_target_positive_rate": (
            float((generated_valid == int(spec.positive_label)).mean())
            if len(generated_valid)
            else np.nan
        ),
        "generated_target_invalid_count": invalid_count,
        "target_support_complete": not missing_classes and not unexpected_classes and invalid_count == 0,
        "target_support_status": "ok" if not reasons else "warning",
        "target_support_reason": "; ".join(reasons),
    }


def _sdv_metadata(train: pd.DataFrame, spec: DatasetSpec):
    try:
        from sdv.metadata import SingleTableMetadata
    except Exception as exc:
        raise OracleUnavailable("SDV is not installed. Run: pip install -r requirements-oracles.txt") from exc
    metadata = SingleTableMetadata()
    cols = [spec.target_col] + spec.categorical_cols + spec.numeric_cols
    metadata.detect_from_dataframe(train[cols])
    for col in spec.categorical_cols + [spec.target_col]:
        metadata.update_column(col, sdtype="categorical")
    for col in spec.numeric_cols:
        metadata.update_column(col, sdtype="numerical")
    return metadata


def _load_synthyverse_tabddpm():
    try:
        from synthyverse.generators import SynthyverseGenerator
    except Exception as exc:
        raise OracleUnavailable(
            "Synthyverse TabDDPM is not installed. Install requirements-oracles.txt, then run: "
            "python -m pip install --no-deps synthyverse==0.2.6"
        ) from exc

    try:
        backend_version = version("synthyverse")
    except PackageNotFoundError:
        backend_version = "unknown"
    return SynthyverseGenerator, backend_version


def _require_tabddpm_cuda() -> None:
    try:
        import torch
    except ImportError as exc:
        raise OracleUnavailable("PyTorch is required for the TabDDPM oracle") from exc
    if not torch.cuda.is_available():
        raise OracleUnavailable("TabDDPM requires a CUDA GPU for the main experiment")


def _fit_sample_tabddpm(
    train: pd.DataFrame,
    spec: DatasetSpec,
    n: int,
    seed: int = 0,
    training_steps: int = 5_000,
    batch_size: int = 1_024,
    num_timesteps: int = 1_000,
) -> pd.DataFrame:
    if int(training_steps) <= 0:
        raise ValueError("TabDDPM training steps must be positive")
    if int(batch_size) <= 0:
        raise ValueError("TabDDPM batch size must be positive")
    if int(num_timesteps) <= 0:
        raise ValueError("TabDDPM diffusion timesteps must be positive")

    _require_tabddpm_cuda()
    SynthyverseGenerator, backend_version = _load_synthyverse_tabddpm()
    cols = [spec.target_col] + spec.categorical_cols + spec.numeric_cols
    data = train[cols].copy()
    # Synthyverse 0.2.6 constructs TabDDPM's FastTensorDataLoader with
    # shuffle=False.  A learner-group split preserves the source table order,
    # which is block-sorted by course in OULAD and causes every epoch to see
    # the same long sequence of homogeneous mini-batches.  Apply a recorded,
    # seeded permutation before fitting so generator quality cannot depend on
    # an arbitrary storage order.  The permutation changes no rows or values.
    data = data.sample(frac=1.0, random_state=int(seed)).reset_index(drop=True)
    _seed_everything(seed)
    synth = SynthyverseGenerator(
        "tabddpm",
        target_column=spec.target_col,
        conditional_generation=True,
        training_steps=int(training_steps),
        batch_size=int(batch_size),
        num_timesteps=int(num_timesteps),
        missing_imputation_method=TABDDPM_IMPUTATION,
        random_state=int(seed),
        full_determinism=True,
    )
    synth.fit(data, discrete_features=spec.categorical_cols + [spec.target_col])
    device = str(synth.generator.device)
    if not device.lower().startswith("cuda"):
        raise OracleUnavailable(
            f"TabDDPM silently selected {device!r}; CUDA is required for the main experiment"
        )

    out = synth.generate(int(n), random_state=int(seed))
    out = out[cols].copy().reset_index(drop=True)
    out.insert(0, "synthetic_id", [f"SYN_tabddpm_{seed}_{i:07d}" for i in range(len(out))])
    target = pd.to_numeric(out[spec.target_col], errors="coerce").round()
    out[spec.target_col] = target.astype(int) if target.notna().all() else target.astype("Int64")
    for col in spec.categorical_cols:
        out[col] = out[col].astype(str).fillna("__MISSING__")
    for col in spec.numeric_cols:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out.attrs["oracle_diagnostics"] = {
        "oracle_backend": "synthyverse",
        "oracle_backend_version": backend_version,
        "oracle_upstream": TABDDPM_UPSTREAM,
        "oracle_upstream_commit": TABDDPM_UPSTREAM_COMMIT,
        "oracle_algorithm_reference": TABDDPM_ALGORITHM_REFERENCE,
        "oracle_training_steps": int(training_steps),
        "oracle_batch_size": int(batch_size),
        "oracle_num_timesteps": int(num_timesteps),
        "oracle_device": device,
        "oracle_gpu_used": True,
        "oracle_missing_imputation": TABDDPM_IMPUTATION,
        "oracle_conditional_generation": True,
        "oracle_full_determinism": True,
        "oracle_training_row_order": TABDDPM_TRAINING_ROW_ORDER,
        "oracle_training_row_shuffle_seed": int(seed),
        **target_support_diagnostics(data, out, spec),
    }
    return out


def _fit_sample_sdv(
    kind: str,
    train: pd.DataFrame,
    spec: DatasetSpec,
    n: int,
    seed: int = 0,
    epochs: int = 300,
    batch_size: Optional[int] = None,
) -> pd.DataFrame:
    cols = [spec.target_col] + spec.categorical_cols + spec.numeric_cols
    data = train[cols].copy()
    if int(epochs) <= 0:
        raise ValueError("oracle epochs must be positive")
    resolved_batch_size = _resolve_oracle_batch_size(kind, len(data), batch_size)
    _seed_everything(seed)
    metadata = _sdv_metadata(data, spec)
    try:
        if kind == "ctgan":
            from sdv.single_table import CTGANSynthesizer
            synth = CTGANSynthesizer(
                metadata,
                epochs=int(epochs),
                batch_size=resolved_batch_size,
                verbose=False,
                enable_gpu=True,
            )
        elif kind == "tvae":
            from sdv.single_table import TVAESynthesizer
            synth = TVAESynthesizer(
                metadata,
                epochs=int(epochs),
                batch_size=resolved_batch_size,
                verbose=False,
                enable_gpu=True,
            )
        else:
            raise ValueError(kind)
    except Exception as exc:
        raise OracleUnavailable(f"Could not import SDV synthesizer for {kind}") from exc
    _seed_everything(seed)
    # CTGAN 0.12.x dispatches every column transform through
    # ``joblib.Parallel(n_jobs=-1)`` once a table has at least 500 rows. On
    # Windows, loky starts one fresh Python process per logical CPU; every
    # child then imports the parent module graph (including PyTorch/CUDA). A
    # medium-width OULAD cohort can consequently exhaust the system commit
    # limit before model fitting starts. Joblib's public sequential backend
    # preserves the exact ordered transform calls in the current process and
    # leaves all CTGAN/TVAE model and training hyperparameters unchanged.
    try:
        from joblib import parallel_backend
    except Exception as exc:
        raise OracleUnavailable(
            "joblib is required by the SDV neural synthesizers"
        ) from exc
    with parallel_backend("sequential"):
        synth.fit(data)
    # The underlying ctgan package also maintains private NumPy/Torch RNG
    # snapshots. Seed those before sampling when the installed version exposes
    # the API, in addition to seeding the process-wide CPU/CUDA RNGs.
    underlying_model = getattr(synth, "_model", None)
    if underlying_model is not None and hasattr(underlying_model, "set_random_state"):
        underlying_model.set_random_state(int(seed))
    _seed_everything(seed)
    out = synth.sample(num_rows=n)
    out.insert(0, "synthetic_id", [f"SYN_{kind}_{seed}_{i:07d}" for i in range(len(out))])
    target = pd.to_numeric(out[spec.target_col], errors="coerce").round()
    out[spec.target_col] = target.astype(int) if target.notna().all() else target.astype("Int64")
    for c in spec.categorical_cols:
        out[c] = out[c].astype(str).fillna("__MISSING__")
    for c in spec.numeric_cols:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    device = str(getattr(underlying_model, "_device", "cpu"))
    out.attrs["oracle_diagnostics"] = {
        "oracle_epochs": int(epochs),
        "oracle_batch_size": resolved_batch_size,
        "oracle_device": device,
        "oracle_gpu_used": device.startswith("cuda"),
        "oracle_transform_execution": SDV_TRANSFORM_EXECUTION,
        **target_support_diagnostics(data, out, spec),
    }
    return out


def generate_raw_oracle(
    method: str,
    train: pd.DataFrame,
    spec: DatasetSpec,
    n: Optional[int] = None,
    seed: int = 0,
    epochs: int = 300,
    batch_size: Optional[int] = None,
    tabddpm_training_steps: int = 5_000,
    tabddpm_batch_size: int = 1_024,
    tabddpm_num_timesteps: int = 1_000,
) -> pd.DataFrame:
    method = method.lower()
    n = int(n or len(train))
    if method == "tabddpm":
        return _fit_sample_tabddpm(
            train,
            spec,
            n=n,
            seed=seed,
            training_steps=tabddpm_training_steps,
            batch_size=tabddpm_batch_size,
            num_timesteps=tabddpm_num_timesteps,
        )
    if method in {"ctgan", "tvae"}:
        return _fit_sample_sdv(
            method,
            train,
            spec,
            n=n,
            seed=seed,
            epochs=epochs,
            batch_size=batch_size,
        )
    raise ValueError(f"Unknown oracle method: {method}")
