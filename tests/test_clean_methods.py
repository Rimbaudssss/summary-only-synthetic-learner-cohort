from pathlib import Path

import pandas as pd
import pytest

from summit_la.config import DisclosurePolicy
from summit_la.data.toy import make_toy_dataset
from summit_la.generation.baselines import GENERATOR_REGISTRY, SummitLAGenerator, make_generator
from summit_la.generation.ipf import run_ipf
from summit_la.methods import PUBLIC_GENERATION_METHODS, RAW_GENERATOR_METHODS, SUMMARY_ONLY_METHODS
from summit_la.summary.card import build_summary_card


def test_public_registry_has_one_conditional_moment_method():
    assert tuple(GENERATOR_REGISTRY) == SUMMARY_ONLY_METHODS
    assert PUBLIC_GENERATION_METHODS == SUMMARY_ONLY_METHODS + RAW_GENERATOR_METHODS


def test_removed_ipf_moments_name_is_rejected():
    df, spec = make_toy_dataset(n=100, seed=7)
    card, _ = build_summary_card(df, spec, level="S4", policy=DisclosurePolicy(min_cell=5))

    with pytest.raises(ValueError, match="Unknown summary-only generator"):
        make_generator("ipf_moments", card, seed=0)


def test_summit_is_bounded_ipf_plus_conditional_moments():
    df, spec = make_toy_dataset(n=200, seed=8)
    card, _ = build_summary_card(df, spec, level="S4", policy=DisclosurePolicy(min_cell=5))

    generator = make_generator("summit", card, seed=3)
    synthetic = generator.generate(n=120)

    assert isinstance(generator, SummitLAGenerator)
    assert len(synthetic) == 120
    assert synthetic["synthetic_id"].str.startswith("SYN_summit_3_").all()
    assert set(spec.categorical_cols + spec.numeric_cols + [spec.target_col]).issubset(synthetic.columns)


def test_ipf_constraint_order_is_independent_of_card_table_insertion_order():
    df, spec = make_toy_dataset(n=400, seed=19)
    card, _ = build_summary_card(
        df,
        spec,
        level="S4",
        policy=DisclosurePolicy(min_cell=5),
    )
    reordered = type(card).from_dict(card.to_dict())
    reordered.tables = dict(reversed(list(reordered.tables.items())))

    expected = run_ipf(card, max_iter=100)
    observed = run_ipf(reordered, max_iter=100)

    assert expected.joint_cols == observed.joint_cols
    assert expected.convergence == observed.convergence
    pd.testing.assert_frame_equal(expected.joint, observed.joint)


def test_clean_main_script_has_the_fixed_primary_matrix():
    script = (Path(__file__).parents[1] / "scripts" / "run_main_uci_oulad_mooc.sbatch").read_text(
        encoding="utf-8"
    )

    assert "SUMMARY_METHODS=(independent outcome_conditioned ipf summit)" in script
    assert "RAW_REFERENCE_METHODS=(ctgan tvae tabddpm)" in script
    assert "S4_PRIVACY_METHODS=(independent outcome_conditioned ipf summit ctgan tvae)" in script
    assert "SEEDS=(0 1 2 3 4)" in script
    assert 'TABDDPM_TRAINING_STEPS="${TABDDPM_TRAINING_STEPS:-5000}"' in script
    assert 'TABDDPM_BATCH_SIZE="${TABDDPM_BATCH_SIZE:-1024}"' in script
    assert 'TABDDPM_NUM_TIMESTEPS="${TABDDPM_NUM_TIMESTEPS:-1000}"' in script
    assert 'PRIVACY_BATCH_SIZE="${PRIVACY_BATCH_SIZE:-1024}"' in script
    assert "phase=s4_tabddpm_reference" in script
    assert "--compute_privacy" not in script[script.index("phase=s4_tabddpm_reference") :]
    assert "gaussiancopula" not in script.lower()
    assert "ipf_moments" not in script


def test_tabddpm_backfill_runner_is_five_seed_gpu_utility_only():
    script = (
        Path(__file__).parents[1] / "scripts" / "run_tabddpm_reference_local.ps1"
    ).read_text(encoding="utf-8")

    assert '$seeds = @("0", "1", "2", "3", "4")' in script
    assert '"--methods", "tabddpm"' in script
    assert '"--summary_levels", "S4"' in script
    assert '"--tabddpm_training_steps", "$TabDDPMTrainingSteps"' in script
    assert '"--tabddpm_batch_size", "$TabDDPMBatchSize"' in script
    assert '"--tabddpm_num_timesteps", "$TabDDPMNumTimesteps"' in script
    assert "torch.cuda.is_available()" in script
    assert "--compute_privacy" not in script


def test_clean_runners_gate_completion_on_post_paper_audit():
    scripts_dir = Path(__file__).parents[1] / "scripts"
    local = (scripts_dir / "run_main_local.ps1").read_text(encoding="utf-8")
    sbatch = (scripts_dir / "run_main_uci_oulad_mooc.sbatch").read_text(encoding="utf-8")

    local_build = 'Invoke-Python -Arguments @("scripts/build_paper_outputs.py", "--root", $runRoot)'
    local_audit = 'Invoke-Python -Arguments @("-B", "scripts/audit_clean_run.py", $runRoot'
    local_publish = 'Invoke-Python -Arguments @("scripts/manage_main_output.py", "publish")'
    local_complete = 'Write-Output "[INFO] learner-disjoint five-seed main experiment completed"'
    assert 0 <= local.index(local_build) < local.index(local_audit) < local.index(local_publish) < local.index(local_complete)

    sbatch_build = '"${PYTHON}" scripts/build_paper_outputs.py --root "${ROOT_OUT}"'
    sbatch_audit = '"${PYTHON}" -B scripts/audit_clean_run.py "${ROOT_OUT}"'
    sbatch_publish = '"${PYTHON}" scripts/manage_main_output.py publish'
    sbatch_complete = 'echo "[INFO] learner-disjoint five-seed main experiment completed"'
    assert 0 <= sbatch.index(sbatch_build) < sbatch.index(sbatch_audit) < sbatch.index(sbatch_publish) < sbatch.index(sbatch_complete)


def test_clean_runners_use_isolated_canonical_output():
    scripts_dir = Path(__file__).parents[1] / "scripts"
    local = (scripts_dir / "run_main_local.ps1").read_text(encoding="utf-8")
    sbatch = (scripts_dir / "run_main_uci_oulad_mooc.sbatch").read_text(encoding="utf-8")

    for script in (local, sbatch):
        assert ".main.incomplete" in script
        assert "outputs/main" in script or 'Join-Path $outputsRoot "main"' in script
        assert "manage_main_output.py" in script
        assert "learner_disjoint_main5" not in script
    assert "New-Item -ItemType Directory -Force -Path $runRoot" not in local
    assert 'mkdir -p "${ROOT_OUT}"' not in sbatch


def test_numeric_reference_parity_is_gated_before_expensive_phases():
    scripts_dir = Path(__file__).parents[1] / "scripts"
    local = (scripts_dir / "run_main_local.ps1").read_text(encoding="utf-8")
    sbatch = (scripts_dir / "run_main_uci_oulad_mooc.sbatch").read_text(encoding="utf-8")

    local_summary = 'Write-Output "[INFO] phase=summary_grid dataset=$($dataset.Name)"'
    local_parity = 'Invoke-Python -Arguments @("scripts/audit_numeric_reference_parity.py", $runRoot)'
    local_raw = 'Write-Output "[INFO] phase=s4_privacy dataset=$($dataset.Name)"'
    assert 0 <= local.index(local_summary) < local.index(local_parity) < local.index(local_raw)

    sbatch_summary = '--output_dir "${ROOT_OUT}/mooc_summary_grid"'
    sbatch_parity = '"${PYTHON}" scripts/audit_numeric_reference_parity.py "${ROOT_OUT}"'
    sbatch_raw = 'echo "[INFO] phase=s4_privacy dataset=uci"'
    assert 0 <= sbatch.index(sbatch_summary) < sbatch.index(sbatch_parity) < sbatch.index(sbatch_raw)


def test_obsolete_three_seed_runners_are_inert_and_point_to_main_runner():
    scripts_dir = Path(__file__).parents[1] / "scripts"
    for name in ("run_all_3seed_tables.sbatch", "run_strong_whitebox_mia_3seed.sbatch"):
        script = (scripts_dir / name).read_text(encoding="utf-8")
        first_experiment = script.index("run_experiment.py")

        assert "LEGACY PROVENANCE ONLY" in script
        assert "scripts/run_main_uci_oulad_mooc.sbatch" in script
        assert 0 <= script.index("exit 2") < first_experiment


def test_historical_idea_is_not_presented_as_the_current_protocol():
    idea = (Path(__file__).parents[1] / "idea.md").read_text(encoding="utf-8")

    assert "Historical brainstorming only." in idea
    assert "docs/METHOD_AND_EXPERIMENTS.md" in idea
