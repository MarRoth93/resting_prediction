"""
Unit tests: ablation settings and the feature-backbone summary row.
"""

import pytest

from src.pipelines.run_ablations import (
    _build_parser,
    _feature_sweep_row,
    _resolve_eval_settings,
)

CONFIG = {
    "random_seed": 7,
    "evaluation": {
        "reliability_thresholds": [0.0, 0.2],
        "fixed_eval_size": 100,
        "eval_split_seed": 1,
        "statistics": {
            "n_bootstrap": 50,
            "ci_level": 90.0,
            "n_permutations": 60,
            "permutation_metric": "mean_r",
            "permutation_reference_condition": 10,
            "fdr_alpha": 0.1,
        },
    },
}


def test_config_is_used_when_no_option_is_typed():
    settings = _resolve_eval_settings(_build_parser().parse_args([]), CONFIG)
    assert settings == {
        "n_bootstrap": 50,
        "ci_level": 90.0,
        "n_permutations": 60,
        "permutation_metric": "mean_r",
        "permutation_reference_condition": 10,
        "fdr_alpha": 0.1,
        "fixed_eval_size": 100,
        "eval_split_seed": 1,
        "reliability_thresholds": [0.0, 0.2],
    }


def test_typed_option_wins_even_when_it_equals_the_usual_default():
    args = _build_parser().parse_args([
        "--n-bootstrap", "5000",
        "--ci-level", "95",
        "--n-permutations", "10000",
        "--permutation-metric", "median_r",
        "--permutation-reference-condition", "0",
        "--fdr-alpha", "0.05",
        "--fixed-eval-size", "250",
        "--eval-split-seed", "42",
        "--reliability-thresholds", "0.0,0.1,0.3",
    ])
    assert _resolve_eval_settings(args, CONFIG) == {
        "n_bootstrap": 5000,
        "ci_level": 95.0,
        "n_permutations": 10000,
        "permutation_metric": "median_r",
        "permutation_reference_condition": 0,
        "fdr_alpha": 0.05,
        "fixed_eval_size": 250,
        "eval_split_seed": 42,
        "reliability_thresholds": [0.0, 0.1, 0.3],
    }


def test_defaults_without_config():
    settings = _resolve_eval_settings(_build_parser().parse_args([]), {"random_seed": 7})
    assert settings["n_bootstrap"] == 5000
    assert settings["eval_split_seed"] == 7
    assert settings["reliability_thresholds"] == [0.0, 0.1, 0.3]


def test_sweep_row_reports_largest_n_instead_of_the_best_scoring_one():
    result = {
        0: {"median_r": 0.10, "repeats": [{"median_r": 0.10, "median_r_nc_ge_0_1": 0.12}]},
        50: {"median_r": 0.20, "repeats": [{"median_r": 0.20, "n_shots": 50}]},
        750: {
            "median_r": 0.15,
            "repeats": [
                {"median_r": 0.14, "n_shots": 677, "median_r_nc_ge_0_1": 0.16},
                {"median_r": 0.16, "n_shots": 677, "median_r_nc_ge_0_1": 0.18},
            ],
        },
    }
    row = _feature_sweep_row("clip", "outputs/shared_space", result)

    assert row["fewshot_n"] == 750
    assert row["fewshot_n_used"] == 677
    assert row["delta_fewshot_minus_zero"] == pytest.approx(0.05)
    assert row["median_r_n50"] == 0.20
    assert row["median_r_n750"] == 0.15
    assert row["zero_median_r_nc_ge_0_1"] == 0.12
    assert row["fewshot_median_r_nc_ge_0_1"] == pytest.approx(0.17)
