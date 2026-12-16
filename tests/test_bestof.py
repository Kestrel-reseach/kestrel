"""Hardware-free tests for likelihood best-of and selective answering."""

from __future__ import annotations

from kestrel.bestof import (
    agreement_rate,
    best_sample_index,
    bestof_verdict,
    mean_logprob,
    selective_curve,
)
from scripts.run_bestof_screen import completion_logprobs


def test_mean_logprob_and_best_index() -> None:
    assert mean_logprob([-1.0, -3.0]) == -2.0
    assert mean_logprob([]) == float("-inf")
    samples = [("a", [-2.0, -2.0]), ("b", [-0.5, -0.5]), ("c", [-3.0])]
    assert best_sample_index(samples) == 1


def test_agreement_rate() -> None:
    assert agreement_rate(["x", "x", "y"]) == 2 / 3
    assert agreement_rate([]) == 0.0


def test_selective_curve_abstains_on_disagreement() -> None:
    rows = [
        {"correct": True, "agreement": 1.0},
        {"correct": True, "agreement": 0.75},
        {"correct": False, "agreement": 0.5},
        {"correct": False, "agreement": 0.25},
    ]
    curve = selective_curve(rows, coverages=(1.0, 0.5))
    assert curve[0]["accuracy_pct"] == 50.0
    assert curve[1]["accuracy_pct"] == 100.0
    assert curve[1]["answered"] == 2


def test_completion_logprobs_shapes() -> None:
    flat = {
        "choices": [{"text": "x", "logprobs": {"token_logprobs": [-0.1, None, -0.2]}}]
    }
    assert completion_logprobs(flat) == [-0.1, -0.2]
    nested = {
        "choices": [
            {
                "text": "x",
                "logprobs": {"content": [{"logprob": -0.3}, {"token_logprob": [-0.4]}]},
            }
        ]
    }
    assert completion_logprobs(nested) == [-0.3, -0.4]
    assert completion_logprobs({"choices": [{"text": "x"}]}) == []


def test_bestof_verdict_rule() -> None:
    assert (
        bestof_verdict(delta_pp=4.0, ci_pp=[1.0, 7.0], energy_ratio_value=3.5)[
            "verdict"
        ]
        == "DEMO_LIFT"
    )
    assert (
        bestof_verdict(delta_pp=-1.0, ci_pp=[-3.0, 1.0], energy_ratio_value=3.5)[
            "verdict"
        ]
        == "NO_LIFT"
    )
    assert (
        bestof_verdict(delta_pp=4.0, ci_pp=[1.0, 7.0], energy_ratio_value=5.5)[
            "verdict"
        ]
        == "INCONCLUSIVE"
    )
