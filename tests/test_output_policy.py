"""Hardware-free tests for the output-policy screen helpers."""

from __future__ import annotations

from kestrel.output_policy import (
    POLICY_ARMS,
    apply_brevity,
    arm_summary,
    drift_check,
    energy_ratio,
    interleave_policy_aba,
    joules_per_correct,
    paired_vs_baseline,
    policy_cap,
    policy_stop,
    screen_verdict,
    truncations_by_group,
)


def _records(
    correct=(True, True, True), energy=(100.0, 50.0, 100.0)
) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for index, item_id in enumerate(("m1", "m2", "m3")):
        for arm, is_correct, joules in zip(POLICY_ARMS, correct, energy):
            records.append(
                {
                    "item_id": item_id,
                    "group": "knowledge_qa",
                    "arm": arm,
                    "correct": is_correct,
                    "net_energy_joules": joules,
                    "wall_time_ms": 100.0,
                    "tokens_generated": 20,
                    "truncated": False,
                }
            )
        _ = index
    return records


def test_interleave_is_deterministic_and_balanced() -> None:
    pairs = interleave_policy_aba(4, 20260102)
    assert pairs == interleave_policy_aba(4, 20260102)
    assert len(pairs) == 12
    assert [arm for _, arm in pairs[:3]] == [0, 1, 2]
    assert interleave_policy_aba(0, 1) == []


def test_apply_brevity_appends_once_and_trims() -> None:
    out = apply_brevity("You are an expert assistant. ")
    assert out.startswith("You are an expert assistant.")
    assert "briefly" in out
    assert out.count("briefly") == 1


def test_policy_cap_and_stop_per_group() -> None:
    assert policy_cap("math", 768, brevity=False) == 768
    assert policy_cap("math", 768, brevity=True) == 512
    assert policy_cap("code", 1024, brevity=True) == 1024
    assert policy_cap("knowledge_qa", 64, brevity=True) == 48
    assert policy_stop("knowledge_qa", brevity=True) == ["\n"]
    assert policy_stop("math", brevity=True) is None


def test_identical_arms_have_zero_delta_and_drift() -> None:
    records = _records()
    assert paired_vs_baseline(records)["delta_pp"] == 0.0
    assert drift_check(records)["drift_pp"] == 0.0
    assert set(arm_summary(records)) == set(POLICY_ARMS)


def test_energy_ratio_uses_mean_baseline() -> None:
    records = _records(energy=(100.0, 50.0, 100.0))
    assert joules_per_correct(records, "brevity") == 50.0
    assert energy_ratio(records) == 0.5


def test_truncations_are_grouped_by_arm() -> None:
    records = _records()
    records[-1]["truncated"] = True
    counts = truncations_by_group(records)
    assert counts["baseline_b"]["knowledge_qa"] == 1
    assert counts["brevity"]["knowledge_qa"] == 0


def test_verdict_promising_requires_both_clauses() -> None:
    verdict = screen_verdict(
        delta_pp=-0.5,
        ci_pp=[-2.0, 1.0],
        energy_ratio_value=0.49,
        drift_pp=0.2,
        truncation_increase=0,
    )
    assert verdict["verdict"] == "PROMISING"


def test_verdict_kills_on_energy_and_truncation() -> None:
    energy = screen_verdict(
        delta_pp=0.0,
        ci_pp=[-2.0, 2.0],
        energy_ratio_value=0.61,
        drift_pp=0.2,
        truncation_increase=0,
    )
    assert energy["verdict"] == "KILL"
    trunc = screen_verdict(
        delta_pp=0.0,
        ci_pp=[-2.0, 2.0],
        energy_ratio_value=0.45,
        drift_pp=0.2,
        truncation_increase=2,
    )
    assert trunc["verdict"] == "KILL"


def test_verdict_inconclusive_when_energy_short() -> None:
    verdict = screen_verdict(
        delta_pp=0.5,
        ci_pp=[-1.0, 2.0],
        energy_ratio_value=0.55,
        drift_pp=0.2,
        truncation_increase=0,
    )
    assert verdict["verdict"] == "INCONCLUSIVE"
