from scripts.run_improvement_cycle import should_promote


def _report(f1: float, false_correction_rate: float = 0.002) -> dict:
    return {
        "correction": {"f1": f1},
        "false_correction_rate": false_correction_rate,
    }


def test_improvement_cycle_requires_broad_gain_without_extra_false_corrections() -> None:
    baseline_vsec = _report(0.45)
    baseline_wiki = _report(0.67)

    assert should_promote(_report(0.58), _report(0.68), baseline_vsec, baseline_wiki)
    assert not should_promote(_report(0.58, 0.01), _report(0.68), baseline_vsec, baseline_wiki)
    assert not should_promote(_report(0.58), _report(0.60), baseline_vsec, baseline_wiki)
