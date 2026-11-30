import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("mutation_summary", Path(__file__).parent.parent / "tools/mutation_summary.py")
ms = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ms)

RESULTS = """\
    podedit.align.x_lcs_pairs__mutmut_1: killed
    podedit.align.x_lcs_pairs__mutmut_2: survived
    podedit.align.x_shift__mutmut_1: timeout
    podedit.align.x_shift__mutmut_2: skipped
    podedit.render.xǁGraphǁadd_input__mutmut_1: no tests
    podedit.render.xǁGraphǁadd_input__mutmut_2: caught by type check
not a result line
"""


def test_tally_groups_by_file_including_methods():
    by_file = ms.tally(RESULTS.splitlines())
    assert by_file["podedit/align.py"] == {"killed": 1, "survived": 1, "timeout": 1, "skipped": 1}
    assert by_file["podedit/render.py"] == {"no tests": 1, "caught by type check": 1}


def test_score_counts_timeouts_as_kills_and_drops_skipped():
    by_file = ms.tally(RESULTS.splitlines())
    assert ms.score(by_file["podedit/align.py"]) == 200 / 3
    assert ms.score(by_file["podedit/render.py"]) == 0.0
    assert ms.score(ms.Counter()) == 0.0


def test_report_has_a_row_per_file_a_total_and_unknown_statuses():
    out = ms.report(ms.tally(RESULTS.splitlines())).splitlines()
    assert out[1].startswith("podedit/align.py") and "66.7%" in out[1]
    assert out[3].startswith("ALL (list-dependent)") and "40.0%" in out[3]
    assert out[4] == "other statuses: caught by type check=1"
