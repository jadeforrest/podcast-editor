"""Per-file mutation scores from `mutmut results --all true` output (used by ./mutation).

Score = (killed + timeout) / (all - skipped), as mutmut computes it. Timeouts are shown separately because they
count as kills: a rising timeout count can hide survivors.
"""

from __future__ import annotations

import re
import sys
from collections import Counter, defaultdict

LINE = re.compile(r"^\s*(?P<module>[\w.]+?)\.(?:x_|xǁ)\S*__mutmut_\d+: (?P<status>.+?)\s*$")
COLUMNS = ["killed", "timeout", "survived", "no tests", "suspicious", "segfault", "skipped"]


def tally(lines: list[str]) -> dict[str, Counter]:
    by_file: dict[str, Counter] = defaultdict(Counter)
    for line in lines:
        m = LINE.match(line)
        if m:
            by_file[m["module"].replace(".", "/") + ".py"][m["status"]] += 1
    return by_file


def score(c: Counter) -> float:
    tested = sum(c.values()) - c["skipped"]
    return 100.0 * (c["killed"] + c["timeout"]) / tested if tested else 0.0


def report(by_file: dict[str, Counter]) -> str:
    rows = [f"{'file':<24}{'score':>8}{'total':>7}" + "".join(f"{c:>11}" for c in COLUMNS)]
    total: Counter = Counter()
    for name in sorted(by_file):
        c = by_file[name]
        total += c
        rows.append(f"{name:<24}{score(c):>7.1f}%{sum(c.values()):>7}" + "".join(f"{c[k]:>11}" for k in COLUMNS))
    rows.append(f"{'ALL (list-dependent)':<24}{score(total):>7.1f}%{sum(total.values()):>7}"
                + "".join(f"{total[k]:>11}" for k in COLUMNS))
    other = sorted(set(total) - set(COLUMNS))
    if other:
        rows.append("other statuses: " + ", ".join(f"{k}={total[k]}" for k in other))
    return "\n".join(rows)


if __name__ == "__main__":
    print(report(tally(open(sys.argv[1]).read().splitlines())))
