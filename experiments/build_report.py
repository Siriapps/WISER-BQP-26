#!/usr/bin/env python3
"""Inject generated tables into the report between named markers.

    python experiments/build_report.py

``report/report.md`` is the canonical document and is edited by hand, except for
the regions delimited by ``<!-- BEGIN:table_x -->`` / ``<!-- END:table_x -->``,
which are overwritten from ``results/``.  Numbers in the report therefore cannot
drift away from the runs that produced them.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import make_tables  # noqa: E402

REPORT = ROOT / "report" / "report.md"


def main() -> None:
    by_name = make_tables.load()
    blocks = {
        "table_headline": make_tables.table_headline(by_name),
        "table_frequency_matching": make_tables.table_frequency_matching(by_name),
        "table_ablations": make_tables.table_ablations(by_name),
        "table_xai": make_tables.table_xai(by_name),
        "table_support": make_tables.table_support(by_name),
        "table_barren": make_tables.table_barren(),
    }
    text = REPORT.read_text()
    for key, body in blocks.items():
        # The markers may sit on adjacent lines (empty region) or wrap existing
        # content, so the newlines between them are optional and re-emitted here.
        pattern = re.compile(rf"<!-- BEGIN:{key} -->.*?<!-- END:{key} -->", re.S)
        if not pattern.search(text):
            print(f"  marker {key} not found, skipping")
            continue
        replacement = (f"<!-- BEGIN:{key} -->\n{body or '_(no runs yet)_'}\n<!-- END:{key} -->")
        text = pattern.sub(lambda _m: replacement, text)
    REPORT.write_text(text)
    n = sum(len(v) for v in by_name.values())
    print(f"injected {len(blocks)} tables from {n} run records into {REPORT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
