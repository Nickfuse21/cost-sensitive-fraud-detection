"""Command line.

python -m fraudguard train      # download the public data, train, write models/default and docs/benchmark.json
python -m fraudguard serve      # API and console on http://127.0.0.1:8000
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="fraudguard")
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train", help="train and evaluate on the public Sparkov data")
    t.add_argument("--out", default="models/default")
    t.add_argument("--report", default="docs/benchmark.json")
    t.add_argument("--cache", default=".cache")
    s = sub.add_parser("serve", help="API and console")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    a = p.parse_args(argv)

    if a.cmd == "train":
        from fraudguard.evaluate import run

        rep = run(Path(a.out), Path(a.report), Path(a.cache))
        print(json.dumps(rep["ranking"], indent=2))
        for name, r in rep["policies"].items():
            print(f"{name:<42}{r['total_cost']:>12,.0f}  stopped {r['fraud_amount_stopped_share']:.1%}"
                  f"  genuine declined {r['genuine_declined']:>4}  reviews/day {r['reviews_per_day']}")  # fmt: skip
    else:
        import uvicorn

        uvicorn.run("fraudguard.api:app", host=a.host, port=a.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
