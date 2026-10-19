"""Run the triple_schema validation gate over a triples JSON file.

Usage:
    python -m src.triple_validate --in data/triples_raw.json \
        --kept-out data/triples_kept.json --rejected-out data/triples_rejected.json

Input JSON: {"triples": [ {head, head_type, relation, tail, tail_type, ...}, ... ]}
(the format produced by graph_build.py's extraction output, and of data/triples.json).

Emits a kept file (same schema, normalised) and a rejected file (each entry
annotated with a "reject_reason"), plus a summary table on stdout.
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
from typing import Any, Dict, List

from .triple_schema import validate_triple


def load_triples(path: str) -> List[Dict[str, Any]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    triples = data.get("triples", data) if isinstance(data, dict) else data
    if not isinstance(triples, list):
        raise ValueError(f"{path} does not contain a list of triples")
    return triples


def run_gate(triples: List[Dict[str, Any]]) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    kept: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []
    for t in triples:
        ok, normalised, reason = validate_triple(t)
        if ok:
            kept.append(normalised)
        else:
            rejected_entry = dict(t)
            rejected_entry["reject_reason"] = reason
            rejected.append(rejected_entry)
    return kept, rejected


def print_summary(triples: List[Dict[str, Any]], kept: List[Dict[str, Any]], rejected: List[Dict[str, Any]]) -> None:
    total = len(triples)
    raw_relation_counts = collections.Counter((t.get("relation") or "").strip() for t in triples)
    kept_relation_counts = collections.Counter(t["relation"] for t in kept)
    reject_reason_counts = collections.Counter(r["reject_reason"] for r in rejected)

    print(f"\n=== Validation gate summary ===")
    print(f"Input triples:   {total}")
    print(f"Kept:            {len(kept)} ({len(kept) / total:.1%})")
    print(f"Rejected:        {len(rejected)} ({len(rejected) / total:.1%})")
    print(f"Distinct raw relation strings:  {len(raw_relation_counts)}")

    print("\nKept, by normalised relation type:")
    for rel, n in kept_relation_counts.most_common():
        print(f"  {n:5d}  {rel}")
    related_to_share = kept_relation_counts.get("RELATED_TO", 0) / len(kept) if kept else 0.0
    print(f"  -> RELATED_TO share of kept: {related_to_share:.1%}")

    if reject_reason_counts:
        print("\nRejected, by reason (top 20):")
        for reason, n in reject_reason_counts.most_common(20):
            print(f"  {n:5d}  {reason}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--in", dest="in_path", required=True, help="Input triples JSON")
    parser.add_argument("--kept-out", required=True, help="Output path for kept/normalised triples")
    parser.add_argument("--rejected-out", required=True, help="Output path for rejected triples + reasons")
    args = parser.parse_args()

    triples = load_triples(args.in_path)
    kept, rejected = run_gate(triples)

    Path(args.kept_out).write_text(
        json.dumps({"triples": kept}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    Path(args.rejected_out).write_text(
        json.dumps({"triples": rejected}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Wrote {len(kept)} kept triples to {args.kept_out}")
    print(f"Wrote {len(rejected)} rejected triples to {args.rejected_out}")

    print_summary(triples, kept, rejected)


if __name__ == "__main__":
    main()
