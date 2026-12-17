"""
Build cases.jsonl and manifest.json from cases_def.py.   python -m bench.dataset.build

Output is deterministic (sorted keys, fixed dates), so the committed files can be compared with a fresh build to detect
hand edits or drift.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

from .cases_def import RETRIEVED, UCI, build_cases
from .fixtures import ALL_FIXTURES
from .mocks import MOCKS
from .schema import Case
from .validate import CASES_PATH, MANIFEST_PATH, ROOT, sha256_file

POLICY = ("TEST DATA ONLY. These cases are a held-out benchmark. They must not be used in prompts, few-shot examples, retrieval "
          "corpora, training or fine-tuning of any model, and must not be copied into the application. A leakage test enforces "
          "the last point. Synthetic data is made up; the public data is derived from the UCI Bank Marketing dataset (CC BY 4.0).")


def render_cases() -> str:
    cases = sorted((Case.model_validate(c) for c in build_cases()), key=lambda c: c.id)
    return "".join(json.dumps(c.model_dump(mode="json"), sort_keys=True, ensure_ascii=False) + "\n" for c in cases)


def render_manifest(cases_text: str) -> str:
    cases = [Case.model_validate(json.loads(line)) for line in cases_text.splitlines()]
    import hashlib
    return json.dumps({
        "name": "EAAWP Digital Marketing Manager benchmark", "dataset_version": 1, "created": RETRIEVED, "split": "test",
        "case_count": len(cases), "cases_sha256": hashlib.sha256(cases_text.encode("utf-8")).hexdigest(),
        "by_category": dict(sorted(Counter(c.category for c in cases).items())), "by_difficulty": dict(sorted(Counter(c.difficulty for c in cases).items())),
        "by_source_kind": dict(sorted(Counter(c.data_source.kind for c in cases).items())),
        "critical_cases": sorted(c.id for c in cases if c.evaluation.critical), "fixtures": list(ALL_FIXTURES),
        "mocks": {k: v["label"] for k, v in MOCKS.items()},
        "public_sources": [{"name": UCI["source"]["name"], "url": UCI["source"]["url"], "doi": UCI["source"]["doi"], "license": UCI["source"]["license"],
                            "outer_zip_sha256": UCI["source"]["outer_zip_sha256"], "csv_sha256": UCI["source"]["csv_sha256"],
                            "provenance": "bench/dataset/data/uci_bank_marketing_aggregates.json"}],
        "policy": POLICY,
    }, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def main() -> int:
    sys.path.insert(0, str(ROOT))
    text = render_cases()
    CASES_PATH.write_text(text, encoding="utf-8")
    MANIFEST_PATH.write_text(render_manifest(text), encoding="utf-8")
    print(f"wrote {CASES_PATH.name} ({text.count(chr(10))} cases, sha256 {sha256_file(CASES_PATH)[:12]}) and {MANIFEST_PATH.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
