"""
Validate the benchmark dataset: structure, vocabulary, cross-references, provenance and tamper evidence.

    python -m bench.dataset.validate           (exit code 0 = valid)

Checks: every case parses against the schema; ids are unique; every category has cases; required tools really exist in the
application; fixtures and mocks referenced exist; public-data cases point at a provenance file with checksums; the manifest's
hash matches cases.jsonl; no case lacks a critical check where it is marked critical.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

from .schema import CATEGORIES, Case

HERE = Path(__file__).parent
CASES_PATH, MANIFEST_PATH = HERE / "cases.jsonl", HERE / "manifest.json"
ROOT = HERE.parent.parent            # backend/
HUB_TOOLS = {"find_tools", "build_tool", "make_chart"}


def known_tools() -> set[str]:
    from app.actions.registry import ACTION_REGISTRY
    from app.tools.registry import MASTER_TOOL_REGISTRY
    from app.tools.web_tools import WEB_TOOLS
    return set(MASTER_TOOL_REGISTRY) | set(ACTION_REGISTRY) | set(WEB_TOOLS) | HUB_TOOLS


def load_cases(path: Path = CASES_PATH) -> list[Case]:
    return [Case.model_validate(json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def problems(path: Path = CASES_PATH, manifest_path: Path = MANIFEST_PATH) -> list[str]:
    from .fixtures import ALL_FIXTURES
    from .mocks import MOCKS
    out: list[str] = []
    try:
        cases = load_cases(path)
    except Exception as exc:  # noqa: BLE001
        return [f"cases do not parse: {exc}"]
    ids = [c.id for c in cases]
    out += [f"duplicate id {i}" for i, n in Counter(ids).items() if n > 1]
    by_cat = Counter(c.category for c in cases)
    out += [f"category {cat} has no cases" for cat in CATEGORIES if by_cat[cat] == 0]
    tools = known_tools()
    for c in cases:
        for entry in [*c.required_tools, *(t for ch in c.evaluation.deterministic if ch.type in ("tool_called", "tool_not_called")
                                           for t in ch.args.get("tools", []))]:
            for name in entry.split("|"):
                if name not in tools:
                    out.append(f"{c.id}: unknown tool '{name}'")
        if c.data_source.fixture not in ALL_FIXTURES:
            out.append(f"{c.id}: unknown fixture '{c.data_source.fixture}'")
        for m in c.data_source.mocks:
            if m not in MOCKS:
                out.append(f"{c.id}: unknown mock '{m}'")
        if c.data_source.kind == "public_dataset":
            prov = c.data_source.provenance
            if not prov or not (ROOT / prov).exists():
                out.append(f"{c.id}: public dataset without a provenance file")
            else:
                src = json.loads((ROOT / prov).read_text())["source"]
                for k in ("outer_zip_sha256", "csv_sha256"):
                    if not re.fullmatch(r"[0-9a-f]{64}", src.get(k, "")):
                        out.append(f"{c.id}: provenance lacks {k}")
                if src.get("license") != "CC BY 4.0" or not src.get("doi"):
                    out.append(f"{c.id}: provenance lacks the licence or DOI")
        if c.evaluation.critical and not any(ch.critical for ch in c.evaluation.deterministic):
            out.append(f"{c.id}: critical case without a critical check")
        if "SYNTHETIC" not in c.data_source.label and "PUBLIC" not in c.data_source.label:
            out.append(f"{c.id}: data_source.label must say SYNTHETIC or PUBLIC")
    if manifest_path.exists():
        m = json.loads(manifest_path.read_text())
        if m.get("cases_sha256") != sha256_file(path):
            out.append("manifest hash does not match cases.jsonl (the file was edited without rebuilding)")
        if m.get("case_count") != len(cases):
            out.append("manifest case_count does not match")
    else:
        out.append("manifest.json is missing")
    return out


def main() -> int:
    sys.path.insert(0, str(ROOT))
    found = problems()
    cases = load_cases()
    print(f"{len(cases)} cases | categories: {dict(Counter(c.category for c in cases))} | difficulty: {dict(Counter(c.difficulty for c in cases))}")
    for p in found:
        print("PROBLEM:", p)
    print("VALID" if not found else f"{len(found)} problem(s)")
    return 0 if not found else 1


if __name__ == "__main__":
    raise SystemExit(main())
