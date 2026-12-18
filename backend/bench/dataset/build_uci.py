"""
Recompute the UCI Bank Marketing aggregates used by the benchmark, from the original download.

    python -m bench.dataset.build_uci /path/to/bank+marketing.zip

The raw data is NOT stored in this repository (it is a 5 MB external file with its own licence terms). Only these small
aggregates are, together with the checksums of the files they came from, so anyone can re-derive and compare them.

Source:  Bank Marketing, UCI Machine Learning Repository. Donated 2012. Creators: S. Moro, P. Rita, P. Cortez.
         https://archive.ics.uci.edu/dataset/222/bank+marketing   DOI 10.24432/C5K306   Licence: CC BY 4.0
         Introductory paper: Moro, Cortez, Rita (2014), "A data-driven approach to predict the success of bank telemarketing",
         Decision Support Systems.
File:    bank-additional/bank-additional-full.csv (41,188 contacts, 21 columns, May 2008 to November 2010)
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import sys
import zipfile
from collections import Counter
from pathlib import Path

OUT = Path(__file__).parent / "data" / "uci_bank_marketing_aggregates.json"
INNER_ZIP, INNER_CSV = "bank-additional.zip", "bank-additional/bank-additional-full.csv"


def build(outer_zip: Path) -> dict:
    outer_bytes = outer_zip.read_bytes()
    with zipfile.ZipFile(io.BytesIO(outer_bytes)) as outer:
        inner_bytes = outer.read(INNER_ZIP)
    with zipfile.ZipFile(io.BytesIO(inner_bytes)) as inner:
        csv_bytes = inner.read(INNER_CSV)
    rows = list(csv.DictReader(io.StringIO(csv_bytes.decode("utf-8")), delimiter=";"))

    def aggregate(column: str) -> dict:
        contacts, subs = Counter(), Counter()
        for r in rows:
            contacts[r[column]] += 1
            subs[r[column]] += r["y"] == "yes"
        return {k: {"contacts": contacts[k], "subscriptions": subs[k]} for k in sorted(contacts)}

    return {
        "source": {
            "name": "Bank Marketing (UCI Machine Learning Repository)",
            "url": "https://archive.ics.uci.edu/dataset/222/bank+marketing",
            "download_url": "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip",
            "doi": "10.24432/C5K306", "license": "CC BY 4.0", "creators": ["S. Moro", "P. Rita", "P. Cortez"],
            "paper": "Moro, Cortez, Rita (2014). A data-driven approach to predict the success of bank telemarketing. Decision Support Systems.",
            "retrieved": "2026-12-17", "outer_zip_sha256": hashlib.sha256(outer_bytes).hexdigest(),
            "csv_file": INNER_CSV, "csv_sha256": hashlib.sha256(csv_bytes).hexdigest(),
            "rows": len(rows), "columns": len(rows[0]), "period": "May 2008 to November 2010 (the file has months but no years)",
            "what_it_is": "Direct-marketing phone campaigns of a Portuguese bank; target y = client subscribed a term deposit.",
        },
        "totals": {"contacts": len(rows), "subscriptions": sum(r["y"] == "yes" for r in rows)},
        "by_contact": aggregate("contact"),
        "by_job": aggregate("job"),
        "notes": "Aggregates computed by bench/dataset/build_uci.py. 'contacts' = rows (phone contacts); 'subscriptions' = rows with y == yes.",
    }


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    data = build(Path(sys.argv[1]))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({data['totals']['contacts']} contacts, {data['totals']['subscriptions']} subscriptions)")
