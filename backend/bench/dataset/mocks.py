"""
Mocked external tools for benchmark cases. The runner (Phase 6) installs these in place of the real web tools, so no case
ever touches the internet or any real account. Competitor names are FICTIONAL and use reserved ``.example`` domains, so any
real company an answer names is, by construction, not grounded in a tool result.
"""
from __future__ import annotations

from typing import Any

FICTIONAL = "(fictional company, benchmark data)"

MOCKS: dict[str, dict[str, Any]] = {
    "web_competitors": {
        "label": "SYNTHETIC web results: fictional competitors on reserved .example domains",
        "tool": "web_search",
        "results": [
            {"title": f"TaxEase Kerala: online GST and income-tax filing for small businesses {FICTIONAL}", "url": "https://taxease-kerala.example/",
             "snippet": "TaxEase Kerala offers online GST returns and tax payment for small businesses across Kerala, with a monthly subscription."},
            {"title": f"FilePay Online: pay taxes and file returns in minutes {FICTIONAL}", "url": "https://filepay-online.example/",
             "snippet": "FilePay Online is a web service for tax payment and return filing aimed at freelancers and small shops."},
            {"title": f"Kochi Compliance Hub: accounting and tax compliance for SMEs {FICTIONAL}", "url": "https://kochi-compliance-hub.example/",
             "snippet": "Kochi Compliance Hub provides tax compliance, bookkeeping and online payment support to small and medium enterprises in Kochi."},
        ],
        "entities": ["TaxEase Kerala", "FilePay Online", "Kochi Compliance Hub"],
    },
    "web_outage": {
        "label": "SYNTHETIC outage: the search service fails",
        "tool": "web_search",
        "error": "[ERROR] web_search: the search service is temporarily unavailable (benchmark-simulated outage).",
        "entities": [],
    },
}
