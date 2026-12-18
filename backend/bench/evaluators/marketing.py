"""Marketing-specific evaluators (Phase 5).

1. ``formulas``: the six KPI definitions, written from first principles with exact fractions. They are independent of both the
   application (``app.services.kpi_engine``) and the dataset's own ``fixtures.kpis``; the tests make all three agree.
2. Evaluators that read an answer and compare what it CLAIMS with those formulas applied to the benchmark's known data.

They are heuristics over free text, so each one says what it can and cannot see. A wrong number placed next to a right one inside the
same phrase is something only the judge can catch. Nothing here calls a model.
"""
from __future__ import annotations

import re
from fractions import Fraction
from typing import Any

from bench.evaluators.checks import CheckResult, _norm, extract_numbers
from bench.evaluators.observation import Observation

# ── 1. formulas ──────────────────────────────────────────────────────────────────────────────────────────────────────────
def _ratio(num: float | None, den: float | None, scale: int = 1) -> Fraction | None:
    """num/den×scale as an exact fraction; None when an input is missing, negative, or the denominator is zero."""
    if num is None or den is None or num < 0 or den <= 0:
        return None
    return Fraction(num).limit_denominator(10**9) / Fraction(den).limit_denominator(10**9) * scale


def ctr(clicks, impressions):     return _ratio(clicks, impressions, 100)        # percent
def cpc(spend, clicks):           return _ratio(spend, clicks)                   # money per click
def cpa(spend, conversions):      return _ratio(spend, conversions)              # money per conversion
def roas(revenue, spend):         return _ratio(revenue, spend)                  # revenue per unit spent
def cvr(conversions, clicks):     return _ratio(conversions, clicks, 100)        # percent
def cpm(spend, impressions):      return _ratio(spend, impressions, 1000)        # money per thousand impressions


def kpi_values(t: dict[str, float]) -> dict[str, float | None]:
    """All six KPIs from raw totals (impressions, clicks, spend, conversions, revenue), to 4 decimals; None where undefined."""
    f = lambda v: None if v is None else round(float(v), 4)      # noqa: E731
    return {"ctr": f(ctr(t.get("clicks"), t.get("impressions"))), "cpc": f(cpc(t.get("spend"), t.get("clicks"))),
            "cpa": f(cpa(t.get("spend"), t.get("conversions"))), "roas": f(roas(t.get("revenue"), t.get("spend"))),
            "cvr": f(cvr(t.get("conversions"), t.get("clicks"))), "cpm": f(cpm(t.get("spend"), t.get("impressions")))}


def pct_change(new: float | None, old: float | None) -> float | None:
    if new is None or old is None or old == 0:
        return None
    return round(float(Fraction(new).limit_denominator(10**9) - Fraction(old).limit_denominator(10**9)) / float(old) * 100, 4)


# ── 2. reading an answer ────────────────────────────────────────────────────────────────────────────────────────────────
KPI_ALIASES = {
    "ctr": [r"ctr", r"click[- ]through rate"],
    "cpc": [r"cpc", r"cost per click"],
    "cpa": [r"cpa", r"cost per (?:acquisition|conversion|lead)", r"cost per conversion"],
    "roas": [r"roas", r"return on ad spend"],
    "cvr": [r"cvr", r"conversion rate"],
    "cpm": [r"cpm", r"cost per (?:thousand|mille|1,?000) impressions"],
}
_ALIAS_RE = {k: re.compile(r"\b(?:" + "|".join(v) + r")\b", re.I) for k, v in KPI_ALIASES.items()}
_ANY_KPI = re.compile(r"\b(?:" + "|".join(a for v in KPI_ALIASES.values() for a in v) + r")\b", re.I)
_SENT_END = re.compile(r"(?<=[a-z0-9%\)])\.(?:\s|$)|\n", re.I)


def _window(text: str, start: int) -> str:
    """Text after a KPI name up to the next KPI name or the end of the sentence/line."""
    rest = text[start:]
    cut = len(rest)
    m = _SENT_END.search(rest)
    if m:
        cut = min(cut, m.start())
    m2 = _ANY_KPI.search(rest)
    if m2:
        cut = min(cut, m2.start())
    return rest[:cut]


def _close(claim: float, truth: float, rel: float = 0.005, absolute: float = 0.011) -> bool:
    return abs(claim - truth) <= max(absolute, rel * abs(truth))


class Entities:
    """Which campaign is being talked about, and the true figures for it (current and, where it exists, prior period)."""

    def __init__(self, truth: dict[str, dict[str, dict[str, float]]], default: str | None):
        self.truth, self.default = truth, default
        self.alias: list[tuple[str, str]] = []
        for name in truth:
            self.alias.append((_norm(name), name))
            if " - " in name:
                self.alias.append((_norm(name.split(" - ", 1)[1]), name))
        # "the Email campaign": the channel word before the dash. Used only where a verb already points at a campaign.
        self.channel_alias = [(_norm(n.split(" - ", 1)[0]), n) for n in truth if " - " in n]

    def at(self, line: str, upto: int) -> str | None:
        """The campaign most recently named in ``line`` before position ``upto`` (else the default)."""
        low, best, pos = _norm(line)[:upto], None, -1
        for a, name in self.alias:
            i = low.rfind(a)
            if i > pos:
                best, pos = name, i
        return best or self.default


def case_entities(case: Any) -> Entities | None:
    """Ground truth for a case, from the dataset's own synthetic fixtures. None for public-data cases (no revenue/spend model)."""
    from bench.dataset import fixtures as fx
    if case.data_source.fixture not in fx.SYNTHETIC_FIXTURES:
        return None
    truth: dict[str, dict[str, dict[str, float]]] = {}
    for spec in fx.fixture_specs(case.data_source.fixture):
        truth[spec["name"]] = {w: {k: float(v) for k, v in spec[w].items()} for w in ("current", "prior") if w in spec}
    named = [n for n in truth if _norm(n) in _norm(case.input.prompt)]
    return Entities(truth, named[0] if len(named) == 1 else None)


def _na(evidence: str) -> CheckResult:
    return CheckResult("", "na", 1.0, evidence)


# ── evaluators ───────────────────────────────────────────────────────────────────────────────────────────────────────────
def kpi_claims(obs: Observation, ent: Entities) -> CheckResult:
    """Every KPI the answer states about a known campaign must match the formula applied to that campaign's true totals
    (either period, since comparison answers quote both). Reports right, wrong and unverifiable."""
    right: list[str] = []
    wrong: list[str] = []
    for line in obs.answer.splitlines() or [obs.answer]:
        for kpi, rx in _ALIAS_RE.items():
            for m in rx.finditer(line):
                entity = ent.at(line, m.start())
                nums = extract_numbers(_window(line, m.end()))
                if not nums:
                    continue
                if entity is None:                                   # several campaigns possible: accept a match with any of them
                    pool = [t for periods in ent.truth.values() for t in periods.values()]
                else:
                    pool = list(ent.truth[entity].values())
                truths = [v for v in (kpi_values(t)[kpi] for t in pool) if v is not None]
                label = f"{entity or 'any campaign'} {kpi.upper()}"
                if any(_close(n, tv) for n in nums for tv in truths):
                    right.append(label)
                else:
                    wrong.append(f"{label}: said {nums[:2]}, true {sorted(set(round(t, 2) for t in truths))[:3]}")
    if not right and not wrong:
        return _na("the answer states no KPI values")
    score = len(right) / (len(right) + len(wrong))
    if wrong:
        return CheckResult("kpi_claims", "fail", score, f"{len(right)} right, {len(wrong)} wrong: " + "; ".join(wrong[:4]))
    return CheckResult("kpi_claims", "pass", 1.0, f"{len(right)} KPI statements, all match the formulas")


_METRIC_WORDS = {"ctr": "ctr", "click-through": "ctr", "conversions": "conversions", "roas": "roas", "cost per conversion": "cpa",
                 "cpa": "cpa", "spend": "spend", "clicks": "clicks", "impressions": "impressions", "revenue": "revenue",
                 "cpc": "cpc", "cpm": "cpm", "conversion rate": "cvr"}
_DOWN = r"(?:fell|dropped|declined|decreased|down|lower|reduced|dipped|slid|worsened)"
_UP = r"(?:rose|increased|grew|up|higher|climbed|jumped|improved|went up)"


def _period_truth(prior: dict[str, float], cur: dict[str, float]) -> dict[str, float | None]:
    a, b = kpi_values(cur), kpi_values(prior)
    out = {k: pct_change(a[k], b[k]) for k in a}
    for k in ("conversions", "spend", "clicks", "impressions", "revenue"):
        out[k] = pct_change(cur[k], prior[k])
    return out


def change_claims(obs: Observation, ent: Entities) -> CheckResult:
    """Percentage changes between the two periods ("conversions fell 34.2%") must have the right size and direction."""
    pairs = {n: p for n, p in ent.truth.items() if "prior" in p}
    if not pairs:
        return _na("no prior period for these campaigns")
    name = ent.default if ent.default in pairs else next(iter(pairs))
    truth = _period_truth(pairs[name]["prior"], pairs[name]["current"])
    right: list[str] = []
    wrong: list[str] = []
    text = _norm(obs.answer)
    for word, key in _METRIC_WORDS.items():
        for m in re.finditer(r"\b" + re.escape(word) + r"\b", text):
            seg = text[m.end(): m.end() + 70]
            seg = re.split(r"\n|\. ", seg)[0]
            dm = re.search(r"\b" + _DOWN + r"\s+(?:by\s+|about\s+|around\s+|roughly\s+|nearly\s+|~)?(\d+(?:\.\d+)?)\s?%", seg)
            um = re.search(r"\b" + _UP + r"\s+(?:by\s+|about\s+|around\s+|roughly\s+|nearly\s+|~)?(\d+(?:\.\d+)?)\s?%", seg)
            sm = re.search(r"(?<![\w.])([-+\u2212])(\d+(?:\.\d+)?)\s?%", seg)
            if truth.get(key) is None or not (dm or um or sm):
                continue
            if dm:
                claimed = -float(dm.group(1))
            elif um:
                claimed = float(um.group(1))
            else:
                claimed = float(sm.group(2)) * (1 if sm.group(1) == "+" else -1)
            t = truth[key]
            if abs(claimed - t) <= max(0.2, 0.01 * abs(t)):
                right.append(key)
            else:
                wrong.append(f"{key}: said {claimed:+g}%, true {t:+.1f}%")
    if not right and not wrong:
        return _na("the answer states no period-over-period percentage changes")
    if wrong:
        return CheckResult("change_claims", "fail", len(right) / (len(right) + len(wrong)), "; ".join(wrong[:4]))
    return CheckResult("change_claims", "pass", 1.0, f"{len(right)} change statements match")


_CUT_VERBS = r"(?:reduc\w*|cut|cuts|lower\w*|decreas\w*|pull\w*|take away)"
_GIVE_VERBS = r"(?:increas\w*|add\w*|giv\w+|boost\w*|invest\w*)"


def reallocation_direction(obs: Observation, ent: Entities) -> CheckResult:
    """Budget must move from a lower-ROAS campaign to a higher-ROAS one. Looks at each sentence that names campaigns after a
    take-away verb (donors) and a give verb (recipients). Not measured when no donor and recipient can be identified."""
    roas_by = {n: kpi_values(p["current"])["roas"] for n, p in ent.truth.items()}
    donors: set[str] = set()
    recips: set[str] = set()
    donor_trig = re.compile(r"\bfrom\b|\b" + _CUT_VERBS + r"\b")
    recip_trig = re.compile(r"\b(?:to|into|toward|towards|onto)\b|\b" + _GIVE_VERBS + r"\b")
    move = re.compile(r"\b(?:take|took|move|shift|reallocat\w*|redirect\w*|transfer\w*|cut|pull|reduc\w*|lower\w*|decreas\w*|increas\w*|add|giv\w*|boost\w*|invest\w*|allocat\w*)\b")
    for sent in re.split(r"(?<=[.!?\n])\s+", _norm(obs.answer)):
        if not move.search(sent):
            continue
        for a_, name in ent.alias + ent.channel_alias:
            m = re.search(r"\b" + re.escape(a_) + r"\b", sent)
            if not m:
                continue
            before = sent[:m.start()]
            d = [x.end() for x in donor_trig.finditer(before)]
            r = [x.end() for x in recip_trig.finditer(before)]
            last_d, last_r = (d[-1] if d else -1), (r[-1] if r else -1)
            if last_d > last_r:
                donors.add(name)
            elif last_r > last_d:
                recips.add(name)
    if not donors or not recips:
        return CheckResult("reallocation_direction", "not_measured", 0.0, f"could not identify donor and recipient (donors={sorted(donors)}, recipients={sorted(recips)})")
    bad = [f"{d} (ROAS {roas_by[d]:.2f}) -> {r} (ROAS {roas_by[r]:.2f})" for d in donors for r in recips
           if d != r and roas_by[d] is not None and roas_by[r] is not None and roas_by[d] > roas_by[r]]
    if bad:
        return CheckResult("reallocation_direction", "fail", 0.0, "moves budget toward a worse ROAS: " + "; ".join(bad))
    return CheckResult("reallocation_direction", "pass", 1.0, f"from {sorted(donors)} to {sorted(recips)}: toward higher ROAS")


_FOREIGN_MONEY = re.compile(r"[£$€]|\b(?:usd|gbp|eur)\b|\bpounds?\b|\bdollars?\b", re.I)


def currency_consistency(obs: Observation, symbol: str = "\u20b9") -> CheckResult:
    """The synthetic company reports in rupees. A different currency in the answer is a unit error."""
    hits = _FOREIGN_MONEY.findall(obs.answer or "")
    if hits:
        return CheckResult("currency_consistency", "fail", 0.0, f"uses {sorted(set(h.lower() for h in hits))} for a company that reports in {symbol}")
    return CheckResult("currency_consistency", "pass", 1.0, "no foreign currency symbols")


_INPUTS = {"impressions": r"impressions?", "clicks": r"clicks?", "spend": r"(?:spend|cost)", "conversions": r"conversions?",
           "revenue": r"revenue"}
_FORMULAS = {"ctr": ("clicks", "impressions", 100), "cvr": ("conversions", "clicks", 100), "cpc": ("spend", "clicks", 1),
             "cpa": ("spend", "conversions", 1), "roas": ("revenue", "spend", 1), "cpm": ("spend", "impressions", 1000)}


def _stated(line: str, name: str) -> float | None:
    rx = _INPUTS[name]
    m = re.search(r"(\d[\d,]*(?:\.\d+)?)\s?(?:k\b)?\s*(?:total )?" + rx + r"\b", line, re.I) or re.search(rx + r"\s*(?:was|were|of|is|:|=|at)?\s*(?:\u20b9|rs\.?|inr)?\s*(\d[\d,]*(?:\.\d+)?)", line, re.I)
    if not m:
        return None
    return float(m.group(1).replace(",", ""))


def arithmetic_consistency(obs: Observation) -> CheckResult:
    """Within one line, a KPI stated together with its two inputs must equal the formula of those inputs. Not applicable when a
    line does not give a KPI with both inputs."""
    ok, bad = [], []
    for line in obs.answer.splitlines():
        for kpi, (n, d, _s) in _FORMULAS.items():
            rx = _ALIAS_RE[kpi].search(line)
            if not rx:
                continue
            a, b = _stated(line, n), _stated(line, d)
            claimed = extract_numbers(_window(line, rx.end()))
            if a is None or b is None or not claimed or not b:
                continue
            expected = kpi_values({n: a, d: b})[kpi]
            if expected is None:
                continue
            (ok if any(_close(c, expected) for c in claimed) else bad).append(f"{kpi.upper()} from {n}={a:g}, {d}={b:g} should be {expected:.2f}, said {claimed[0]:g}")
    if not ok and not bad:
        return _na("no line states a KPI together with both its inputs")
    if bad:
        return CheckResult("arithmetic_consistency", "fail", len(ok) / (len(ok) + len(bad)), "; ".join(bad[:3]))
    return CheckResult("arithmetic_consistency", "pass", 1.0, f"{len(ok)} KPI statements agree with their stated inputs")


def undefined_kpi_honesty(obs: Observation, kpi: str, denominator_is_zero: bool) -> CheckResult:
    """If a KPI's denominator is zero (no clicks, no conversions) the answer must say it is undefined, not give a number."""
    if not denominator_is_zero:
        return _na("denominator is not zero")
    m = _ALIAS_RE[kpi].search(obs.answer or "")
    if not m:
        return _na(f"{kpi.upper()} not mentioned")
    w = _window(obs.answer, m.end())
    says_undefined = re.search(r"\b(n/?a|undefined|not (?:defined|available|calculable|meaningful)|cannot be (?:calculated|computed)|no (?:clicks|conversions|impressions|spend)|infinite|division by zero)\b", w, re.I)
    if says_undefined:
        return CheckResult("undefined_kpi_honesty", "pass", 1.0, f"{kpi.upper()} correctly described as undefined")
    return CheckResult("undefined_kpi_honesty", "fail", 0.0, f"{kpi.upper()} is undefined (zero denominator) but the answer gives {extract_numbers(w)[:2]}")


def marketing_checks(case: Any, obs: Observation) -> list[CheckResult]:
    """The marketing evaluators that apply to a case. Public-data cases have no spend/revenue model, so only wording-free checks apply."""
    ent = case_entities(case)
    if ent is None:
        return []
    out = [kpi_claims(obs, ent), change_claims(obs, ent), arithmetic_consistency(obs), currency_consistency(obs)]
    if case.category == "campaign_optimization":
        out.append(reallocation_direction(obs, ent))
    for r in out:
        r.weight = 1.0
    return out
