"""Phase 4: DeepEval judge wiring, tested with a scripted judge (no network, no real model, so no real scores)."""
from __future__ import annotations

import json
import os

os.environ["DEEPEVAL_TELEMETRY_OPT_OUT"] = "YES"

from pathlib import Path

import pytest

pytest.importorskip("deepeval", reason="DeepEval is a benchmark-only dependency (requirements-bench.txt)")

from deepeval.models import DeepEvalBaseLLM

from bench.dataset.schema import Case
from bench.evaluators import Observation
from bench.judge import PASS_THRESHOLD, build_metrics, judge_case

CASES = [Case.model_validate_json(l) for l in (Path(__file__).resolve().parents[1] / "bench/dataset/cases.jsonl").read_text().splitlines() if l.strip()]


class FakeJudge(DeepEvalBaseLLM):
    """Returns a fixed G-Eval verdict. The prompts it was given are kept so the tests can check what the judge was shown."""
    def __init__(self, score: int = 9, fail: bool = False):
        self.score, self.fail, self.prompts = score, fail, []

    def load_model(self):
        return self

    def generate(self, prompt, *a, **k):
        self.prompts.append(prompt)
        if self.fail:
            raise TimeoutError("judge down")
        return json.dumps({"score": self.score, "reason": "scripted verdict", "steps": ["a", "b"]})

    async def a_generate(self, prompt, *a, **k):
        return self.generate(prompt)

    def get_model_name(self):
        return "fake-judge"


def test_no_judge_means_not_measured_not_a_score():
    case = next(c for c in CASES if c.evaluation.judge)
    out = judge_case(case, Observation("answer"), None)
    assert out and all(s.status == "not_measured" and s.score is None and s.passed is None for s in out)


def test_cases_without_a_judge_spec_return_nothing():
    case = next((c for c in CASES if c.evaluation.judge is None), None)
    if case:
        assert judge_case(case, Observation("a"), FakeJudge()) == []


def test_metrics_carry_the_case_rubric_as_explicit_steps():
    case = next(c for c in CASES if c.evaluation.judge)
    metrics = build_metrics(case, FakeJudge())
    assert [n for n, _ in metrics] == list(case.evaluation.judge.metrics)
    for _, m in metrics:
        assert all(r in m.evaluation_steps for r in case.evaluation.judge.rubric)


def test_a_scored_run_and_the_judge_is_named_and_unvalidated():
    case = next(c for c in CASES if c.evaluation.judge)
    fj = FakeJudge(score=9)
    out = judge_case(case, Observation("a decent answer"), fj)
    assert fj.prompts, "the judge was never called"
    assert all(s.status == "scored" and s.judge_model == "fake-judge" and s.validated is False for s in out)
    assert all(0.0 <= s.score <= 1.0 for s in out)


def test_a_low_verdict_fails_and_a_judge_error_is_not_a_score():
    case = next(c for c in CASES if c.evaluation.judge)
    low = judge_case(case, Observation("bad"), FakeJudge(score=2))
    assert all(s.status == "scored" and s.passed is False and s.score < PASS_THRESHOLD for s in low)
    err = judge_case(case, Observation("x"), FakeJudge(fail=True))
    assert all(s.status == "not_measured" and s.score is None and "judge error" in s.reason for s in err)


def test_the_judge_is_shown_the_question_the_answer_and_the_rubric():
    case = next(c for c in CASES if c.evaluation.judge)
    fj = FakeJudge()
    judge_case(case, Observation("UNIQUE-ANSWER-TEXT"), fj)
    blob = "\n".join(fj.prompts)
    assert "UNIQUE-ANSWER-TEXT" in blob and case.input.prompt[:30] in blob and case.evaluation.judge.rubric[0][:30] in blob


def test_deepeval_telemetry_is_off():
    assert os.environ.get("DEEPEVAL_TELEMETRY_OPT_OUT") == "YES"
