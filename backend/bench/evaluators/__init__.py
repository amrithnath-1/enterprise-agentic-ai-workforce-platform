"""Deterministic evaluators for the DMM benchmark (Phase 4). No model is called here: every check is plain, testable code."""
from bench.evaluators.observation import Observation, ToolCall                       # noqa: F401
from bench.evaluators.checks import CHECKS, CheckResult, run_check                    # noqa: F401
from bench.evaluators.scoring import CaseScore, score_case                            # noqa: F401
from bench.evaluators.marketing import marketing_checks, kpi_values                  # noqa: F401
