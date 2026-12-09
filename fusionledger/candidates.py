"""Candidate-oriented entry point for reflective-area reports.

This module re-exports the canonical implementation in
:mod:`fusionledger.reflection` so callers can import the candidate
inference API under the ``candidates`` name.
"""
from .reflection import *  # noqa: F401,F403
from .reflection import (  # noqa: F401
    BatchInference,
    Candidate,
    CandidateVerdict,
    ReflectionRange,
    ReflectionReport,
    ReportJudgment,
    aggregate_batches,
    evaluate_report,
    infer_batch,
    infer_report,
    run_batches,
    split_report,
)
