"""Tests for simulator/health_report.py.

These tests build real `AnalysisResult` objects via
`simulator.analyzer` (using real `Circuit`s and, where AI behavior is
exercised, `analyzer.MockAIProvider` -- never a real network call) and
verify that `HealthReport` faithfully reshapes them without
duplicating or altering any analyzer-owned value.
"""

from __future__ import annotations

import json
import math

import pytest

from simulator.analyzer import (
    AIConfig,
    AnalysisResult,
    CircuitAnalyzer,
    HealthStatus,
    MockAIProvider,
    Recommendation,
    analyze_circuit,
)
from simulator.circuit import Circuit
from simulator.health_report import (
    DashboardSummary,
    HealthReport,
    HealthReportError,
    RecommendationView,
    build_health_report,
)


# ==========================================================================
# Fixtures / helpers
# ==========================================================================
def _clean_circuit() -> Circuit:
    """A small, fully-valid, fully-utilized Bell-pair circuit."""
    circuit = Circuit(2)
    circuit.h(0)
    circuit.cnot(0, 1)
    return circuit


def _messy_circuit() -> Circuit:
    """A circuit with an unused qubit, to trigger warnings/issues."""
    circuit = Circuit(3)
    circuit.h(0)
    circuit.cnot(0, 1)
    # qubit 2 is intentionally never touched -> UNUSED_QUBIT warning
    return circuit


@pytest.fixture
def clean_result() -> AnalysisResult:
    return analyze_circuit(_clean_circuit())


@pytest.fixture
def messy_result() -> AnalysisResult:
    return analyze_circuit(_messy_circuit())


@pytest.fixture
def ai_result() -> AnalysisResult:
    provider = MockAIProvider(
        response=json.dumps(
            {
                "summary": "AI-enriched summary of the circuit.",
                "strengths": ["AI-noted strength."],
                "issues": [],
                "recommendations": ["AI-suggested optimization."],
                "performance_observations": [],
            }
        )
    )
    analyzer = CircuitAnalyzer(AIConfig(enabled=True, provider="mock"), provider=provider)
    return analyzer.analyze_circuit(_clean_circuit(), use_ai=True)


# ==========================================================================
# 1-2. Creating a report / score & status preservation
# ==========================================================================
def test_from_analysis_creates_report(clean_result: AnalysisResult) -> None:
    report = HealthReport.from_analysis(clean_result)
    assert isinstance(report, HealthReport)


def test_score_and_status_preserved(clean_result: AnalysisResult) -> None:
    report = HealthReport.from_analysis(clean_result)
    assert report.score == clean_result.overall_score
    assert report.status == clean_result.health_status
    assert report.status in {s.value for s in HealthStatus}


# ==========================================================================
# 3. Summary preservation
# ==========================================================================
def test_summary_preserved(clean_result: AnalysisResult) -> None:
    report = HealthReport.from_analysis(clean_result)
    assert report.summary == clean_result.summary


# ==========================================================================
# 4-7. Strengths / issues / warnings / optimization suggestions
# ==========================================================================
def test_strengths_preserved(clean_result: AnalysisResult) -> None:
    report = HealthReport.from_analysis(clean_result)
    assert report.strengths == tuple(clean_result.strengths)


def test_issues_preserved(messy_result: AnalysisResult) -> None:
    report = HealthReport.from_analysis(messy_result)
    assert report.issues == tuple(messy_result.issues)


def test_warnings_preserved(messy_result: AnalysisResult) -> None:
    report = HealthReport.from_analysis(messy_result)
    assert report.warnings == tuple(messy_result.warnings)
    # The unused-qubit circuit should actually surface a warning,
    # otherwise this test isn't exercising anything meaningful.
    assert len(report.warnings) >= 1


def test_optimization_suggestions_preserved(clean_result: AnalysisResult) -> None:
    report = HealthReport.from_analysis(clean_result)
    assert report.optimization_suggestions == tuple(clean_result.optimization_suggestions)


# ==========================================================================
# 8. Performance observations preservation
# ==========================================================================
def test_performance_observations_preserved() -> None:
    circuit = _clean_circuit()
    from simulator import metrics as metrics_mod

    circuit_metrics = metrics_mod.compute_circuit_metrics(circuit)
    execution_metrics = metrics_mod.ExecutionMetrics(
        execution_time=0.01,
        gates_executed=circuit_metrics.gate_count,
        steps_executed=circuit_metrics.gate_count,
        gates_per_second=200.0,
        peak_memory=1024,
        average_time_per_gate=0.005,
        average_time_per_step=0.005,
        success=True,
    )
    result = CircuitAnalyzer(AIConfig()).analyze_circuit(
        circuit, execution_metrics=execution_metrics, use_ai=False
    )
    report = HealthReport.from_analysis(result)
    assert report.performance_observations == tuple(result.performance_observations)
    assert len(report.performance_observations) >= 1


# ==========================================================================
# 9-10. Gate analysis / complexity analysis preservation
# ==========================================================================
def test_gate_analysis_preserved(clean_result: AnalysisResult) -> None:
    report = HealthReport.from_analysis(clean_result)
    assert report.gate_analysis == clean_result.gate_analysis


def test_complexity_analysis_preserved(clean_result: AnalysisResult) -> None:
    report = HealthReport.from_analysis(clean_result)
    assert report.complexity_analysis == clean_result.complexity_analysis


# ==========================================================================
# 11. Recommendations preservation
# ==========================================================================
def test_recommendations_preserved(messy_result: AnalysisResult) -> None:
    report = HealthReport.from_analysis(messy_result)
    assert len(report.recommendations) == len(messy_result.recommendations)
    for view, original in zip(report.recommendations, messy_result.recommendations):
        assert isinstance(view, RecommendationView)
        assert view.category == original.category
        assert view.severity == original.severity
        assert view.title == original.title
        assert view.description == original.description
        assert view.reason == original.reason
        assert view.suggested_action == original.suggested_action


# ==========================================================================
# 12-14. AI metadata / no-AI / AI-generated reports
# ==========================================================================
def test_no_ai_report(clean_result: AnalysisResult) -> None:
    report = HealthReport.from_analysis(clean_result)
    assert report.ai_generated is False
    assert report.provider is None
    assert report.model is None
    assert report.dashboard_summary.ai_used is False


def test_ai_generated_report(ai_result: AnalysisResult) -> None:
    assert ai_result.ai_generated is True  # sanity check on the fixture itself
    report = HealthReport.from_analysis(ai_result)
    assert report.ai_generated is True
    assert report.provider == "mock"
    assert report.model is not None
    assert report.dashboard_summary.ai_used is True
    assert report.summary == ai_result.summary


def test_ai_metadata_preserved(ai_result: AnalysisResult) -> None:
    report = HealthReport.from_analysis(ai_result)
    assert report.provider == ai_result.provider
    assert report.model == ai_result.model


# ==========================================================================
# 15. Empty optional collections
# ==========================================================================
def test_empty_optional_collections_do_not_crash() -> None:
    result = AnalysisResult(
        overall_score=100.0,
        health_status=HealthStatus.EXCELLENT.value,
        summary="Nothing to report.",
        strengths=(),
        issues=(),
        warnings=(),
        optimization_suggestions=(),
        performance_observations=(),
        gate_analysis={},
        complexity_analysis={},
        recommendations=(),
        ai_generated=False,
        provider=None,
        model=None,
        timestamp="2024-01-01T00:00:00+00:00",
    )
    report = HealthReport.from_analysis(result)
    assert report.strengths == ()
    assert report.issues == ()
    assert report.warnings == ()
    assert report.optimization_suggestions == ()
    assert report.performance_observations == ()
    assert report.recommendations == ()
    assert report.gate_analysis == {}
    assert report.complexity_analysis == {}

    data = report.to_dict()
    assert data["sections"]["strengths"] == []
    assert data["sections"]["issues"] == []
    assert data["sections"]["warnings"] == []
    assert data["sections"]["recommendations"] == []
    assert data["dashboard_summary"]["issue_count"] == 0
    assert data["dashboard_summary"]["has_optimization_opportunities"] is False


# ==========================================================================
# 16-17. to_dict() / to_json()
# ==========================================================================
def test_to_dict_structure(clean_result: AnalysisResult) -> None:
    report = HealthReport.from_analysis(clean_result)
    data = report.to_dict()

    assert data["title"] == "QuantumSim Circuit Health Report"
    assert data["schema_version"] == "1.0"
    assert "generated_at" in data
    assert "dashboard_summary" in data

    sections = data["sections"]
    for key in (
        "health_overview",
        "strengths",
        "issues",
        "warnings",
        "optimization",
        "performance",
        "gate_analysis",
        "complexity_analysis",
        "recommendations",
        "ai_analysis",
    ):
        assert key in sections

    assert sections["health_overview"]["score"] == clean_result.overall_score
    assert sections["health_overview"]["status"] == clean_result.health_status
    assert sections["ai_analysis"]["used"] == clean_result.ai_generated


def test_to_json_produces_valid_json(clean_result: AnalysisResult) -> None:
    report = HealthReport.from_analysis(clean_result)
    json_str = report.to_json()
    assert isinstance(json_str, str)
    parsed = json.loads(json_str)
    assert parsed["title"] == report.title


# ==========================================================================
# 18. JSON round-trip
# ==========================================================================
def test_json_round_trip(messy_result: AnalysisResult) -> None:
    report = HealthReport.from_analysis(messy_result)
    round_tripped = json.loads(report.to_json())
    assert round_tripped == report.to_dict()


# ==========================================================================
# 19. NumPy-safe serialization
# ==========================================================================
def test_numpy_safe_serialization() -> None:
    import numpy as np

    result = AnalysisResult(
        overall_score=87.5,
        health_status=HealthStatus.GOOD.value,
        summary="Contains NumPy-derived values.",
        strengths=("Strength one.",),
        issues=(),
        warnings=(),
        optimization_suggestions=(),
        performance_observations=(),
        gate_analysis={
            "gate_count": np.int64(4),
            "utilization_percentage": np.float64(66.66),
            "gate_counts": {"H": np.int32(2)},
        },
        complexity_analysis={"total_score": np.float64(12.3), "weights": {"depth": np.float64(0.5)}},
        recommendations=(),
        ai_generated=False,
        provider=None,
        model=None,
        timestamp="2024-01-01T00:00:00+00:00",
    )
    report = HealthReport.from_analysis(result)
    # Must not raise -- json.dumps would TypeError on raw NumPy scalars.
    json_str = report.to_json()
    parsed = json.loads(json_str)
    assert parsed["sections"]["gate_analysis"]["gate_count"] == 4
    assert math.isclose(
        parsed["sections"]["gate_analysis"]["utilization_percentage"], 66.66
    )
    assert parsed["sections"]["complexity_analysis"]["total_score"] == 12.3


# ==========================================================================
# 20-21. Invalid score / invalid status handling
# ==========================================================================
@pytest.mark.parametrize("bad_score", [-5.0, 150.0, float("nan")])
def test_invalid_score_raises(bad_score: float) -> None:
    result = AnalysisResult(
        overall_score=bad_score,
        health_status=HealthStatus.GOOD.value,
        summary="Bad score.",
        strengths=(),
        issues=(),
        warnings=(),
        optimization_suggestions=(),
        performance_observations=(),
        gate_analysis={},
        complexity_analysis={},
        recommendations=(),
        ai_generated=False,
        provider=None,
        model=None,
        timestamp="2024-01-01T00:00:00+00:00",
    )
    with pytest.raises(HealthReportError):
        HealthReport.from_analysis(result)


def test_invalid_status_raises() -> None:
    result = AnalysisResult(
        overall_score=50.0,
        health_status="Totally Fine",  # not a real HealthStatus value
        summary="Bad status.",
        strengths=(),
        issues=(),
        warnings=(),
        optimization_suggestions=(),
        performance_observations=(),
        gate_analysis={},
        complexity_analysis={},
        recommendations=(),
        ai_generated=False,
        provider=None,
        model=None,
        timestamp="2024-01-01T00:00:00+00:00",
    )
    with pytest.raises(HealthReportError):
        HealthReport.from_analysis(result)


def test_from_analysis_rejects_non_analysis_result() -> None:
    with pytest.raises(HealthReportError):
        HealthReport.from_analysis({"not": "an AnalysisResult"})  # type: ignore[arg-type]


# ==========================================================================
# 22. Deterministic output structure
# ==========================================================================
def test_deterministic_output_structure(clean_result: AnalysisResult) -> None:
    report_a = HealthReport.from_analysis(clean_result)
    report_b = HealthReport.from_analysis(clean_result)
    dict_a = report_a.to_dict()
    dict_b = report_b.to_dict()
    # generated_at is a wall-clock timestamp and may legitimately
    # differ by a second; everything else must be identical.
    dict_a.pop("generated_at")
    dict_b.pop("generated_at")
    assert dict_a == dict_b


def test_report_is_immutable(clean_result: AnalysisResult) -> None:
    import dataclasses

    report = HealthReport.from_analysis(clean_result)
    with pytest.raises(dataclasses.FrozenInstanceError):
        report.score = 0.0  # type: ignore[misc]


# ==========================================================================
# Extra: dashboard summary correctness & convenience wrapper
# ==========================================================================
def test_dashboard_summary_counts(messy_result: AnalysisResult) -> None:
    report = HealthReport.from_analysis(messy_result)
    summary = report.dashboard_summary
    assert isinstance(summary, DashboardSummary)
    assert summary.issue_count == len(report.issues)
    assert summary.warning_count == len(report.warnings)
    assert summary.recommendation_count == len(report.recommendations)
    assert summary.strength_count == len(report.strengths)
    assert summary.optimization_suggestion_count == len(report.optimization_suggestions)
    assert summary.score == report.score
    assert summary.status == report.status


def test_build_health_report_convenience_wrapper(clean_result: AnalysisResult) -> None:
    report = build_health_report(clean_result)
    assert isinstance(report, HealthReport)
    assert report.score == clean_result.overall_score


def test_custom_title(clean_result: AnalysisResult) -> None:
    report = HealthReport.from_analysis(clean_result, title="My Custom Report")
    assert report.title == "My Custom Report"
    assert report.to_dict()["title"] == "My Custom Report"


def test_optimization_gate_analysis_details_present_when_optimizer_ran() -> None:
    from simulator.optimizer import CircuitOptimizer

    circuit = _clean_circuit()
    optimization_result = CircuitOptimizer().optimize(circuit)
    result = CircuitAnalyzer(AIConfig()).analyze_circuit(
        circuit, optimization_result=optimization_result, use_ai=False
    )
    report = HealthReport.from_analysis(result)
    data = report.to_dict()
    assert "optimization" in data["sections"]["gate_analysis"]
    assert data["sections"]["optimization"]["details"] is not None
