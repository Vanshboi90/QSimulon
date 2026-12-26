"""simulator/health_report.py — Circuit Health Report presentation layer.

This module is QuantumSim's REPORTING/PRESENTATION layer over
`simulator.analyzer`. It does not compute a health score, does not
run validation/metrics/optimization, and does not talk to an AI
provider -- it *consumes* an already-built `analyzer.AnalysisResult`
(the sole source of truth for every number and finding) and reshapes
it into a clean, stable, frontend-friendly `HealthReport`.

Architecture
------------
::

    Circuit -> Validator -> Metrics -> Optimizer -> Analyzer
        -> AnalysisResult -> HealthReport -> to_dict()/to_json()
        -> Flask API -> React frontend

`HealthReport` never recomputes a score, re-validates a circuit, or
re-derives an optimization statistic. Every field is copied verbatim
(or lightly reshaped for display) from the `AnalysisResult` it was
built from -- see `HealthReport.from_analysis`.

Sections
--------
`HealthReport.to_dict()` groups data into named, React-friendly
sections (`health_overview`, `strengths`, `issues`, `warnings`,
`optimization`, `performance`, `gate_analysis`, `complexity_analysis`,
`recommendations`, `ai_analysis`) plus a compact `dashboard_summary`
section for widgets/cards that only need headline numbers.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

from simulator.analyzer import AnalysisResult, HealthStatus, _json_safe

#: Schema version stamped onto every `HealthReport.to_dict()` payload,
#: independent of `analyzer.SCHEMA_VERSION` -- this is the *report's*
#: shape, not the underlying analysis's shape.
REPORT_SCHEMA_VERSION = "1.0"

#: Default title used for every report unless overridden.
DEFAULT_REPORT_TITLE = "QuantumSim Circuit Health Report"

#: The set of valid `HealthStatus` string values, used for validation
#: without re-implementing any status-derivation logic (that logic
#: lives solely in `analyzer._compute_health_score`).
_VALID_STATUSES = {status.value for status in HealthStatus}


# ==========================================================================
# Exceptions
# ==========================================================================
class HealthReportError(Exception):
    """Raised when a `HealthReport` cannot be built or validated.

    Reserved for genuine structural problems with the supplied
    `AnalysisResult` (e.g. a score outside ``[0, 100]`` or an
    unrecognized status) -- never raised for merely empty/optional
    collections, which are always valid.
    """


# ==========================================================================
# Small, presentation-only data models
# ==========================================================================
@dataclass(frozen=True)
class RecommendationView:
    """Frontend-friendly, flattened view of `analyzer.Recommendation`.

    Identical in content to `analyzer.Recommendation` -- this exists
    only so the report layer has its own stable, documented shape that
    does not break if `analyzer.Recommendation` gains internal fields.
    """

    category: str
    severity: str
    title: str
    description: str
    reason: str
    suggested_action: str

    def to_dict(self) -> dict[str, Any]:
        """Serializes this recommendation view to a JSON-safe dict."""
        return dataclasses.asdict(self)


@dataclass(frozen=True)
class DashboardSummary:
    """Compact, headline-numbers-only summary for dashboard widgets.

    Every value here is derived by counting/reading fields already
    present on the `AnalysisResult` -- nothing is invented.
    """

    score: float
    status: str
    issue_count: int
    warning_count: int
    recommendation_count: int
    strength_count: int
    optimization_suggestion_count: int
    ai_used: bool
    has_optimization_opportunities: bool

    def to_dict(self) -> dict[str, Any]:
        """Serializes this summary to a JSON-safe dict."""
        return dataclasses.asdict(self)


# ==========================================================================
# HealthReport
# ==========================================================================
@dataclass(frozen=True)
class HealthReport:
    """Immutable, JSON-serializable, frontend-friendly circuit health report.

    A `HealthReport` is a *reshaping* of an `analyzer.AnalysisResult`.
    It never duplicates the health-scoring, validation, optimization,
    or AI logic that produced that result -- see `from_analysis`.

    Attributes:
        title: Human-readable report title.
        schema_version: Version of *this report's* JSON shape (see
            `REPORT_SCHEMA_VERSION`), independent of
            `analyzer.SCHEMA_VERSION`.
        score: Overall health score, ``0.0``-``100.0`` inclusive.
            Copied verbatim from `AnalysisResult.overall_score`.
        status: One of `analyzer.HealthStatus`'s values. Copied
            verbatim from `AnalysisResult.health_status`.
        summary: Human-readable summary text (deterministic or
            AI-enriched, per `AnalysisResult.summary`).
        strengths: Deterministic/AI-merged strengths.
        issues: Deterministic/AI-merged issues.
        warnings: Deterministic warnings (validator-sourced).
        optimization_suggestions: Deterministic/AI-merged optimization
            suggestions.
        performance_observations: Execution/state-metric observations,
            empty if no execution/state metrics were supplied to the
            analyzer.
        gate_analysis: Structural gate/qubit-usage breakdown, and
            (when present) the optimizer's before/after statistics.
        complexity_analysis: Complexity score breakdown.
        recommendations: Structured, actionable recommendations.
        ai_generated: Whether AI enriched `summary`/findings.
        provider: AI provider name, if `ai_generated`.
        model: AI model name, if `ai_generated`.
        timestamp: ISO-8601 UTC timestamp of the underlying analysis.
        generated_at: ISO-8601 UTC timestamp of when *this report* was
            built (may differ from `timestamp` if the report is built
            from a cached/stored `AnalysisResult`).
    """

    title: str
    schema_version: str
    score: float
    status: str
    summary: str
    strengths: tuple[str, ...]
    issues: tuple[str, ...]
    warnings: tuple[str, ...]
    optimization_suggestions: tuple[str, ...]
    performance_observations: tuple[str, ...]
    gate_analysis: dict[str, Any]
    complexity_analysis: dict[str, Any]
    recommendations: tuple[RecommendationView, ...]
    ai_generated: bool
    provider: Optional[str]
    model: Optional[str]
    timestamp: str
    generated_at: str = field(default_factory=lambda: _utc_timestamp())

    # ----------------------------------------------------------------
    # Construction
    # ----------------------------------------------------------------
    @classmethod
    def from_analysis(
        cls,
        result: AnalysisResult,
        *,
        title: str = DEFAULT_REPORT_TITLE,
    ) -> "HealthReport":
        """Builds a `HealthReport` from an `analyzer.AnalysisResult`.

        This is a pure reshaping step: every field is read directly
        from `result` (or defaulted only when genuinely absent, e.g.
        an empty tuple for no issues). No score, status, validation
        result, or optimization statistic is recomputed.

        Args:
            result: The `AnalysisResult` produced by
                `analyzer.CircuitAnalyzer.analyze_circuit` (or
                `analyzer.analyze_circuit`).
            title: Optional report title override.

        Returns:
            A populated, validated `HealthReport`.

        Raises:
            HealthReportError: If `result` carries a score outside
                ``[0, 100]`` or an unrecognized status -- this would
                indicate a bug upstream in `analyzer.py`, not
                something this layer can fix.
        """
        if not isinstance(result, AnalysisResult):
            raise HealthReportError(
                f"HealthReport.from_analysis expects an analyzer.AnalysisResult, "
                f"got {type(result).__name__!r}."
            )

        recommendations = tuple(
            RecommendationView(
                category=rec.category,
                severity=rec.severity,
                title=rec.title,
                description=rec.description,
                reason=rec.reason,
                suggested_action=rec.suggested_action,
            )
            for rec in result.recommendations
        )

        report = cls(
            title=title,
            schema_version=REPORT_SCHEMA_VERSION,
            score=result.overall_score,
            status=result.health_status,
            summary=result.summary,
            strengths=tuple(result.strengths),
            issues=tuple(result.issues),
            warnings=tuple(result.warnings),
            optimization_suggestions=tuple(result.optimization_suggestions),
            performance_observations=tuple(result.performance_observations),
            gate_analysis=dict(result.gate_analysis or {}),
            complexity_analysis=dict(result.complexity_analysis or {}),
            recommendations=recommendations,
            ai_generated=result.ai_generated,
            provider=result.provider,
            model=result.model,
            timestamp=result.timestamp,
        )
        report._validate()
        return report

    # ----------------------------------------------------------------
    # Validation
    # ----------------------------------------------------------------
    def _validate(self) -> None:
        """Validates report-level invariants.

        Never re-validates the circuit itself (that is
        `validator.py`'s job) -- only checks that this presentation
        layer received a well-formed `AnalysisResult` to begin with.

        Raises:
            HealthReportError: On an out-of-range score or an
                unrecognized status value.
        """
        if not isinstance(self.score, (int, float)):
            raise HealthReportError(
                f"HealthReport.score must be numeric, got {type(self.score).__name__!r}."
            )
        if not (0.0 <= float(self.score) <= 100.0):
            raise HealthReportError(
                f"HealthReport.score must be between 0 and 100, got {self.score!r}."
            )
        if self.status not in _VALID_STATUSES:
            raise HealthReportError(
                f"HealthReport.status must be one of {sorted(_VALID_STATUSES)}, "
                f"got {self.status!r}."
            )

    # ----------------------------------------------------------------
    # Dashboard-oriented summary
    # ----------------------------------------------------------------
    @property
    def dashboard_summary(self) -> DashboardSummary:
        """Compact summary suitable for a dashboard widget/card.

        Every value is derived by reading/counting fields already on
        this report -- nothing here is invented or re-scored.
        """
        return DashboardSummary(
            score=self.score,
            status=self.status,
            issue_count=len(self.issues),
            warning_count=len(self.warnings),
            recommendation_count=len(self.recommendations),
            strength_count=len(self.strengths),
            optimization_suggestion_count=len(self.optimization_suggestions),
            ai_used=self.ai_generated,
            has_optimization_opportunities=bool(self.optimization_suggestions)
            or ("optimization" in self.gate_analysis),
        )

    # ----------------------------------------------------------------
    # Serialization
    # ----------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        """Serializes this report into a stable, React-friendly schema.

        The top level is organized into named sections so a frontend
        can render each independently::

            {
                "title": ...,
                "schema_version": ...,
                "generated_at": ...,
                "dashboard_summary": {...},
                "sections": {
                    "health_overview": {...},
                    "strengths": [...],
                    "issues": [...],
                    "warnings": [...],
                    "optimization": {...},
                    "performance": [...],
                    "gate_analysis": {...},
                    "complexity_analysis": {...},
                    "recommendations": [...],
                    "ai_analysis": {...},
                },
            }

        Returns:
            A JSON-safe dict (NumPy scalars/arrays are converted to
            plain Python values via `analyzer._json_safe`, matching
            the same guarantee `AnalysisResult.to_dict` makes).
        """
        return {
            "title": self.title,
            "schema_version": self.schema_version,
            "generated_at": self.generated_at,
            "analysis_timestamp": self.timestamp,
            "dashboard_summary": self.dashboard_summary.to_dict(),
            "sections": {
                "health_overview": {
                    "score": _json_safe(self.score),
                    "status": self.status,
                    "summary": self.summary,
                },
                "strengths": list(self.strengths),
                "issues": list(self.issues),
                "warnings": list(self.warnings),
                "optimization": {
                    "suggestions": list(self.optimization_suggestions),
                    "details": _json_safe(self.gate_analysis.get("optimization")),
                },
                "performance": list(self.performance_observations),
                "gate_analysis": _json_safe(self.gate_analysis),
                "complexity_analysis": _json_safe(self.complexity_analysis),
                "recommendations": [rec.to_dict() for rec in self.recommendations],
                "ai_analysis": {
                    "used": self.ai_generated,
                    "provider": self.provider,
                    "model": self.model,
                },
            },
        }

    def to_json(self, *, indent: Optional[int] = 2) -> str:
        """Serializes this report to a JSON string. See `to_dict`.

        Args:
            indent: Passed through to `json.dumps`. ``None`` produces
                a compact, single-line payload.

        Returns:
            A JSON string safe to hand to a Flask response body.
        """
        return json.dumps(self.to_dict(), indent=indent)


# ==========================================================================
# Module-level helpers
# ==========================================================================
def _utc_timestamp() -> str:
    """Returns the current UTC time as an ISO-8601 string (second precision).

    Mirrors `analyzer._utc_timestamp` exactly, duplicated locally (a
    single trivial datetime formatting call) so this module does not
    need to reach into `analyzer`'s private helpers for anything other
    than `_json_safe`.
    """
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def build_health_report(result: AnalysisResult, *, title: str = DEFAULT_REPORT_TITLE) -> HealthReport:
    """Module-level convenience wrapper around `HealthReport.from_analysis`.

    Args:
        result: The `AnalysisResult` to convert.
        title: Optional report title override.

    Returns:
        A populated `HealthReport`.
    """
    return HealthReport.from_analysis(result, title=title)
