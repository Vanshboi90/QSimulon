"""ai/analyzer.py — AI-assisted circuit analysis layer for QuantumSim.

This module is QuantumSim's AI-ASSISTED ANALYSIS layer. It does not
simulate circuits, implement gates, or perform statevector math -- it
*consumes* the outputs of the modules that already do that
(`simulator.validator`, `simulator.metrics`, `simulator.optimizer`) and
turns them into a structured, human-readable health report.

Architecture
------------
Deterministic-first, AI-assisted hybrid::

    validator.validate_circuit()  -> ValidationReport   (source of truth)
    metrics.compute_circuit_metrics() -> CircuitMetrics  (source of truth)
    metrics.compute_complexity_score() -> ComplexityScore (source of truth)
    optimizer.CircuitOptimizer().optimize()  -> OptimizationResult (optional,
                                                  only used if the caller
                                                  actually ran it)
            |
            v
    _compute_health_score()   -- deterministic 0-100 score + status
    _rule_based_findings()    -- deterministic strengths/issues/recs
            |
            v
    (optional) AIProvider.analyze() -- natural-language summary/explanations,
                                        strictly constrained to the facts
                                        above (see build_analysis_prompt)
            |
            v
    AnalysisResult  -- stable, JSON-serializable, frontend-ready

The deterministic rule-based analysis is always computed and is always
the source of truth for every number in the result. AI involvement is
optional, additive, and validated before use: if no provider is
configured, if the provider is unavailable, or if its response is
malformed, `CircuitAnalyzer.analyze_circuit` silently falls back to the
rule-based result with `AnalysisResult.ai_generated = False`. The AI is
never allowed to invent or override a metric, a validation result, or
an optimization claim -- see `build_analysis_prompt` and
`_parse_ai_response`.

Health-score methodology
-------------------------
See `_compute_health_score` for the fully documented, deterministic
formula. It is explicitly branded "QuantumSim Circuit Health Score" (see
`AnalysisResult.to_dict`) rather than presented as a standardized
scientific quantum-computing metric, mirroring the same disclaimer
`metrics.compute_complexity_score` makes about `ComplexityScore`.

Hallucination control
----------------------
`build_analysis_prompt` sends the AI provider only a small, structured
JSON payload of facts already computed by validator.py / metrics.py /
optimizer.py, plus an explicit instruction set forbidding invented
gates, values, or validation results and requiring "Not available" for
anything not present in the data. `_parse_ai_response` then validates
the returned JSON's shape (required keys, string/list types, bounded
list sizes) before any of it is merged into the final `AnalysisResult`;
a malformed or missing response simply leaves the deterministic
rule-based findings untouched.

Integration with the rest of QuantumSim
-----------------------------------------
- `circuit.py`: `analyze_circuit()` accepts any object exposing
  `.operations` and `.num_qubits` (i.e. `simulator.circuit.Circuit`),
  matching the duck-typed input accepted by `metrics.py`.
- `validator.py`: this module calls `validate_circuit()` (or accepts a
  pre-computed `ValidationReport`) and treats it as the sole source of
  truth for correctness; it never re-implements a validation rule.
- `metrics.py`: this module calls `compute_circuit_metrics()` and
  `compute_complexity_score()` (or accepts pre-computed results) for
  every structural number in the report; it never recomputes a metric
  by hand.
- `optimizer.py`: only used, and only described in the report, if the
  caller actually ran a `CircuitOptimizer` and passed in the resulting
  `OptimizationResult`. This module never runs the optimizer itself
  and never claims an optimization happened otherwise.
- `simulator.py`: execution metrics (`ExecutionMetrics`) and state
  metrics (`StateMetrics` / `ProbabilityMetrics`) from a simulation run
  may optionally be passed in to enrich performance/state observations.

This module intentionally contains no Flask routes and no React/JS --
see `AnalysisResult.to_dict` for the stable JSON schema a Flask layer
can wrap directly.
"""

from __future__ import annotations

import abc
import dataclasses
import json
import logging
import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Mapping, Optional

import numpy as np

from simulator import metrics as metrics_mod
from simulator import optimizer as optimizer_mod
from simulator import validator as validator_mod

logger = logging.getLogger(__name__)

#: Schema version stamped onto every `AnalysisResult.to_dict()` payload,
#: so a frontend/consumer can detect a breaking shape change.
SCHEMA_VERSION = "1.0"


# ==========================================================================
# Exceptions
# ==========================================================================
class AnalyzerError(Exception):
    """Base class for every error raised by `ai.analyzer`."""


class AIProviderError(AnalyzerError):
    """Raised when an `AIProvider` is unavailable, misconfigured, or fails.

    Always caught internally by `CircuitAnalyzer.analyze_circuit`, which
    falls back to the deterministic rule-based analysis -- this is only
    raised by individual `AIProvider.analyze()` implementations (and is
    useful to catch directly if a caller invokes a provider manually).
    """


class AIAnalysisError(AnalyzerError):
    """Raised when AI-assisted analysis cannot be completed at all.

    Reserved for callers that explicitly require an AI-generated result
    (`analyze_circuit(..., require_ai=True)`) and want a hard failure
    instead of a silent deterministic fallback.
    """


class InvalidAnalysisInputError(AnalyzerError):
    """Raised when `analyze_circuit()` is given invalid or unusable input."""


# ==========================================================================
# Enums
# ==========================================================================
class HealthStatus(str, Enum):
    """Circuit health categories, from best to worst."""

    EXCELLENT = "Excellent"
    GOOD = "Good"
    MODERATE = "Moderate"
    NEEDS_IMPROVEMENT = "Needs Improvement"
    CRITICAL = "Critical"


class Severity(str, Enum):
    """Severity levels for a `Recommendation`.

    Kept deterministic for every rule-based finding: the same input
    circuit always produces the same severities, run to run.
    """

    INFO = "INFO"
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class RecommendationCategory(str, Enum):
    """Categories a `Recommendation` can belong to."""

    VALIDATION = "Validation"
    OPTIMIZATION = "Optimization"
    PERFORMANCE = "Performance"
    COMPLEXITY = "Complexity"
    QUBIT_USAGE = "Qubit Usage"
    GATE_USAGE = "Gate Usage"
    STATE_ANALYSIS = "State Analysis"


# ==========================================================================
# JSON helpers
# ==========================================================================
def _json_safe(value: Any) -> Any:
    """Recursively converts NumPy scalars/arrays into plain Python values.

    Applied to every field before it reaches `AnalysisResult.to_dict`,
    so the result is always safe to pass to `json.dumps` and to a
    React/Flask frontend, regardless of whether the upstream
    `metrics`/`optimizer` dataclasses happened to carry NumPy types.
    """
    if isinstance(value, Mapping):
        return {key: _json_safe(val) for key, val in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(val) for val in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Enum):
        return value.value
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _json_safe(dataclasses.asdict(value))
    return value


def _utc_timestamp() -> str:
    """Returns the current UTC time as an ISO-8601 string (second precision)."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ==========================================================================
# AI provider configuration
# ==========================================================================
#: Environment variable QuantumSim reads a provider's API key from, when
#: `AIConfig.api_key` is not set explicitly. Never logged or printed.
_PROVIDER_ENV_VARS: dict[str, str] = {
    "openai": "OPENAI_API_KEY",
    "gemini": "GEMINI_API_KEY",
}

#: Safe, reasonable default model per provider, used when
#: `AIConfig.model` is left unset.
_DEFAULT_MODELS: dict[str, str] = {
    "openai": "gpt-4o-mini",
    "gemini": "gemini-1.5-flash",
}


@dataclass
class AIConfig:
    """Configuration for optional AI-assisted analysis.

    Safe defaults: `provider="none"` and `enabled=False`, so importing
    or instantiating this module never requires an AI package or an API
    key. Analysis works fully (via the deterministic rule-based path)
    with the default configuration.

    Attributes:
        provider: One of ``"none"``, ``"openai"``, ``"gemini"``, or
            ``"mock"`` (the last for tests). Unknown values raise
            `AIProviderError` only when a provider is actually
            requested, not at config-construction time.
        model: Model name to request. Falls back to a per-provider
            default (see `resolve_model`) when ``None``.
        temperature: Sampling temperature passed to the provider.
        max_tokens: Maximum tokens requested from the provider.
        timeout: Request timeout, in seconds.
        enabled: Master on/off switch. When ``False``, AI analysis is
            never attempted regardless of `provider`.
        api_key: Explicit API key. When ``None``, the key is read from
            the provider's environment variable (see
            `_PROVIDER_ENV_VARS`) at call time -- never at import time,
            and never logged.
    """

    provider: str = "none"
    model: Optional[str] = None
    temperature: float = 0.2
    max_tokens: int = 800
    timeout: float = 30.0
    enabled: bool = False
    api_key: Optional[str] = None

    def resolve_model(self) -> str:
        """Returns `model`, or the provider's default if unset."""
        return self.model or _DEFAULT_MODELS.get(self.provider, "default")

    def resolve_api_key(self) -> Optional[str]:
        """Returns the configured API key, or reads it from the environment.

        Never logs or prints the resolved value.
        """
        if self.api_key:
            return self.api_key
        env_var = _PROVIDER_ENV_VARS.get(self.provider)
        if not env_var:
            return None
        return os.environ.get(env_var)


# ==========================================================================
# AI provider abstraction
# ==========================================================================
class AIProvider(abc.ABC):
    """Abstraction every AI backend implements.

    Keeping this interface to a single method is what lets
    `CircuitAnalyzer` stay provider-independent: swapping OpenAI for
    Gemini (or a future provider) never touches the analysis logic,
    only which `AIProvider` is constructed.
    """

    #: Short, stable identifier surfaced on `AnalysisResult.provider`.
    name: str = "base"

    @abc.abstractmethod
    def analyze(self, prompt: str) -> str:
        """Sends `prompt` to the backend and returns its raw text response.

        Implementations must raise `AIProviderError` (not a
        provider-specific exception) on any failure -- missing package,
        missing/invalid credentials, network error, timeout, or a
        non-2xx response -- so `CircuitAnalyzer` can catch one exception
        type and fall back to deterministic analysis.

        Args:
            prompt: The fully-built analysis prompt (see
                `build_analysis_prompt`).

        Returns:
            The provider's raw text response. May or may not be valid
            JSON; validated separately by `_parse_ai_response`.

        Raises:
            AIProviderError: On any failure to obtain a response.
        """
        raise NotImplementedError


class OpenAIProvider(AIProvider):
    """`AIProvider` backed by the OpenAI Chat Completions API.

    The ``openai`` package is imported lazily, inside `analyze`, so that
    importing `ai.analyzer` -- or constructing an `OpenAIProvider` that
    is never called -- never requires the package to be installed.
    """

    name = "openai"

    def __init__(self, config: AIConfig) -> None:
        self._config = config

    def analyze(self, prompt: str) -> str:
        try:
            import openai  # noqa: PLC0415 -- intentionally lazy
        except ImportError as exc:
            raise AIProviderError(
                "The 'openai' package is not installed. Install it with "
                "'pip install openai' to use AIConfig(provider=\"openai\"), "
                "or choose a different provider."
            ) from exc

        api_key = self._config.resolve_api_key()
        if not api_key:
            raise AIProviderError(
                "No OpenAI API key configured. Set the OPENAI_API_KEY "
                "environment variable, or pass AIConfig(api_key=...)."
            )

        try:
            client = openai.OpenAI(api_key=api_key, timeout=self._config.timeout)
            response = client.chat.completions.create(
                model=self._config.resolve_model(),
                temperature=self._config.temperature,
                max_tokens=self._config.max_tokens,
                messages=[{"role": "user", "content": prompt}],
            )
            return response.choices[0].message.content or ""
        except AIProviderError:
            raise
        except Exception as exc:  # noqa: BLE001 -- normalize every provider failure
            logger.error("OpenAI provider request failed: %s", type(exc).__name__)
            raise AIProviderError(
                f"OpenAI request failed ({type(exc).__name__}). See logs for details."
            ) from exc


class GeminiProvider(AIProvider):
    """`AIProvider` backed by Google's Gemini API.

    The ``google-generativeai`` package is imported lazily, inside
    `analyze`, for the same reason as `OpenAIProvider`.
    """

    name = "gemini"

    def __init__(self, config: AIConfig) -> None:
        self._config = config

    def analyze(self, prompt: str) -> str:
        try:
            import google.generativeai as genai  # noqa: PLC0415 -- intentionally lazy
        except ImportError as exc:
            raise AIProviderError(
                "The 'google-generativeai' package is not installed. Install "
                "it with 'pip install google-generativeai' to use "
                "AIConfig(provider=\"gemini\"), or choose a different provider."
            ) from exc

        api_key = self._config.resolve_api_key()
        if not api_key:
            raise AIProviderError(
                "No Gemini API key configured. Set the GEMINI_API_KEY "
                "environment variable, or pass AIConfig(api_key=...)."
            )

        try:
            genai.configure(api_key=api_key)
            model = genai.GenerativeModel(self._config.resolve_model())
            response = model.generate_content(
                prompt,
                generation_config={
                    "temperature": self._config.temperature,
                    "max_output_tokens": self._config.max_tokens,
                },
            )
            return getattr(response, "text", "") or ""
        except AIProviderError:
            raise
        except Exception as exc:  # noqa: BLE001 -- normalize every provider failure
            logger.error("Gemini provider request failed: %s", type(exc).__name__)
            raise AIProviderError(
                f"Gemini request failed ({type(exc).__name__}). See logs for details."
            ) from exc


class MockAIProvider(AIProvider):
    """In-memory `AIProvider` for tests -- never makes a network call.

    Configure exactly one of `response`, `raise_exception`, or `empty`
    to simulate: a successful (well- or malformed-JSON) response, a
    provider-level failure, or an empty response, respectively.
    """

    name = "mock"

    def __init__(
        self,
        response: Optional[str] = None,
        *,
        raise_exception: Optional[BaseException] = None,
        empty: bool = False,
    ) -> None:
        self._response = response
        self._raise_exception = raise_exception
        self._empty = empty

    def analyze(self, prompt: str) -> str:
        if self._raise_exception is not None:
            raise self._raise_exception
        if self._empty:
            return ""
        if self._response is not None:
            return self._response
        return json.dumps(
            {
                "summary": "Mock AI summary of the supplied circuit facts.",
                "strengths": [],
                "issues": [],
                "recommendations": [],
                "performance_observations": [],
            }
        )


def _build_provider(config: AIConfig) -> Optional[AIProvider]:
    """Constructs the `AIProvider` named by `config`, or ``None`` if disabled.

    Raises:
        AIProviderError: If `config.provider` is enabled but unrecognized.
    """
    if not config.enabled or config.provider in (None, "none"):
        return None
    if config.provider == "openai":
        return OpenAIProvider(config)
    if config.provider == "gemini":
        return GeminiProvider(config)
    if config.provider == "mock":
        return MockAIProvider()
    raise AIProviderError(
        f"Unknown AI provider {config.provider!r}. Expected one of: "
        "'none', 'openai', 'gemini', 'mock'."
    )


# ==========================================================================
# Recommendation / AnalysisResult data model
# ==========================================================================
@dataclass(frozen=True)
class Recommendation:
    """A single structured, actionable recommendation.

    Attributes:
        category: One of `RecommendationCategory`'s values.
        severity: One of `Severity`'s values.
        title: Short, human-readable title.
        description: What was observed.
        reason: Why this was flagged (ties back to the deterministic
            source -- validator/metrics/optimizer -- or to the AI, for
            AI-sourced recommendations).
        suggested_action: A concrete next step.
    """

    category: str
    severity: str
    title: str
    description: str
    reason: str
    suggested_action: str

    def to_dict(self) -> dict[str, Any]:
        """Serializes this recommendation to a JSON-safe dict."""
        return dataclasses.asdict(self)


@dataclass(frozen=True)
class AnalysisResult:
    """Immutable, JSON-serializable result of `CircuitAnalyzer.analyze_circuit`.

    Every numeric/structural field here is ultimately sourced from
    `validator.py` / `metrics.py` / `optimizer.py` -- `ai_generated`
    tells the caller whether `summary` and the *textual* findings were
    additionally enriched by an AI provider (`provider`/`model` name
    which one), or are purely the deterministic rule-based analysis.
    """

    overall_score: float
    health_status: str
    summary: str
    strengths: tuple[str, ...]
    issues: tuple[str, ...]
    warnings: tuple[str, ...]
    optimization_suggestions: tuple[str, ...]
    performance_observations: tuple[str, ...]
    gate_analysis: dict[str, Any]
    complexity_analysis: dict[str, Any]
    recommendations: tuple[Recommendation, ...]
    ai_generated: bool
    provider: Optional[str]
    model: Optional[str]
    timestamp: str

    def to_dict(self) -> dict[str, Any]:
        """Serializes this result to the stable, frontend-facing schema.

        The schema's top level intentionally matches the project's
        "Frontend Compatibility" contract::

            {
                "health": {"score": ..., "status": ...},
                "summary": ...,
                "issues": [...],
                "warnings": [...],
                "recommendations": [...],
                "optimization": {...} | present only inside gate_analysis,
                ...
            }
        """
        return {
            "schema_version": SCHEMA_VERSION,
            "health": {
                "score": _json_safe(self.overall_score),
                "status": self.health_status,
                "label": "QuantumSim Circuit Health Score",
            },
            "summary": self.summary,
            "strengths": list(self.strengths),
            "issues": list(self.issues),
            "warnings": list(self.warnings),
            "optimization_suggestions": list(self.optimization_suggestions),
            "performance_observations": list(self.performance_observations),
            "gate_analysis": _json_safe(self.gate_analysis),
            "complexity_analysis": _json_safe(self.complexity_analysis),
            "recommendations": [rec.to_dict() for rec in self.recommendations],
            "ai_generated": self.ai_generated,
            "provider": self.provider,
            "model": self.model,
            "timestamp": self.timestamp,
        }

    def to_json(self, *, indent: Optional[int] = 2) -> str:
        """Serializes this result to a JSON string. See `to_dict`."""
        return json.dumps(self.to_dict(), indent=indent)


# ==========================================================================
# Deterministic health scoring
# ==========================================================================
#: Points subtracted per validation error, capped at `_MAX_ERROR_PENALTY`.
_ERROR_PENALTY_PER_ISSUE = 15.0
_MAX_ERROR_PENALTY = 60.0

#: Points subtracted per validation warning, capped at `_MAX_WARNING_PENALTY`.
_WARNING_PENALTY_PER_ISSUE = 5.0
_MAX_WARNING_PENALTY = 25.0

#: Points subtracted per unused qubit, capped at `_MAX_UNUSED_QUBIT_PENALTY`.
_UNUSED_QUBIT_PENALTY_PER_QUBIT = 2.0
_MAX_UNUSED_QUBIT_PENALTY = 10.0

#: Flat penalty applied when circuit_depth / gate_count exceeds this ratio,
#: which suggests the circuit has little to no parallelism.
_LOW_PARALLELISM_DEPTH_RATIO = 0.8
_LOW_PARALLELISM_PENALTY = 5.0

#: Points subtracted, proportional to the optimizer's reported gate
#: reduction percentage, when a *supplied* `OptimizationResult` shows
#: the circuit still had gates that could be removed.
_MAX_UNREALIZED_OPTIMIZATION_PENALTY = 10.0


def _compute_health_score(
    validation_report: validator_mod.ValidationReport,
    circuit_metrics: metrics_mod.CircuitMetrics,
    complexity_score: metrics_mod.ComplexityScore,
    optimization_result: Optional[optimizer_mod.OptimizationResult],
) -> tuple[float, HealthStatus, dict[str, float]]:
    """Computes the QuantumSim Circuit Health Score.

    This is a QuantumSim-specific, fully deterministic heuristic -- like
    `metrics.compute_complexity_score`, it makes no claim to be a
    scientifically standardized quantum-computing metric.

    Formula (starts at a perfect 100.0, then subtracts)::

        - up to 60 pts: 15 pts per validation ERROR
        - up to 25 pts:  5 pts per validation WARNING
        - up to 10 pts:  2 pts per unused qubit
        - flat 5 pts:    circuit_depth / gate_count >= 0.8
                         (little to no parallelism between operations)
        - up to 10 pts:  only if an `OptimizationResult` was supplied
                         and changed the circuit -- proportional to its
                         reported gate_reduction_percentage / 10

    The raw score is clamped to ``[0, 100]``. `complexity_score` is
    accepted for forward-compatibility and to keep this function's
    signature aligned with what a caller already has on hand, but does
    not currently affect the numeric score -- complexity is reported to
    the user separately (`AnalysisResult.complexity_analysis`) rather
    than folded into health, since a circuit can be complex *and*
    perfectly healthy (no errors, no warnings, fully utilized qubits).

    A circuit with at least one validation error is always reported as
    `HealthStatus.CRITICAL`, regardless of the numeric score, because an
    invalid circuit cannot be executed at all.

    Returns:
        A 3-tuple of ``(score, status, breakdown)`` where `breakdown`
        maps each penalty's name to the (negative) number of points it
        contributed, for transparency/debugging.
    """
    del complexity_score  # reserved for future weighting; see docstring

    breakdown: dict[str, float] = {}

    error_penalty = min(
        _MAX_ERROR_PENALTY, _ERROR_PENALTY_PER_ISSUE * len(validation_report.errors)
    )
    breakdown["validation_errors"] = -error_penalty

    warning_penalty = min(
        _MAX_WARNING_PENALTY, _WARNING_PENALTY_PER_ISSUE * len(validation_report.warnings)
    )
    breakdown["validation_warnings"] = -warning_penalty

    unused_penalty = min(
        _MAX_UNUSED_QUBIT_PENALTY,
        _UNUSED_QUBIT_PENALTY_PER_QUBIT * circuit_metrics.unused_qubits,
    )
    breakdown["unused_qubits"] = -unused_penalty

    parallelism_penalty = 0.0
    if circuit_metrics.gate_count > 0:
        depth_ratio = circuit_metrics.circuit_depth / circuit_metrics.gate_count
        if depth_ratio >= _LOW_PARALLELISM_DEPTH_RATIO:
            parallelism_penalty = _LOW_PARALLELISM_PENALTY
    breakdown["low_parallelism"] = -parallelism_penalty

    unrealized_optimization_penalty = 0.0
    if optimization_result is not None and optimization_result.changed:
        unrealized_optimization_penalty = min(
            _MAX_UNREALIZED_OPTIMIZATION_PENALTY,
            optimization_result.statistics.gate_reduction_percentage / 10.0,
        )
    breakdown["unrealized_optimization"] = -unrealized_optimization_penalty

    raw_score = 100.0 + sum(breakdown.values())
    score = max(0.0, min(100.0, raw_score))

    if validation_report.errors:
        status = HealthStatus.CRITICAL
    elif score >= 90:
        status = HealthStatus.EXCELLENT
    elif score >= 75:
        status = HealthStatus.GOOD
    elif score >= 55:
        status = HealthStatus.MODERATE
    elif score >= 35:
        status = HealthStatus.NEEDS_IMPROVEMENT
    else:
        status = HealthStatus.CRITICAL

    return round(score, 2), status, breakdown


# ==========================================================================
# Deterministic rule-based analysis (section 11 of the design spec)
# ==========================================================================
def _category_for_warning(code: validator_mod.ValidationCode) -> str:
    """Maps a `ValidationCode` warning to a `RecommendationCategory`."""
    mapping = {
        validator_mod.ValidationCode.UNUSED_QUBIT: RecommendationCategory.QUBIT_USAGE.value,
        validator_mod.ValidationCode.IDENTITY_OPERATION: RecommendationCategory.GATE_USAGE.value,
        validator_mod.ValidationCode.NEGLIGIBLE_ROTATION: RecommendationCategory.GATE_USAGE.value,
        validator_mod.ValidationCode.DUPLICATE_CONSECUTIVE_GATE: RecommendationCategory.OPTIMIZATION.value,
        validator_mod.ValidationCode.EMPTY_CIRCUIT: RecommendationCategory.VALIDATION.value,
    }
    return mapping.get(code, RecommendationCategory.VALIDATION.value)


def _rule_based_findings(
    validation_report: validator_mod.ValidationReport,
    circuit_metrics: metrics_mod.CircuitMetrics,
    optimization_result: Optional[optimizer_mod.OptimizationResult],
) -> dict[str, list[Any]]:
    """Builds every deterministic (non-AI) finding for the circuit.

    This is the fallback the analyzer always has available, and the
    baseline that AI-generated text is *merged into* (never replaces)
    when a provider is configured. Every item here traces directly back
    to `validator.py` / `metrics.py` / `optimizer.py` output.

    Returns:
        A dict with list-valued keys: ``strengths``, ``issues``,
        ``warnings``, ``optimization_suggestions``, ``recommendations``
        (the last a list of `Recommendation`).
    """
    strengths: list[str] = []
    issues: list[str] = []
    warnings_out: list[str] = []
    optimization_suggestions: list[str] = []
    recommendations: list[Recommendation] = []

    # -- Validator integration (errors) ------------------------------
    if validation_report.is_valid:
        strengths.append("The circuit passes all structural validation checks.")
    else:
        for err in validation_report.errors:
            issues.append(str(err))
            recommendations.append(
                Recommendation(
                    category=RecommendationCategory.VALIDATION.value,
                    severity=Severity.CRITICAL.value,
                    title=f"Validation error ({err.code.value})",
                    description=err.message,
                    reason="validator.py reported this as a blocking error.",
                    suggested_action=err.recommendation
                    or "Fix the reported issue before running the circuit.",
                )
            )

    # -- Validator integration (warnings) -----------------------------
    if not validation_report.warnings:
        strengths.append("No validation warnings were found.")
    for warn in validation_report.warnings:
        warnings_out.append(str(warn))
        severity = (
            Severity.MEDIUM.value
            if warn.code == validator_mod.ValidationCode.UNUSED_QUBIT
            else Severity.LOW.value
        )
        recommendations.append(
            Recommendation(
                category=_category_for_warning(warn.code),
                severity=severity,
                title=f"Validation warning ({warn.code.value})",
                description=warn.message,
                reason="validator.py flagged this as a non-fatal issue.",
                suggested_action=warn.recommendation or "Review the flagged operation.",
            )
        )
        if warn.code == validator_mod.ValidationCode.UNUSED_QUBIT:
            optimization_suggestions.append("Consider removing unused qubits.")
        if warn.code == validator_mod.ValidationCode.DUPLICATE_CONSECUTIVE_GATE:
            optimization_suggestions.append("Apply circuit optimization.")

    # -- Metrics integration ------------------------------------------
    if circuit_metrics.gate_count > 0:
        depth_ratio = circuit_metrics.circuit_depth / circuit_metrics.gate_count
        if depth_ratio >= _LOW_PARALLELISM_DEPTH_RATIO:
            optimization_suggestions.append(
                "Review gate dependencies and possible depth reduction."
            )
            recommendations.append(
                Recommendation(
                    category=RecommendationCategory.PERFORMANCE.value,
                    severity=Severity.LOW.value,
                    title="Limited operation parallelism",
                    description=(
                        f"Circuit depth ({circuit_metrics.circuit_depth}) is close to "
                        f"the total gate count ({circuit_metrics.gate_count}), meaning "
                        "few operations can run in the same layer."
                    ),
                    reason="metrics.py reports depth relative to gate_count.",
                    suggested_action="Review gate dependencies and possible depth reduction.",
                )
            )
        else:
            strengths.append("Operations show reasonable parallelism relative to circuit depth.")

    if circuit_metrics.num_qubits > 0 and circuit_metrics.unused_qubits == 0:
        strengths.append("Every allocated qubit is used by at least one operation.")

    if circuit_metrics.multi_qubit_gates > 0:
        strengths.append(
            f"The circuit uses {circuit_metrics.multi_qubit_gates} multi-qubit "
            "operation(s), indicating qubit interaction/entanglement structure."
        )

    measure_count = validation_report.statistics.get("gate_counts", {}).get("MEASURE", 0) + validation_report.statistics.get("gate_counts", {}).get("M", 0)
    if measure_count > 0:
        strengths.append(
            f"The circuit includes {measure_count} measurement operation(s) to sample classical outputs from the quantum state."
        )

    # -- Optimizer integration (only if a result was actually supplied) --
    if optimization_result is not None:
        stats = optimization_result.statistics
        if optimization_result.changed:
            optimization_suggestions.append(
                f"Run the optimizer's suggested changes: {stats.gates_removed} "
                f"gate(s) and {stats.depth_reduction} depth layer(s) could be "
                "removed based on the supplied optimization result."
            )
            recommendations.append(
                Recommendation(
                    category=RecommendationCategory.OPTIMIZATION.value,
                    severity=Severity.MEDIUM.value,
                    title="Unrealized optimization available",
                    description=(
                        f"optimizer.py found {stats.gates_removed} removable gate(s) "
                        f"({stats.gate_reduction_percentage:.1f}%) and "
                        f"{stats.depth_reduction} layer(s) of removable depth "
                        f"({stats.depth_reduction_percentage:.1f}%)."
                    ),
                    reason="A CircuitOptimizer run was supplied and reported changes.",
                    suggested_action="Apply the optimized circuit produced by optimizer.py.",
                )
            )
        else:
            strengths.append(
                "The supplied optimizer run found no further gate or depth "
                "reductions -- the circuit is already optimized."
            )

    return {
        "strengths": strengths,
        "issues": issues,
        "warnings": warnings_out,
        "optimization_suggestions": optimization_suggestions,
        "recommendations": recommendations,
    }


def _performance_observations(execution_metrics: metrics_mod.ExecutionMetrics) -> list[str]:
    """Builds factual (never speculative) observations from `ExecutionMetrics`."""
    if not execution_metrics.success:
        return ["The most recent execution did not complete successfully."]
    return [
        f"Execution completed in {execution_metrics.execution_time:.6f}s "
        f"({execution_metrics.gates_executed} gate(s) executed, "
        f"{execution_metrics.gates_per_second:.1f} gates/sec)."
    ]


def _state_observations(state_metrics: metrics_mod.StateMetrics) -> list[str]:
    """Builds factual observations from `StateMetrics`."""
    observations = [
        f"The resulting state has entropy {state_metrics.entropy:.4f} bit(s) and is "
        f"most concentrated on state {state_metrics.most_probable_state} "
        f"(p={state_metrics.max_probability:.4f})."
    ]
    if abs(state_metrics.norm - 1.0) > 1e-6:
        observations.append(
            f"State normalization deviates from 1.0 (norm={state_metrics.norm:.6f})."
        )
    return observations


def _default_summary(
    status: HealthStatus,
    validation_report: validator_mod.ValidationReport,
    circuit_metrics: metrics_mod.CircuitMetrics,
) -> str:
    """Builds the deterministic fallback summary (used when AI is unavailable)."""
    if validation_report.errors:
        return (
            f"This circuit has {len(validation_report.errors)} validation "
            "error(s) and cannot be executed until they are resolved."
        )
    parts = [
        f"QuantumSim rates this circuit's health as '{status.value}' "
        f"({circuit_metrics.gate_count} gate(s), depth {circuit_metrics.circuit_depth}, "
        f"{circuit_metrics.num_qubits} qubit(s))."
    ]
    if validation_report.warnings:
        parts.append(f"{len(validation_report.warnings)} non-fatal warning(s) were found.")
    else:
        parts.append("No validation warnings were found.")
    return " ".join(parts)


# ==========================================================================
# Prompt engineering (section 13) + AI response validation (section 14)
# ==========================================================================
def build_analysis_prompt(circuit_facts: Mapping[str, Any]) -> str:
    """Builds the structured AI prompt from already-computed circuit facts.

    `circuit_facts` must contain nothing the AI is meant to treat as
    optional-to-verify -- everything in it comes straight from
    validator.py / metrics.py / optimizer.py / simulator.py, so the
    prompt can safely instruct the model to treat it as ground truth.

    Args:
        circuit_facts: JSON-serializable dict of computed facts (see
            `CircuitAnalyzer.analyze_circuit` for exactly what it
            includes).

    Returns:
        The complete prompt string, ready to hand to `AIProvider.analyze`.
    """
    facts_json = json.dumps(circuit_facts, indent=2, default=str)
    return f"""ROLE:
You are a quantum computing teaching assistant embedded in QuantumSim, a
quantum circuit simulation and analysis platform. You explain circuit
health data to students, instructors, and developers in clear, accurate
language.

DATA:
The following JSON contains the ONLY facts you may use. It was computed
by QuantumSim's own validator, metrics, and optimizer modules and is
already correct and complete for this circuit -- you are not being
asked to verify or recompute any of it.

{facts_json}

TASK:
Using ONLY the data above, produce:
1. A short (2-4 sentence) summary of the circuit's overall health.
2. A list of genuine strengths (empty list if none).
3. A list of concrete issues (empty list if none).
4. A list of actionable recommendations (empty list if none).
5. A list of performance observations (empty list if none).

CONSTRAINTS:
- Use only the supplied facts. Do not invent gates, qubits, values, or
  validation results that are not present in the data above.
- Do not claim an optimization was performed unless an "optimization"
  key is present in the JSON above.
- If a category has nothing to report, return an empty list for it --
  never invent content to fill a category.
- If information needed to answer something is not available in the
  data, say "Not available" rather than guessing.
- Clearly separate factual observations from recommendations; never
  present a recommendation as if it were a measured fact.
- Do not fabricate quantum-mechanical properties (entanglement,
  superposition claims, etc.) beyond what is directly supported by the
  supplied state/probability metrics, if present.

EXPECTED OUTPUT:
Return ONLY a single JSON object -- no markdown code fences, no
commentary before or after it -- with exactly this shape:

{{
  "summary": "string",
  "strengths": ["string", "..."],
  "issues": ["string", "..."],
  "recommendations": ["string", "..."],
  "performance_observations": ["string", "..."]
}}
"""


#: Keys every valid AI response must contain (section 14: "expected fields").
_EXPECTED_AI_KEYS = frozenset(
    {"summary", "strengths", "issues", "recommendations", "performance_observations"}
)
_AI_LIST_KEYS = ("strengths", "issues", "recommendations", "performance_observations")
#: Upper bound on any single list field, guarding against a runaway/garbled
#: response being merged wholesale into the result (section 14: "reasonable
#: list sizes").
_MAX_AI_LIST_ITEMS = 50


def _parse_ai_response(raw: str) -> Optional[dict[str, Any]]:
    """Safely parses and validates a raw AI response.

    Never raises. Attempts, in order: direct `json.loads`, then
    stripping markdown code fences, then extracting the first
    ``{...}`` block from otherwise-noisy text. Validates that the
    result is a dict with every key in `_EXPECTED_AI_KEYS`, a string
    ``summary``, and list-of-string values (bounded in length) for
    every other expected key.

    Args:
        raw: The raw text returned by an `AIProvider`.

    Returns:
        The validated dict, or ``None`` if `raw` could not be parsed
        into a well-formed response -- callers must fall back to the
        deterministic rule-based analysis in that case.
    """
    if not raw or not raw.strip():
        return None

    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.MULTILINE).strip()

    data: Any
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            return None
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            return None

    if not isinstance(data, dict):
        return None
    if not _EXPECTED_AI_KEYS.issubset(data.keys()):
        return None
    if not isinstance(data.get("summary"), str) or not data["summary"].strip():
        return None

    for key in _AI_LIST_KEYS:
        value = data.get(key)
        if not isinstance(value, list) or len(value) > _MAX_AI_LIST_ITEMS:
            return None
        if not all(isinstance(item, str) for item in value):
            return None

    return {
        "summary": data["summary"],
        "strengths": list(data["strengths"]),
        "issues": list(data["issues"]),
        "recommendations": list(data["recommendations"]),
        "performance_observations": list(data["performance_observations"]),
    }


# ==========================================================================
# CircuitAnalyzer — public orchestration entry point
# ==========================================================================
class CircuitAnalyzer:
    """Orchestrates deterministic + optional AI-assisted circuit analysis.

    Construct once (typically with an `AIConfig`) and reuse across many
    circuits, or construct with an injected `provider` for testing (see
    `MockAIProvider`).
    """

    def __init__(
        self,
        config: Optional[AIConfig] = None,
        *,
        provider: Optional[AIProvider] = None,
    ) -> None:
        """Initializes the analyzer.

        Args:
            config: AI configuration. Defaults to a disabled config
                (`AIConfig()`), so `CircuitAnalyzer()` alone is always
                safe to construct and use without any AI package or key.
            provider: Explicit `AIProvider` to use instead of building
                one from `config` (primarily for tests, via
                `MockAIProvider`). When supplied, `config.enabled` is
                ignored for the purpose of *which* provider is used, but
                still gates whether it is ever called.
        """
        self._config = config or AIConfig()
        self._provider_override = provider

    def _get_provider(self) -> Optional[AIProvider]:
        if self._provider_override is not None:
            return self._provider_override
        return _build_provider(self._config)

    def analyze_circuit(
        self,
        circuit: Any,
        *,
        validation_report: Optional[validator_mod.ValidationReport] = None,
        circuit_metrics: Optional[metrics_mod.CircuitMetrics] = None,
        complexity_score: Optional[metrics_mod.ComplexityScore] = None,
        optimization_result: Optional[optimizer_mod.OptimizationResult] = None,
        execution_metrics: Optional[metrics_mod.ExecutionMetrics] = None,
        state_metrics: Optional[metrics_mod.StateMetrics] = None,
        probability_metrics: Optional[metrics_mod.ProbabilityMetrics] = None,
        use_ai: bool = True,
        require_ai: bool = False,
    ) -> AnalysisResult:
        """Analyzes `circuit` and returns a structured `AnalysisResult`.

        Args:
            circuit: A circuit-like object exposing `.operations` and
                `.num_qubits` (e.g. `simulator.circuit.Circuit`).
            validation_report: Pre-computed `ValidationReport`. If
                omitted, computed via `validator.validate_circuit`.
            circuit_metrics: Pre-computed `CircuitMetrics`. If omitted,
                computed via `metrics.compute_circuit_metrics`.
            complexity_score: Pre-computed `ComplexityScore`. If
                omitted, computed via `metrics.compute_complexity_score`.
            optimization_result: Optional pre-computed
                `OptimizationResult` from an actual `CircuitOptimizer`
                run. Never computed automatically -- if omitted, no
                optimization claims are made anywhere in the result.
            execution_metrics: Optional `ExecutionMetrics` from a real
                simulation run, to enrich `performance_observations`.
            state_metrics: Optional `StateMetrics` from a real
                simulation run, to enrich `performance_observations`.
            probability_metrics: Optional `ProbabilityMetrics`, passed
                through to the AI prompt (when AI is used) for
                additional context.
            use_ai: If ``False``, skip AI analysis entirely for this
                call even if a provider is configured.
            require_ai: If ``True``, raise `AIAnalysisError` instead of
                silently falling back when AI analysis cannot be
                completed (no provider configured, provider failure, or
                a malformed response).

        Returns:
            A populated, immutable `AnalysisResult`.

        Raises:
            InvalidAnalysisInputError: If `circuit` is ``None`` or does
                not expose the minimum required interface.
            AIAnalysisError: If `require_ai` is ``True`` and AI analysis
                could not be completed.
        """
        if circuit is None:
            raise InvalidAnalysisInputError("circuit must not be None.")
        if not hasattr(circuit, "operations") or not hasattr(circuit, "num_qubits"):
            raise InvalidAnalysisInputError(
                "circuit must expose 'operations' and 'num_qubits' attributes, "
                "like simulator.circuit.Circuit."
            )

        if validation_report is None:
            # `validator.validate_circuit`'s duck-typed operation shapes
            # look for a `.gate` attribute; `circuit.py`'s `CircuitOperation`
            # exposes `.gate_name` instead. Normalize to the
            # (gate_name, targets, controls, theta) tuple shape here --
            # the same conversion `optimizer.py` performs before calling
            # `validate_circuit` on a real `Circuit`'s operations -- so
            # validation actually inspects every operation instead of
            # reporting a spurious MALFORMED_OPERATION for each one.
            operation_tuples = [
                (op.gate_name, list(op.targets), list(op.controls), op.theta)
                for op in circuit.operations
            ]
            validation_report = validator_mod.validate_circuit(
                operation_tuples, circuit.num_qubits
            )
        if circuit_metrics is None:
            circuit_metrics = metrics_mod.compute_circuit_metrics(circuit)
        if complexity_score is None:
            complexity_score = metrics_mod.compute_complexity_score(circuit_metrics)

        score, status, _breakdown = _compute_health_score(
            validation_report, circuit_metrics, complexity_score, optimization_result
        )

        findings = _rule_based_findings(validation_report, circuit_metrics, optimization_result)
        performance_observations: list[str] = []
        if execution_metrics is not None:
            performance_observations.extend(_performance_observations(execution_metrics))
        if state_metrics is not None:
            performance_observations.extend(_state_observations(state_metrics))

        gate_analysis: dict[str, Any] = {
            "gate_count": circuit_metrics.gate_count,
            "circuit_depth": circuit_metrics.circuit_depth,
            "single_qubit_gates": circuit_metrics.single_qubit_gates,
            "multi_qubit_gates": circuit_metrics.multi_qubit_gates,
            "parameterized_gates": circuit_metrics.parameterized_gates,
            "unique_gate_types": circuit_metrics.unique_gate_types,
            "gate_counts": dict(circuit_metrics.gate_counts),
            "active_qubits": getattr(circuit_metrics, "active_qubit_indices", list(range(circuit_metrics.active_qubits))),
            "active_qubits_count": circuit_metrics.active_qubits,
            "unused_qubits": circuit_metrics.unused_qubits,
            "utilization_percentage": circuit_metrics.utilization_percentage,
        }
        complexity_analysis: dict[str, Any] = {
            "total_score": complexity_score.total_score,
            "breakdown": dict(complexity_score.breakdown),
            "weights": dict(complexity_score.weights),
        }
        if optimization_result is not None:
            gate_analysis["optimization"] = {
                "gates_removed": optimization_result.statistics.gates_removed,
                "gates_combined": optimization_result.statistics.gates_combined,
                "depth_reduction": optimization_result.statistics.depth_reduction,
                "gate_reduction_percentage": optimization_result.statistics.gate_reduction_percentage,
                "depth_reduction_percentage": optimization_result.statistics.depth_reduction_percentage,
                "passes_applied": list(optimization_result.passes_applied),
                "changed": optimization_result.changed,
            }

        summary = _default_summary(status, validation_report, circuit_metrics)
        ai_generated = False
        provider_name: Optional[str] = None
        model_name: Optional[str] = None

        provider = self._get_provider() if use_ai else None
        if provider is not None:
            circuit_facts: dict[str, Any] = {
                "circuit_metrics": _json_safe(circuit_metrics),
                "complexity": _json_safe(complexity_analysis),
                "validation": {
                    "is_valid": validation_report.is_valid,
                    "num_errors": len(validation_report.errors),
                    "num_warnings": len(validation_report.warnings),
                    "errors": [str(issue) for issue in validation_report.errors],
                    "warnings": [str(issue) for issue in validation_report.warnings],
                },
                "health_score": score,
                "health_status": status.value,
            }
            if optimization_result is not None:
                circuit_facts["optimization"] = gate_analysis["optimization"]
            if execution_metrics is not None:
                circuit_facts["execution_metrics"] = _json_safe(execution_metrics)
            if state_metrics is not None:
                circuit_facts["state_metrics"] = _json_safe(state_metrics)
            if probability_metrics is not None:
                circuit_facts["probability_metrics"] = _json_safe(probability_metrics)

            prompt = build_analysis_prompt(circuit_facts)
            try:
                logger.info("Requesting AI analysis from provider=%s", provider.name)
                raw_response = provider.analyze(prompt)
                parsed = _parse_ai_response(raw_response)
                if parsed is not None:
                    summary = parsed["summary"]
                    findings["strengths"] = _dedupe(findings["strengths"] + parsed["strengths"])
                    findings["issues"] = _dedupe(findings["issues"] + parsed["issues"])
                    findings["optimization_suggestions"] = _dedupe(
                        findings["optimization_suggestions"] + parsed["recommendations"]
                    )
                    performance_observations = _dedupe(
                        performance_observations + parsed["performance_observations"]
                    )
                    ai_generated = True
                    provider_name = provider.name
                    model_name = self._config.model if self._config.provider == "none" else self._config.resolve_model()
                else:
                    logger.warning(
                        "AI provider %s returned an unparsable response; "
                        "falling back to deterministic analysis only.",
                        provider.name,
                    )
                    if require_ai:
                        raise AIAnalysisError(
                            f"AI provider {provider.name} returned a malformed response."
                        )
            except AIProviderError as exc:
                logger.warning(
                    "AI provider %s unavailable (%s); using deterministic fallback.",
                    provider.name,
                    exc,
                )
                if require_ai:
                    raise AIAnalysisError(str(exc)) from exc
            except AIAnalysisError:
                raise
            except Exception as exc:  # noqa: BLE001 -- never let AI break the analyzer
                logger.error("Unexpected AI provider failure: %s", type(exc).__name__)
                if require_ai:
                    raise AIAnalysisError(
                        f"AI analysis failed unexpectedly ({type(exc).__name__})."
                    ) from exc
        elif require_ai:
            raise AIAnalysisError("AI analysis was required but no AI provider is configured.")

        return AnalysisResult(
            overall_score=score,
            health_status=status.value,
            summary=summary,
            strengths=tuple(findings["strengths"]),
            issues=tuple(findings["issues"]),
            warnings=tuple(findings["warnings"]),
            optimization_suggestions=tuple(findings["optimization_suggestions"]),
            performance_observations=tuple(performance_observations),
            gate_analysis=gate_analysis,
            complexity_analysis=complexity_analysis,
            recommendations=tuple(findings["recommendations"]),
            ai_generated=ai_generated,
            provider=provider_name,
            model=model_name,
            timestamp=_utc_timestamp(),
        )


def _dedupe(items: list[str]) -> list[str]:
    """Removes duplicates from `items` while preserving first-seen order."""
    return list(dict.fromkeys(items))


# ==========================================================================
# Module-level convenience function
# ==========================================================================
def analyze_circuit(circuit: Any, **kwargs: Any) -> AnalysisResult:
    """Convenience wrapper: analyzes `circuit` with AI disabled by default.

    Equivalent to ``CircuitAnalyzer(AIConfig()).analyze_circuit(circuit,
    **kwargs)``. For AI-assisted analysis, construct a `CircuitAnalyzer`
    with an enabled `AIConfig` (or an injected `provider`) directly.

    Args:
        circuit: A circuit-like object; see
            `CircuitAnalyzer.analyze_circuit`.
        **kwargs: Forwarded to `CircuitAnalyzer.analyze_circuit`.

    Returns:
        A populated `AnalysisResult`.
    """
    kwargs.setdefault("use_ai", False)
    return CircuitAnalyzer(AIConfig()).analyze_circuit(circuit, **kwargs)
