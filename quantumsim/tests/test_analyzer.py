"""test_analyzer.py

Pytest suite for `ai/analyzer.py`.

Organized to mirror the module's own sections:
    * AIConfig / provider construction (including missing-package and
      missing-API-key error paths, exercised via monkeypatched imports)
    * MockAIProvider behaviors (success, malformed, exception, empty)
    * Rule-based (no-AI) analysis: health scoring, findings, recommendations
    * Validator / metrics / optimizer integration
    * Prompt building and AI-response validation/parsing
    * CircuitAnalyzer end-to-end (with and without AI, require_ai)
    * JSON serialization and NumPy-safety
    * Invalid-input handling

No test in this file makes a real network/API call -- every AI-backed
path is exercised through `MockAIProvider` or a directly-called pure
function.

Run with:

    pytest tests/test_analyzer.py -v
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from simulator import metrics as metrics_mod
from simulator import validator as validator_mod
from simulator.circuit import Circuit
from simulator.optimizer import CircuitOptimizer

from simulator import analyzer as az


# ==========================================================================
# Fixtures / helpers
# ==========================================================================
@pytest.fixture
def bell_circuit() -> Circuit:
    """A clean 2-qubit Bell-pair circuit: no errors, no warnings, and
    enough operation parallelism (H(0) / X(1) share a layer) to avoid
    the "low parallelism" health-score penalty, so its health score is
    the clean, unpenalized 100.0.
    """
    circuit = Circuit(2)
    circuit.h(0)
    circuit.x(1)
    circuit.cnot(0, 1)
    return circuit


@pytest.fixture
def unused_qubit_circuit() -> Circuit:
    """A circuit with one qubit that is never referenced."""
    circuit = Circuit(3)
    circuit.h(0)
    circuit.cnot(0, 1)
    return circuit


@pytest.fixture
def redundant_gate_circuit() -> Circuit:
    """H, H on the same qubit back-to-back -- a self-inverse pair."""
    circuit = Circuit(1)
    circuit.h(0)
    circuit.h(0)
    return circuit


def _good_ai_response(**overrides: object) -> str:
    payload = {
        "summary": "AI-generated summary of the circuit.",
        "strengths": ["AI-noted strength."],
        "issues": [],
        "recommendations": ["AI-noted recommendation."],
        "performance_observations": [],
    }
    payload.update(overrides)
    return json.dumps(payload)


# ==========================================================================
# 1. AIConfig
# ==========================================================================
class TestAIConfig:
    def test_defaults_are_safe(self) -> None:
        config = az.AIConfig()
        assert config.provider == "none"
        assert config.enabled is False
        assert config.api_key is None

    def test_resolve_model_uses_provider_default(self) -> None:
        config = az.AIConfig(provider="openai")
        assert config.resolve_model() == "gpt-4o-mini"
        config = az.AIConfig(provider="gemini")
        assert config.resolve_model() == "gemini-1.5-flash"

    def test_resolve_model_explicit_override(self) -> None:
        config = az.AIConfig(provider="openai", model="gpt-4-turbo")
        assert config.resolve_model() == "gpt-4-turbo"

    def test_resolve_api_key_explicit(self) -> None:
        config = az.AIConfig(provider="openai", api_key="sk-explicit")
        assert config.resolve_api_key() == "sk-explicit"

    def test_resolve_api_key_from_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "sk-from-env")
        config = az.AIConfig(provider="openai")
        assert config.resolve_api_key() == "sk-from-env"

    def test_resolve_api_key_missing(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        config = az.AIConfig(provider="openai")
        assert config.resolve_api_key() is None


# ==========================================================================
# 2. Provider construction / security (API-key handling)
# ==========================================================================
class TestProviderConstruction:
    def test_build_provider_none_when_disabled(self) -> None:
        assert az._build_provider(az.AIConfig(provider="openai", enabled=False)) is None

    def test_build_provider_none_provider(self) -> None:
        assert az._build_provider(az.AIConfig(provider="none", enabled=True)) is None

    def test_build_provider_unknown_raises(self) -> None:
        with pytest.raises(az.AIProviderError):
            az._build_provider(az.AIConfig(provider="not-a-real-provider", enabled=True))

    def test_build_provider_mock(self) -> None:
        provider = az._build_provider(az.AIConfig(provider="mock", enabled=True))
        assert isinstance(provider, az.MockAIProvider)

    def test_openai_provider_missing_package_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # In an environment without the 'openai' package installed, the
        # lazy import itself must be the (clear, actionable) failure.
        monkeypatch.setitem(__import__("sys").modules, "openai", None)
        provider = az.OpenAIProvider(az.AIConfig(provider="openai", enabled=True))
        with pytest.raises(az.AIProviderError, match="openai"):
            provider.analyze("prompt")

    def test_openai_provider_missing_key_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Simulate the package being installed so the missing-API-key
        # branch (rather than the missing-package branch) is exercised.
        fake_openai = type("FakeOpenAIModule", (), {"OpenAI": object})()
        monkeypatch.setitem(__import__("sys").modules, "openai", fake_openai)
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        provider = az.OpenAIProvider(az.AIConfig(provider="openai", enabled=True))
        with pytest.raises(az.AIProviderError, match="API key"):
            provider.analyze("prompt")

    def test_gemini_provider_missing_key_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import sys
        import types

        fake_genai = types.ModuleType("google.generativeai")
        fake_genai.configure = lambda **_: None
        fake_google = types.ModuleType("google")
        fake_google.generativeai = fake_genai
        monkeypatch.setitem(sys.modules, "google.generativeai", fake_genai)
        monkeypatch.setitem(sys.modules, "google", fake_google)
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        provider = az.GeminiProvider(az.AIConfig(provider="gemini", enabled=True))
        with pytest.raises(az.AIProviderError, match="API key"):
            provider.analyze("prompt")

    def test_analyzer_never_requires_ai_packages_to_import(self) -> None:
        # Importing/using ai.analyzer with the default config must never
        # require openai / google-generativeai to be installed.
        analyzer = az.CircuitAnalyzer()
        circuit = Circuit(1)
        circuit.h(0)
        result = analyzer.analyze_circuit(circuit)
        assert isinstance(result, az.AnalysisResult)
        assert result.ai_generated is False


# ==========================================================================
# 3. MockAIProvider behaviors
# ==========================================================================
class TestMockAIProvider:
    def test_default_response_is_valid_json(self) -> None:
        provider = az.MockAIProvider()
        parsed = az._parse_ai_response(provider.analyze("prompt"))
        assert parsed is not None
        assert parsed["summary"]

    def test_custom_response(self) -> None:
        provider = az.MockAIProvider(response=_good_ai_response(summary="Custom"))
        parsed = az._parse_ai_response(provider.analyze("prompt"))
        assert parsed is not None
        assert parsed["summary"] == "Custom"

    def test_empty_response(self) -> None:
        provider = az.MockAIProvider(empty=True)
        assert provider.analyze("prompt") == ""

    def test_raises_configured_exception(self) -> None:
        provider = az.MockAIProvider(raise_exception=az.AIProviderError("boom"))
        with pytest.raises(az.AIProviderError, match="boom"):
            provider.analyze("prompt")

    def test_malformed_response_passthrough(self) -> None:
        provider = az.MockAIProvider(response="not json at all {{{")
        assert az._parse_ai_response(provider.analyze("prompt")) is None


# ==========================================================================
# 4. AI response validation / parsing
# ==========================================================================
class TestParseAIResponse:
    def test_valid_response(self) -> None:
        parsed = az._parse_ai_response(_good_ai_response())
        assert parsed is not None
        assert parsed["strengths"] == ["AI-noted strength."]

    def test_strips_markdown_fences(self) -> None:
        fenced = f"```json\n{_good_ai_response()}\n```"
        parsed = az._parse_ai_response(fenced)
        assert parsed is not None

    def test_extracts_json_from_surrounding_noise(self) -> None:
        noisy = f"Sure, here you go:\n{_good_ai_response()}\nHope that helps!"
        parsed = az._parse_ai_response(noisy)
        assert parsed is not None

    def test_empty_string_returns_none(self) -> None:
        assert az._parse_ai_response("") is None
        assert az._parse_ai_response("   ") is None

    def test_non_json_returns_none(self) -> None:
        assert az._parse_ai_response("this is definitely not json") is None

    def test_missing_required_key_returns_none(self) -> None:
        payload = json.loads(_good_ai_response())
        del payload["issues"]
        assert az._parse_ai_response(json.dumps(payload)) is None

    def test_wrong_type_for_summary_returns_none(self) -> None:
        payload = json.loads(_good_ai_response())
        payload["summary"] = 12345
        assert az._parse_ai_response(json.dumps(payload)) is None

    def test_non_string_list_items_returns_none(self) -> None:
        payload = json.loads(_good_ai_response())
        payload["strengths"] = [1, 2, 3]
        assert az._parse_ai_response(json.dumps(payload)) is None

    def test_oversized_list_returns_none(self) -> None:
        payload = json.loads(_good_ai_response())
        payload["issues"] = [f"issue {i}" for i in range(az._MAX_AI_LIST_ITEMS + 1)]
        assert az._parse_ai_response(json.dumps(payload)) is None

    def test_top_level_not_a_dict_returns_none(self) -> None:
        assert az._parse_ai_response(json.dumps(["a", "list", "not", "a", "dict"])) is None


# ==========================================================================
# 5. Prompt building (hallucination-control constraints)
# ==========================================================================
class TestBuildAnalysisPrompt:
    def test_prompt_contains_supplied_facts(self) -> None:
        facts = {"circuit_metrics": {"gate_count": 5}, "health_score": 88.5}
        prompt = az.build_analysis_prompt(facts)
        assert "gate_count" in prompt
        assert "88.5" in prompt

    def test_prompt_forbids_invention(self) -> None:
        prompt = az.build_analysis_prompt({"health_score": 100})
        assert "Do not invent" in prompt
        assert "Not available" in prompt

    def test_prompt_requests_structured_json(self) -> None:
        prompt = az.build_analysis_prompt({})
        assert '"summary"' in prompt
        assert '"performance_observations"' in prompt


# ==========================================================================
# 6. Rule-based / deterministic health scoring
# ==========================================================================
class TestHealthScoring:
    def test_clean_circuit_scores_high(self, bell_circuit: Circuit) -> None:
        result = az.analyze_circuit(bell_circuit)
        assert result.overall_score == 100.0
        assert result.health_status == az.HealthStatus.EXCELLENT.value

    def test_unused_qubit_lowers_score(self, unused_qubit_circuit: Circuit) -> None:
        result = az.analyze_circuit(unused_qubit_circuit)
        assert result.overall_score < 100.0
        assert any("Qubit" in w for w in result.warnings)

    def test_validation_errors_force_critical_status(self) -> None:
        report = validator_mod.ValidationReport(
            errors=[
                validator_mod.ValidationIssue(
                    code=validator_mod.ValidationCode.UNKNOWN_GATE,
                    severity=validator_mod.Severity.ERROR,
                    message="bad gate",
                )
            ],
        )
        circuit_metrics = metrics_mod.compute_circuit_metrics([("H", [0])], num_qubits=1)
        complexity = metrics_mod.compute_complexity_score(circuit_metrics)
        score, status, breakdown = az._compute_health_score(
            report, circuit_metrics, complexity, None
        )
        assert status == az.HealthStatus.CRITICAL
        assert breakdown["validation_errors"] == -15.0

    def test_error_penalty_is_capped(self) -> None:
        errors = [
            validator_mod.ValidationIssue(
                code=validator_mod.ValidationCode.UNKNOWN_GATE,
                severity=validator_mod.Severity.ERROR,
                message=f"bad gate {i}",
            )
            for i in range(10)
        ]
        report = validator_mod.ValidationReport(errors=errors)
        # Two independent single-qubit gates -> depth 1, gate_count 2,
        # ratio 0.5 -- stays under the low-parallelism threshold so it
        # doesn't add a second penalty on top of the one under test.
        circuit_metrics = metrics_mod.compute_circuit_metrics(
            [("H", [0]), ("H", [1])], num_qubits=2
        )
        complexity = metrics_mod.compute_complexity_score(circuit_metrics)
        score, status, breakdown = az._compute_health_score(
            report, circuit_metrics, complexity, None
        )
        assert breakdown["validation_errors"] == -az._MAX_ERROR_PENALTY
        assert score == 40.0  # 100 - 60 (errors capped)

    def test_score_never_below_zero(self) -> None:
        errors = [
            validator_mod.ValidationIssue(
                code=validator_mod.ValidationCode.UNKNOWN_GATE,
                severity=validator_mod.Severity.ERROR,
                message="bad",
            )
            for _ in range(20)
        ]
        warnings = [
            validator_mod.ValidationIssue(
                code=validator_mod.ValidationCode.UNUSED_QUBIT,
                severity=validator_mod.Severity.WARNING,
                message="unused",
            )
            for _ in range(20)
        ]
        report = validator_mod.ValidationReport(errors=errors, warnings=warnings)
        circuit_metrics = metrics_mod.compute_circuit_metrics(
            [("H", [0])] * 5, num_qubits=10
        )
        complexity = metrics_mod.compute_complexity_score(circuit_metrics)
        score, status, _ = az._compute_health_score(report, circuit_metrics, complexity, None)
        assert score >= 0.0
        assert status == az.HealthStatus.CRITICAL

    def test_optimization_gap_lowers_score(self) -> None:
        circuit = Circuit(1)
        circuit.h(0)
        circuit.h(0)  # redundant self-inverse pair
        optimizer = CircuitOptimizer()
        opt_result = optimizer.optimize(circuit)
        assert opt_result.changed is True

        result_without_opt = az.analyze_circuit(circuit)
        result_with_opt = az.analyze_circuit(circuit, optimization_result=opt_result)
        assert result_with_opt.overall_score <= result_without_opt.overall_score

    def test_no_optimization_gap_when_optimizer_not_run(self, bell_circuit: Circuit) -> None:
        # A circuit that was never optimized must not be penalized for
        # "unrealized optimization" it was never asked to undergo.
        result = az.analyze_circuit(bell_circuit)
        assert "optimization" not in result.gate_analysis


# ==========================================================================
# 7. Rule-based findings / recommendations
# ==========================================================================
class TestRuleBasedFindings:
    def test_clean_circuit_has_no_issues(self, bell_circuit: Circuit) -> None:
        result = az.analyze_circuit(bell_circuit)
        assert result.issues == ()
        assert "passes all structural validation checks" in " ".join(result.strengths)

    def test_unused_qubit_produces_recommendation(self, unused_qubit_circuit: Circuit) -> None:
        result = az.analyze_circuit(unused_qubit_circuit)
        categories = [rec.category for rec in result.recommendations]
        assert az.RecommendationCategory.QUBIT_USAGE.value in categories
        assert any("unused qubit" in s.lower() for s in result.optimization_suggestions)

    def test_redundant_gate_produces_optimization_suggestion(
        self, redundant_gate_circuit: Circuit
    ) -> None:
        result = az.analyze_circuit(redundant_gate_circuit)
        assert any("optimization" in s.lower() for s in result.optimization_suggestions)

    def test_recommendation_severity_values_are_valid(self, unused_qubit_circuit: Circuit) -> None:
        result = az.analyze_circuit(unused_qubit_circuit)
        valid_severities = {s.value for s in az.Severity}
        for rec in result.recommendations:
            assert rec.severity in valid_severities

    def test_optimizer_integration_recommends_when_changed(self) -> None:
        circuit = Circuit(1)
        circuit.h(0)
        circuit.h(0)
        opt_result = CircuitOptimizer().optimize(circuit)
        result = az.analyze_circuit(circuit, optimization_result=opt_result)
        categories = [rec.category for rec in result.recommendations]
        assert az.RecommendationCategory.OPTIMIZATION.value in categories
        assert result.gate_analysis["optimization"]["gates_removed"] == opt_result.statistics.gates_removed

    def test_optimizer_integration_strength_when_unchanged(self, bell_circuit: Circuit) -> None:
        opt_result = CircuitOptimizer().optimize(bell_circuit)
        assert opt_result.changed is False
        result = az.analyze_circuit(bell_circuit, optimization_result=opt_result)
        assert any("already optimized" in s for s in result.strengths)


# ==========================================================================
# 8. Performance / state observations
# ==========================================================================
class TestPerformanceAndStateObservations:
    def test_execution_metrics_observation(self, bell_circuit: Circuit) -> None:
        exec_metrics = metrics_mod.compute_execution_metrics(
            execution_time=0.01, gates_executed=2, steps_executed=2
        )
        result = az.analyze_circuit(bell_circuit, execution_metrics=exec_metrics)
        assert any("Execution completed" in obs for obs in result.performance_observations)

    def test_failed_execution_observation(self, bell_circuit: Circuit) -> None:
        exec_metrics = metrics_mod.ExecutionMetrics(
            execution_time=0.0,
            gates_executed=0,
            steps_executed=0,
            gates_per_second=0.0,
            peak_memory=None,
            average_time_per_gate=0.0,
            average_time_per_step=0.0,
            success=False,
        )
        result = az.analyze_circuit(bell_circuit, execution_metrics=exec_metrics)
        assert any("did not complete successfully" in obs for obs in result.performance_observations)

    def test_state_metrics_observation(self, bell_circuit: Circuit) -> None:
        state_metrics = metrics_mod.StateMetrics(
            state_dimension=4,
            num_qubits=2,
            norm=1.0,
            purity=1.0,
            entropy=1.0,
            nonzero_amplitudes=2,
            max_probability=0.5,
            min_probability=0.5,
            most_probable_state="|00>",
        )
        result = az.analyze_circuit(bell_circuit, state_metrics=state_metrics)
        assert any("|00>" in obs for obs in result.performance_observations)


# ==========================================================================
# 9. CircuitAnalyzer end-to-end (AI on / off / fallback / require_ai)
# ==========================================================================
class TestCircuitAnalyzerEndToEnd:
    def test_no_provider_configured_is_deterministic_only(self, bell_circuit: Circuit) -> None:
        analyzer = az.CircuitAnalyzer()
        result = analyzer.analyze_circuit(bell_circuit)
        assert result.ai_generated is False
        assert result.provider is None

    def test_use_ai_false_skips_provider_even_if_configured(self, bell_circuit: Circuit) -> None:
        mock = az.MockAIProvider(response=_good_ai_response())
        analyzer = az.CircuitAnalyzer(az.AIConfig(provider="mock", enabled=True), provider=mock)
        result = analyzer.analyze_circuit(bell_circuit, use_ai=False)
        assert result.ai_generated is False

    def test_successful_ai_merges_into_result(self, bell_circuit: Circuit) -> None:
        mock = az.MockAIProvider(
            response=_good_ai_response(
                summary="A very healthy Bell-pair circuit.",
                strengths=["Uses entanglement effectively."],
            )
        )
        analyzer = az.CircuitAnalyzer(az.AIConfig(provider="mock", enabled=True), provider=mock)
        result = analyzer.analyze_circuit(bell_circuit)
        assert result.ai_generated is True
        assert result.provider == "mock"
        assert result.summary == "A very healthy Bell-pair circuit."
        assert "Uses entanglement effectively." in result.strengths
        # Deterministic findings are preserved, not replaced.
        assert "The circuit passes all structural validation checks." in result.strengths

    def test_malformed_ai_response_falls_back_silently(self, bell_circuit: Circuit) -> None:
        mock = az.MockAIProvider(response="not valid json {{{")
        analyzer = az.CircuitAnalyzer(az.AIConfig(provider="mock", enabled=True), provider=mock)
        result = analyzer.analyze_circuit(bell_circuit)
        assert result.ai_generated is False
        assert result.provider is None
        # The rule-based summary must still be present.
        assert "Excellent" in result.summary

    def test_provider_exception_falls_back_silently(self, bell_circuit: Circuit) -> None:
        mock = az.MockAIProvider(raise_exception=az.AIProviderError("network down"))
        analyzer = az.CircuitAnalyzer(az.AIConfig(provider="mock", enabled=True), provider=mock)
        result = analyzer.analyze_circuit(bell_circuit)
        assert result.ai_generated is False

    def test_empty_ai_response_falls_back_silently(self, bell_circuit: Circuit) -> None:
        mock = az.MockAIProvider(empty=True)
        analyzer = az.CircuitAnalyzer(az.AIConfig(provider="mock", enabled=True), provider=mock)
        result = analyzer.analyze_circuit(bell_circuit)
        assert result.ai_generated is False

    def test_require_ai_raises_on_missing_provider(self, bell_circuit: Circuit) -> None:
        analyzer = az.CircuitAnalyzer()
        with pytest.raises(az.AIAnalysisError):
            analyzer.analyze_circuit(bell_circuit, require_ai=True)

    def test_require_ai_raises_on_malformed_response(self, bell_circuit: Circuit) -> None:
        mock = az.MockAIProvider(response="garbage")
        analyzer = az.CircuitAnalyzer(az.AIConfig(provider="mock", enabled=True), provider=mock)
        with pytest.raises(az.AIAnalysisError):
            analyzer.analyze_circuit(bell_circuit, require_ai=True)

    def test_require_ai_raises_on_provider_error(self, bell_circuit: Circuit) -> None:
        mock = az.MockAIProvider(raise_exception=az.AIProviderError("down"))
        analyzer = az.CircuitAnalyzer(az.AIConfig(provider="mock", enabled=True), provider=mock)
        with pytest.raises(az.AIAnalysisError):
            analyzer.analyze_circuit(bell_circuit, require_ai=True)

    def test_require_ai_succeeds_with_good_response(self, bell_circuit: Circuit) -> None:
        mock = az.MockAIProvider(response=_good_ai_response())
        analyzer = az.CircuitAnalyzer(az.AIConfig(provider="mock", enabled=True), provider=mock)
        result = analyzer.analyze_circuit(bell_circuit, require_ai=True)
        assert result.ai_generated is True


# ==========================================================================
# 10. Pre-computed inputs (accepting already-built reports/metrics)
# ==========================================================================
class TestPrecomputedInputs:
    def test_accepts_precomputed_validation_report(self, bell_circuit: Circuit) -> None:
        report = validator_mod.validate_circuit(
            [(op.gate_name, list(op.targets), list(op.controls), op.theta) for op in bell_circuit.operations],
            bell_circuit.num_qubits,
        )
        result = az.analyze_circuit(bell_circuit, validation_report=report)
        assert result.overall_score == 100.0

    def test_accepts_precomputed_metrics(self, bell_circuit: Circuit) -> None:
        circuit_metrics = metrics_mod.compute_circuit_metrics(bell_circuit)
        result = az.analyze_circuit(bell_circuit, circuit_metrics=circuit_metrics)
        assert result.gate_analysis["gate_count"] == circuit_metrics.gate_count

    def test_accepts_precomputed_complexity(self, bell_circuit: Circuit) -> None:
        circuit_metrics = metrics_mod.compute_circuit_metrics(bell_circuit)
        complexity = metrics_mod.compute_complexity_score(circuit_metrics)
        result = az.analyze_circuit(bell_circuit, complexity_score=complexity)
        assert result.complexity_analysis["total_score"] == complexity.total_score


# ==========================================================================
# 11. Invalid inputs
# ==========================================================================
class TestInvalidInputs:
    def test_none_circuit_raises(self) -> None:
        with pytest.raises(az.InvalidAnalysisInputError):
            az.analyze_circuit(None)

    def test_object_missing_interface_raises(self) -> None:
        class NotACircuit:
            pass

        with pytest.raises(az.InvalidAnalysisInputError):
            az.analyze_circuit(NotACircuit())


# ==========================================================================
# 12. JSON serialization / NumPy safety
# ==========================================================================
class TestSerialization:
    def test_to_dict_has_stable_schema_keys(self, bell_circuit: Circuit) -> None:
        result = az.analyze_circuit(bell_circuit)
        payload = result.to_dict()
        for key in ("schema_version", "health", "summary", "issues", "warnings", "recommendations"):
            assert key in payload
        assert payload["health"]["score"] == 100.0
        assert payload["health"]["status"] == "Excellent"

    def test_to_json_roundtrips(self, bell_circuit: Circuit) -> None:
        result = az.analyze_circuit(bell_circuit)
        payload = json.loads(result.to_json())
        assert payload["schema_version"] == az.SCHEMA_VERSION

    def test_json_safe_converts_numpy_scalars(self) -> None:
        data = {"a": np.float64(1.5), "b": [np.int64(2), np.int64(3)]}
        safe = az._json_safe(data)
        json.dumps(safe)  # must not raise
        assert safe["a"] == 1.5
        assert safe["b"] == [2, 3]

    def test_json_safe_converts_numpy_arrays(self) -> None:
        safe = az._json_safe(np.array([1, 2, 3]))
        assert safe == [1, 2, 3]
        json.dumps(safe)

    def test_recommendation_to_dict(self) -> None:
        rec = az.Recommendation(
            category=az.RecommendationCategory.OPTIMIZATION.value,
            severity=az.Severity.MEDIUM.value,
            title="t",
            description="d",
            reason="r",
            suggested_action="a",
        )
        assert rec.to_dict() == {
            "category": "Optimization",
            "severity": "MEDIUM",
            "title": "t",
            "description": "d",
            "reason": "r",
            "suggested_action": "a",
        }
