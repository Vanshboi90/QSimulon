"""tests/test_server.py

Test suite for server.py (the Flask API layer).
"""
from __future__ import annotations

import json
import math

import pytest

from server import create_app


# ==========================================================================
# Fixtures
# ==========================================================================
@pytest.fixture()
def app(tmp_path):
    application = create_app(save_dir=tmp_path / "saved_circuits", cors_origins=["http://localhost:3000"])
    application.config["TESTING"] = True
    return application


@pytest.fixture()
def client(app):
    return app.test_client()


def _bell_circuit_payload():
    return {
        "circuit": {
            "schema_version": 1,
            "num_qubits": 2,
            "operations": [
                {"gate_name": "H", "targets": [0], "controls": [], "theta": None},
                {"gate_name": "CNOT", "targets": [1], "controls": [0], "theta": None},
            ],
        }
    }


# ==========================================================================
# Health endpoint
# ==========================================================================
class TestHealth:
    def test_health_returns_200_and_success_shape(self, client):
        response = client.get("/")
        assert response.status_code == 200
        body = response.get_json()
        assert body["success"] is True
        assert body["data"]["status"] == "ok"
        assert "max_qubits" in body["data"]

    def test_health_is_json_serializable_without_error(self, client):
        response = client.get("/")
        # Flask's test client already decodes JSON; re-encode to make sure
        # nothing non-serializable slipped through.
        json.dumps(response.get_json())


# ==========================================================================
# Simulation
# ==========================================================================
class TestSimulate:
    def test_valid_circuit_simulation(self, client):
        response = client.post("/api/circuit/simulate", json=_bell_circuit_payload())
        assert response.status_code == 200
        body = response.get_json()
        assert body["success"] is True
        data = body["data"]
        assert "statevector" in data
        assert "amplitudes" in data
        assert "probabilities" in data
        assert "statistics" in data
        assert "history" not in data  # default include_history=False

    def test_simulation_includes_history_when_requested(self, client):
        payload = _bell_circuit_payload()
        payload["include_history"] = True
        response = client.post("/api/circuit/simulate", json=payload)
        assert response.status_code == 200
        assert "history" in response.get_json()["data"]

    def test_simulation_with_shots_returns_counts(self, client):
        payload = _bell_circuit_payload()
        payload["shots"] = 256
        payload["seed"] = 42
        response = client.post("/api/circuit/simulate", json=payload)
        assert response.status_code == 200
        data = response.get_json()["data"]
        assert "counts" in data
        assert sum(data["counts"].values()) == 256
        # Bell pair should only ever measure 00 or 11.
        assert set(data["counts"].keys()) <= {"00", "11"}

    def test_simulation_result_is_plain_json_serializable(self, client):
        response = client.post("/api/circuit/simulate", json=_bell_circuit_payload())
        json.dumps(response.get_json())  # must not raise

    def test_parameterized_gate_simulation(self, client):
        payload = {
            "circuit": {
                "schema_version": 1,
                "num_qubits": 1,
                "operations": [
                    {"gate_name": "RX", "targets": [0], "controls": [], "theta": math.pi / 2}
                ],
            }
        }
        response = client.post("/api/circuit/simulate", json=payload)
        assert response.status_code == 200

    def test_invalid_shots_type_returns_400(self, client):
        payload = _bell_circuit_payload()
        payload["shots"] = "a lot"
        response = client.post("/api/circuit/simulate", json=payload)
        assert response.status_code == 400
        assert response.get_json()["success"] is False


# ==========================================================================
# Invalid JSON / missing fields / invalid circuit / unknown gate / bad qubit
# ==========================================================================
class TestRequestValidation:
    def test_invalid_json_body(self, client):
        response = client.post(
            "/api/circuit/simulate",
            data="{not valid json",
            content_type="application/json",
        )
        assert response.status_code == 400
        body = response.get_json()
        assert body["success"] is False

    def test_non_object_json_body(self, client):
        response = client.post(
            "/api/circuit/simulate",
            data="[1, 2, 3]",
            content_type="application/json",
        )
        assert response.status_code == 400

    def test_missing_circuit_field(self, client):
        response = client.post("/api/circuit/simulate", json={"shots": 10})
        assert response.status_code == 400
        assert "circuit" in response.get_json()["details"].lower()

    def test_missing_num_qubits(self, client):
        payload = {"circuit": {"schema_version": 1, "operations": []}}
        response = client.post("/api/circuit/simulate", json=payload)
        assert response.status_code == 400

    def test_invalid_circuit_empty_operations(self, client):
        payload = {"circuit": {"schema_version": 1, "num_qubits": 1, "operations": []}}
        response = client.post("/api/circuit/simulate", json=payload)
        # An empty circuit is well-formed data but has nothing to run;
        # QuantumSimulator.load_circuit raises InvalidCircuitError for it.
        assert response.status_code == 400

    def test_unknown_gate_name(self, client):
        payload = {
            "circuit": {
                "schema_version": 1,
                "num_qubits": 1,
                "operations": [{"gate_name": "NOT_A_GATE", "targets": [0], "controls": [], "theta": None}],
            }
        }
        response = client.post("/api/circuit/simulate", json=payload)
        assert response.status_code == 400
        assert response.get_json()["success"] is False

    def test_invalid_qubit_index(self, client):
        payload = {
            "circuit": {
                "schema_version": 1,
                "num_qubits": 1,
                "operations": [{"gate_name": "H", "targets": [5], "controls": [], "theta": None}],
            }
        }
        response = client.post("/api/circuit/simulate", json=payload)
        assert response.status_code == 400

    def test_missing_request_body(self, client):
        response = client.post("/api/circuit/simulate")
        assert response.status_code == 400


# ==========================================================================
# Save circuit
# ==========================================================================
class TestSaveCircuit:
    def test_save_circuit_success(self, client):
        payload = _bell_circuit_payload()
        payload["filename"] = "bell.json"
        response = client.post("/api/circuit/save", json=payload)
        assert response.status_code == 201
        body = response.get_json()
        assert body["success"] is True
        assert body["data"]["filename"] == "bell.json"
        assert body["data"]["num_qubits"] == 2

    def test_save_circuit_missing_filename(self, client):
        payload = _bell_circuit_payload()
        response = client.post("/api/circuit/save", json=payload)
        assert response.status_code == 400

    def test_save_circuit_missing_circuit(self, client):
        response = client.post("/api/circuit/save", json={"filename": "x.json"})
        assert response.status_code == 400

    def test_save_circuit_invalid_circuit_data(self, client):
        payload = {
            "circuit": {"schema_version": 1, "num_qubits": 1, "operations": [{"gate_name": "BOGUS", "targets": [0]}]},
            "filename": "bad.json",
        }
        response = client.post("/api/circuit/save", json=payload)
        assert response.status_code == 400

    def test_save_circuit_appends_json_extension(self, client, app):
        payload = _bell_circuit_payload()
        payload["filename"] = "no_extension"
        response = client.post("/api/circuit/save", json=payload)
        assert response.status_code == 201
        assert response.get_json()["data"]["filename"] == "no_extension.json"
        saved_path = app.config["QUANTUMSIM_SAVE_DIR"] / "no_extension.json"
        assert saved_path.exists()


# ==========================================================================
# Load circuit
# ==========================================================================
class TestLoadCircuit:
    def test_load_circuit_success(self, client):
        save_payload = _bell_circuit_payload()
        save_payload["filename"] = "roundtrip.json"
        client.post("/api/circuit/save", json=save_payload)

        response = client.post("/api/circuit/load", json={"filename": "roundtrip.json"})
        assert response.status_code == 200
        body = response.get_json()
        assert body["success"] is True
        assert body["data"]["circuit"]["num_qubits"] == 2
        assert len(body["data"]["circuit"]["operations"]) == 2

    def test_load_circuit_missing_filename_field(self, client):
        response = client.post("/api/circuit/load", json={})
        assert response.status_code == 400

    def test_load_missing_circuit_file_returns_404(self, client):
        response = client.post("/api/circuit/load", json={"filename": "does_not_exist.json"})
        assert response.status_code == 404
        assert response.get_json()["success"] is False

    def test_malicious_path_traversal_filename_rejected(self, client):
        response = client.post(
            "/api/circuit/load", json={"filename": "../../../../etc/passwd"}
        )
        # Must be rejected outright as a bad request, and must never
        # resolve to (or leak the contents of) a file outside save_dir.
        assert response.status_code == 400

    def test_path_traversal_with_encoded_segments_rejected(self, client):
        response = client.post(
            "/api/circuit/load", json={"filename": "..\\..\\windows\\win.ini"}
        )
        assert response.status_code in (400, 404)

    def test_absolute_path_filename_is_contained_to_save_dir(self, client, app):
        response = client.post("/api/circuit/load", json={"filename": "/etc/passwd"})
        # secure_filename() strips leading slashes, so this should be
        # treated as a plain (nonexistent) filename inside save_dir --
        # not as an absolute filesystem path -- and 404, not leak data.
        assert response.status_code in (400, 404)

    def test_save_then_traversal_load_does_not_escape_directory(self, client, tmp_path, app):
        # Plant a secret file *outside* the save directory.
        secret = tmp_path / "secret.json"
        secret.write_text('{"top": "secret"}', encoding="utf-8")

        response = client.post(
            "/api/circuit/load", json={"filename": "../secret.json"}
        )
        assert response.status_code == 400
        # Never leak the secret file's contents in the response.
        assert b"top" not in response.data
        assert b"secret" not in response.data or response.get_json()["success"] is False


# ==========================================================================
# Internal server error handling
# ==========================================================================
class TestInternalErrorHandling:
    def test_simulation_failure_returns_500_without_stack_trace(self, client, monkeypatch):
        import server as server_module

        def _boom(self):
            raise server_module.SimulationError("synthetic failure for testing")

        monkeypatch.setattr(server_module.QuantumSimulator, "run", _boom)

        response = client.post("/api/circuit/simulate", json=_bell_circuit_payload())
        assert response.status_code == 500
        body = response.get_json()
        assert body["success"] is False
        assert "Traceback" not in body["error"]
        assert "details" not in body  # no internal details leaked for 500s

    def test_unexpected_exception_returns_generic_500(self, client, monkeypatch):
        import server as server_module

        def _boom(data):
            raise RuntimeError("boom - totally unexpected")

        monkeypatch.setattr(server_module, "circuit_from_dict", _boom)

        response = client.post("/api/circuit/simulate", json=_bell_circuit_payload())
        assert response.status_code == 500
        body = response.get_json()
        assert body["success"] is False
        assert "boom" not in body["error"]

    def test_unknown_route_returns_json_404(self, client):
        response = client.get("/api/does/not/exist")
        assert response.status_code == 404
        body = response.get_json()
        assert body["success"] is False

    def test_wrong_http_method_returns_json_405(self, client):
        response = client.get("/api/circuit/simulate")
        assert response.status_code == 405
        body = response.get_json()
        assert body["success"] is False


# ==========================================================================
# JSON serialization of NumPy / complex results
# ==========================================================================
class TestJsonSafety:
    def test_export_results_with_superposition_is_json_safe(self, client):
        # H creates genuine complex-valued (well, real-but-fractional)
        # amplitudes; RX/RY introduce actual nonzero imaginary parts.
        payload = {
            "circuit": {
                "schema_version": 1,
                "num_qubits": 1,
                "operations": [
                    {"gate_name": "H", "targets": [0], "controls": [], "theta": None},
                    {"gate_name": "RY", "targets": [0], "controls": [], "theta": 0.3},
                ],
            }
        }
        response = client.post("/api/circuit/simulate", json=payload)
        assert response.status_code == 200
        raw = response.get_data(as_text=True)
        # Round-trips cleanly with the stdlib json module (no NaN/Infinity
        # tokens, no Python repr leakage like "(0.5+0j)").
        reparsed = json.loads(raw)
        assert reparsed["success"] is True

    def test_json_safe_helper_converts_numpy_and_complex(self):
        import numpy as np

        from server import _json_safe

        payload = {
            "a": np.int64(5),
            "b": np.float64(1.5),
            "c": np.bool_(True),
            "d": (1, 2, 3),
            "e": np.array([1, 2, 3]),
            "f": 1 + 2j,
        }
        safe = _json_safe(payload)
        json.dumps(safe)  # must not raise
        assert safe["a"] == 5 and isinstance(safe["a"], int)
        assert safe["b"] == 1.5 and isinstance(safe["b"], float)
        assert safe["c"] is True
        assert safe["d"] == [1, 2, 3]
        assert safe["e"] == [1, 2, 3]
        assert safe["f"] == {"re": 1.0, "im": 2.0}


# ==========================================================================
# CORS
# ==========================================================================
class TestCors:
    def test_cors_header_present_for_allowed_origin(self, client):
        response = client.get("/", headers={"Origin": "http://localhost:3000"})
        assert response.status_code == 200
        # flask-cors sets this header when the origin is allowed.
        assert response.headers.get("Access-Control-Allow-Origin") in (
            "http://localhost:3000",
            "*",
        )

    def test_preflight_options_request_succeeds(self, client):
        response = client.options(
            "/api/circuit/simulate",
            headers={
                "Origin": "http://localhost:3000",
                "Access-Control-Request-Method": "POST",
            },
        )
        assert response.status_code in (200, 204)


# ==========================================================================
# Circuit Analysis, Optimization, and Export endpoints
# ==========================================================================
class TestAnalysisAndOptimizationEndpoints:
    def test_analyze_endpoint_returns_200_and_health_report(self, client):
        response = client.post("/api/circuit/analyze", json=_bell_circuit_payload())
        assert response.status_code == 200
        body = response.get_json()
        assert body["success"] is True
        data = body["data"]
        assert "sections" in data
        assert "health_overview" in data["sections"]
        assert "score" in data["sections"]["health_overview"]
        assert "strengths" in data["sections"]

    def test_optimize_endpoint_returns_200_and_optimization_result(self, client):
        response = client.post("/api/circuit/optimize", json=_bell_circuit_payload())
        assert response.status_code == 200
        body = response.get_json()
        assert body["success"] is True
        data = body["data"]
        assert "original_gate_count" in data
        assert "optimized_gate_count" in data
        assert "circuit" in data

    def test_export_endpoint_returns_200_and_code(self, client):
        response = client.post("/api/circuit/export", json=_bell_circuit_payload())
        assert response.status_code == 200
        body = response.get_json()
        assert body["success"] is True
        assert "code" in body["data"]



# ==========================================================================
# Security
# ==========================================================================
class TestSecurity:
    def test_server_module_does_not_use_eval_exec_or_pickle(self):
        import inspect

        import server as server_module

        source = inspect.getsource(server_module)
        assert "eval(" not in source
        assert "exec(" not in source
        assert "import pickle" not in source
        assert "pickle." not in source

    def test_malicious_gate_name_in_simulate_is_rejected(self, client):
        payload = {
            "circuit": {
                "schema_version": 1,
                "num_qubits": 1,
                "operations": [
                    {
                        "gate_name": "__import__('os').system('echo pwned')",
                        "targets": [0],
                        "controls": [],
                        "theta": None,
                    }
                ],
            }
        }
        response = client.post("/api/circuit/simulate", json=payload)
        assert response.status_code == 400


# ==========================================================================
# Matrix calculation endpoint
# ==========================================================================
class TestCalculateMatrixEndpoint:
    def test_calculate_matrix_bell_state_circuit(self, client):
        payload = _bell_circuit_payload()
        response = client.post("/api/circuit/matrix", json=payload)
        assert response.status_code == 200
        body = response.get_json()
        assert body["success"] is True
        data = body["data"]
        assert data["num_qubits"] == 2
        assert data["dimension"] == "4 × 4"
        assert data["dim_size"] == 4
        assert data["is_unitary"] is True
        assert "unitary_matrix" in data

    def test_calculate_matrix_legacy_gates_payload(self, client):
        payload = {
            "numQubits": 2,
            "gates": [
                {"type": "H", "target": 0, "control": 0, "targets": [0], "controls": []},
                {"type": "CNOT", "target": 1, "control": 0, "targets": [1], "controls": [0]}
            ]
        }
        response = client.post("/api/circuit/matrix", json=payload)
        assert response.status_code == 200
        body = response.get_json()
        assert body["success"] is True
        data = body["data"]
        assert data["dim_size"] == 4
        assert data["is_unitary"] is True
