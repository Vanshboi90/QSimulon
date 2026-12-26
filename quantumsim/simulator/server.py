"""server.py

Flask backend / API layer for QuantumSim.

This module is the *only* place in the project that speaks HTTP. It
translates JSON requests from the React frontend into calls against the
existing, already-implemented QuantumSim modules, and translates their
results (and their exceptions) back into JSON responses. It intentionally
contains **no quantum mathematics, no circuit-validation rules, no
visualization logic, and no AI/optimization business logic** -- all of
that already lives in ``simulator/*``.

Division of responsibility:

    * ``simulator/circuit.py``    -- the *only* circuit representation
                                      (``Circuit`` / ``CircuitOperation``).
    * ``simulator/save_load.py``  -- the *only* circuit
                                      serialization/deserialization and
                                      file-persistence logic
                                      (``circuit_from_dict``,
                                      ``circuit_to_dict``, ``save_circuit``,
                                      ``load_circuit``).
    * ``simulator/simulator.py``  -- the *only* simulation orchestration
                                      (``QuantumSimulator``).
    * ``simulator/measurement.py``-- the *only* Born-rule sampling logic
                                      (``sample``).
    * ``server.py`` (this module) -- HTTP routing, request validation,
                                      response shaping, error-code
                                      translation, CORS, and logging.

Endpoint -> module mapping
---------------------------
    * ``GET  /``                          -- health check (no module call).
    * ``POST /api/circuit/simulate``      -- ``save_load.circuit_from_dict``
                                              + ``simulator.QuantumSimulator``
                                              + ``measurement.sample``.
    * ``POST /api/circuit/save``          -- ``save_load.circuit_from_dict``
                                              + ``save_load.save_circuit``.
    * ``POST /api/circuit/load``          -- ``save_load.load_circuit``
                                              + ``save_load.circuit_to_dict``.

``/api/circuit/analyze`` and ``/api/circuit/optimize`` are listed in the
project's REST surface but are intentionally left as explicit, clearly
labeled *stubs* (HTTP 501) -- the public APIs of ``simulator.analyzer``
and ``simulator.optimizer`` were not available for inspection when this
file was written, and guessing at method/class names there would violate
this project's "do not invent functionality" rule. See
:func:`analyze_circuit_endpoint` / :func:`optimize_circuit_endpoint` for
exactly what to change once those modules' APIs are known.

Response shape
---------------
Every endpoint returns one of two JSON shapes:

    Success:  ``{"success": true, "data": {...}}``
    Failure:  ``{"success": false, "error": "...", "details": "..."}``
              (``"details"`` is included only when there is something
              useful and non-sensitive to add.)

Security
--------
    * No ``eval``/``exec``/``pickle`` anywhere in this module (nor in
      ``save_load.py``, which this module relies on).
    * Circuit JSON is only ever passed through
      ``save_load.circuit_from_dict``, which accepts *only* the documented
      schema and never deserializes arbitrary Python objects.
    * Saved-circuit filenames supplied by the client are never used as a
      raw filesystem path -- see :func:`_resolve_saved_circuit_path`,
      which sanitizes the name and rejects anything that would resolve
      outside the configured save directory (path traversal protection).
    * Unexpected server-side failures are logged in full (server-side
      only) and returned to the client as a generic, detail-free 500 --
      stack traces are never sent over the wire.
    * All deployment-specific values (save directory, CORS origins, host/
      port, debug mode) are read from environment variables rather than
      hardcoded, so nothing sensitive lives in source control.

Running
-------
    $ pip install flask flask-cors
    $ export QUANTUMSIM_CORS_ORIGINS="http://localhost:3000"
    $ python server.py

Or, for testing, use the ``create_app`` factory directly with Flask's
test client::

    from server import create_app
    app = create_app(save_dir=tmp_path)
    client = app.test_client()
    response = client.get("/")
"""
from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from flask import Flask, Response, g, jsonify, request

try:
    from flask_cors import CORS
except ImportError:  # pragma: no cover - flask-cors is an optional extra
    CORS = None  # type: ignore[assignment,misc]

from werkzeug.utils import secure_filename

import math
import numpy as np

import simulator as simulator_package
from simulator.circuit import Circuit, CircuitError
from simulator.gates import get_gate
from simulator.statevector import StateVector
from simulator.measurement import MeasurementError, SamplingError
from simulator.measurement import sample as sample_state
from simulator.save_load import (
    InvalidCircuitDataError,
    SaveLoadError,
    circuit_from_dict,
    circuit_to_dict,
    load_circuit,
    save_circuit,
)
from simulator.simulator import (
    CircuitNotLoadedError,
    InvalidCircuitError,
)
from simulator.simulator import InvalidQubitError as SimulatorInvalidQubitError
from simulator.simulator import (
    QuantumSimulator,
    SimulationError,
    UnsupportedGateError,
)

logger = logging.getLogger(__name__)


# ==========================================================================
# Configuration
# ==========================================================================
class Config:
    """Deployment configuration, sourced entirely from environment
    variables so no secrets or environment-specific values are hardcoded.

    Attributes:
        SAVE_DIR: Directory saved circuits are written to / read from.
        CORS_ORIGINS: Allowed origins for the React frontend.
        DEBUG: Whether Flask's debug mode is enabled.
        HOST: Interface to bind to when run directly.
        PORT: Port to bind to when run directly.
        MAX_CONTENT_LENGTH: Maximum accepted request body size, in bytes.
    """

    SAVE_DIR: Path = Path(
        os.environ.get("QUANTUMSIM_SAVE_DIR", "saved_circuits")
    ).resolve()
    CORS_ORIGINS: List[str] = [
        origin.strip()
        for origin in os.environ.get(
            "QUANTUMSIM_CORS_ORIGINS",
            "http://localhost:3000,http://localhost:5173,http://127.0.0.1:5173",
        ).split(",")
        if origin.strip()
    ]
    DEBUG: bool = os.environ.get("FLASK_DEBUG", "0") == "1"
    HOST: str = os.environ.get("QUANTUMSIM_HOST", "127.0.0.1")
    PORT: int = int(os.environ.get("QUANTUMSIM_PORT", "5000"))
    MAX_CONTENT_LENGTH: int = int(
        os.environ.get("QUANTUMSIM_MAX_CONTENT_LENGTH", str(2 * 1024 * 1024))
    )  # 2 MB is generous for a <=4-qubit circuit's JSON.


# ==========================================================================
# JSON-safety helpers (response layer only)
# ==========================================================================
def _json_safe(value: Any) -> Any:
    """Recursively converts a value into a plain-JSON-safe structure.

    This is a defense-in-depth pass applied to outgoing API *responses*
    only. Every simulator module this server calls already returns
    JSON-safe output for its own domain (e.g. ``StateVector.to_dict()``
    encodes complex amplitudes as ``{"re": ..., "im": ...}``,
    ``QuantumSimulator.export_results()`` builds a plain dict). This
    helper exists purely to guard against a stray NumPy scalar/array,
    tuple, or raw Python ``complex`` slipping through -- it never
    re-derives or re-computes anything quantum-mechanical.

    Args:
        value: Any response value.

    Returns:
        An equivalent value built only from ``dict``, ``list``, ``str``,
        ``int``, ``float``, ``bool``, and ``None``.
    """
    import numpy as np  # local import: numpy is not otherwise a server.py dependency

    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, complex):
        return {"re": value.real, "im": value.imag}
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    return value


# ==========================================================================
# Response helpers
# ==========================================================================
def _success(data: Any = None, *, status: int = 200) -> Tuple[Response, int]:
    """Builds a ``{"success": true, "data": {...}}`` JSON response.

    Args:
        data: The payload to return under the ``"data"`` key. Passed
            through :func:`_json_safe` first.
        status: HTTP status code.

    Returns:
        A ``(Response, status)`` tuple, as expected by Flask view
        functions.
    """
    payload = {"success": True, "data": _json_safe(data) if data is not None else {}}
    return jsonify(payload), status


def _error(
    message: str, *, status: int = 400, details: Optional[Any] = None
) -> Tuple[Response, int]:
    """Builds a ``{"success": false, "error": "...", "details": "..."}`` response.

    Args:
        message: Short, user-facing error summary.
        status: HTTP status code.
        details: Optional additional context (e.g. a validation message).
            Omitted from the payload entirely when ``None``, and never
            used to carry a raw stack trace.

    Returns:
        A ``(Response, status)`` tuple, as expected by Flask view
        functions.
    """
    payload: Dict[str, Any] = {"success": False, "error": message}
    if details is not None:
        payload["details"] = _json_safe(details)
    return jsonify(payload), status


def _get_json_body() -> Dict[str, Any]:
    """Parses the current request's JSON body into a plain dict.

    Returns:
        The parsed JSON object.

    Raises:
        ValueError: If the request has no body, the body is not valid
            JSON, or it does not decode to a JSON object (e.g. it is a
            bare list or string).
    """
    data = request.get_json(silent=True)
    if data is None:
        raise ValueError("Request body must be valid JSON.")
    if not isinstance(data, dict):
        raise ValueError("Request body must be a JSON object.")
    return data


# ==========================================================================
# Circuit -> QuantumSimulator operation adapter
# ==========================================================================
def _circuit_operations_for_engine(circuit: Circuit) -> List[Dict[str, Any]]:
    """Reshapes ``circuit.operations`` into the shape ``QuantumSimulator``
    expects for each operation.

    ``QuantumSimulator.load_circuit`` accepts several duck-typed
    per-operation shapes (see its own docstring / ``_unpack_raw_operation``),
    among them a mapping with ``"gate"``, ``"targets"``, ``"controls"``,
    and a ``"params"`` dict holding ``"theta"``. That is *not* quite the
    same shape ``simulator.circuit.CircuitOperation`` exposes on itself
    (``gate_name`` rather than ``gate``, a bare ``theta`` rather than
    ``params["theta"]``), so passing a ``Circuit`` straight through does
    not line up with either module's naming.

    This helper performs a pure, mechanical reshaping of already-validated
    operation data from one accepted representation to another -- it
    contains no gate logic, no validation rules, and no quantum math of
    its own; every field it reads/writes is copied verbatim from
    ``CircuitOperation``.

    Args:
        circuit: The circuit whose operations should be reshaped.

    Returns:
        A list of per-operation dicts, one of the shapes
        ``QuantumSimulator.load_circuit`` already accepts.
    """
    return [
        {
            "gate": operation.gate_name,
            "targets": list(operation.targets),
            "controls": list(operation.controls),
            "params": {"theta": operation.theta} if operation.theta is not None else {},
        }
        for operation in circuit.operations
    ]


def _load_circuit_into_engine(engine: QuantumSimulator, circuit: Circuit) -> None:
    """Loads a validated ``Circuit`` into a ``QuantumSimulator`` instance.

    Args:
        engine: The simulator to load the circuit into.
        circuit: The circuit to run, as already constructed by
            ``save_load.circuit_from_dict``.

    Raises:
        InvalidCircuitError: If the circuit has no operations, or fails
            the engine's own structural validation.
        UnsupportedGateError: If an operation references a gate the
            engine cannot resolve.
    """
    engine.load_circuit(
        {
            "num_qubits": circuit.num_qubits,
            "operations": _circuit_operations_for_engine(circuit),
        }
    )


# ==========================================================================
# Saved-circuit filename handling (path-traversal protection)
# ==========================================================================
def _resolve_saved_circuit_path(save_dir: Path, raw_filename: Any) -> Path:
    """Sanitizes a client-supplied filename into a safe path under ``save_dir``.

    Client-supplied filenames are never trusted as raw filesystem paths.
    This function strips directory separators and unsafe characters via
    :func:`werkzeug.utils.secure_filename`, enforces a ``.json``
    extension, and then verifies the resulting absolute path is actually
    contained within ``save_dir`` before returning it -- rejecting any
    input that would otherwise escape the saved-circuits directory (path
    traversal).

    Args:
        save_dir: The server's configured saved-circuits directory.
        raw_filename: The untrusted filename supplied by the client.

    Returns:
        An absolute path under ``save_dir``, safe to pass to
        ``simulator.save_load.save_circuit`` / ``load_circuit``.

    Raises:
        ValueError: If ``raw_filename`` is missing, empty, sanitizes to
            an empty string, or would resolve outside ``save_dir``.
    """
    if not isinstance(raw_filename, str) or not raw_filename.strip():
        raise ValueError("'filename' must be a non-empty string.")

    # Reject traversal segments up front, before any sanitization, so a
    # confusing input like "../../etc/passwd" fails loudly rather than
    # silently collapsing to a same-looking-but-different safe name.
    if ".." in Path(raw_filename).parts:
        raise ValueError("'filename' must not contain path traversal segments.")

    safe_name = secure_filename(raw_filename)
    if not safe_name:
        raise ValueError(f"'{raw_filename}' is not a valid filename.")
    if not safe_name.lower().endswith(".json"):
        safe_name = f"{safe_name}.json"

    save_root = save_dir.resolve()
    candidate = (save_root / safe_name).resolve()

    try:
        candidate.relative_to(save_root)
    except ValueError as exc:
        raise ValueError("Resolved filename escapes the saved-circuits directory.") from exc

    return candidate


# ==========================================================================
# Exception -> HTTP status translation
# ==========================================================================
#: Ordered (most specific first) mapping of exception types to the HTTP
#: status code they should produce. Anything not covered here falls
#: through to a generic 500 in :func:`_exception_response`.
_CLIENT_ERROR_TYPES: Tuple[type, ...] = (
    InvalidCircuitDataError,  # also covers UnsupportedSchemaVersionError
    CircuitError,
    InvalidCircuitError,
    UnsupportedGateError,
    SimulatorInvalidQubitError,
    CircuitNotLoadedError,
    SamplingError,
    MeasurementError,
    ValueError,
)

#: Exceptions that indicate a server/runtime failure rather than bad
#: client input -- inputs already passed validation by the time these
#: can be raised, so a 500 (not a 400) is the correct status.
_SERVER_ERROR_TYPES: Tuple[type, ...] = (
    SimulationError,
    SaveLoadError,
)


def _exception_response(exc: Exception) -> Tuple[Response, int]:
    """Translates a caught exception into a consistent JSON error response.

    Client-input problems (malformed circuit data, unknown gates, bad
    qubit indices, invalid request shape, ...) are reported as ``400``
    with the exception's message as ``details``. Anything that indicates
    a server-side/runtime failure is logged in full server-side and
    reported to the client as a generic, detail-free ``500`` -- never
    leaking an internal stack trace over the wire.

    Args:
        exc: The exception raised while handling a request.

    Returns:
        A ``(Response, status)`` tuple.
    """
    if isinstance(exc, _CLIENT_ERROR_TYPES):
        logger.info("Rejected request (%s): %s", type(exc).__name__, exc)
        return _error("Invalid request.", status=400, details=str(exc))

    if isinstance(exc, _SERVER_ERROR_TYPES):
        logger.exception("Server-side failure while processing request: %s", exc)
        return _error("Internal server error.", status=500)

    logger.exception("Unexpected error while processing request: %s", exc)
    return _error("Internal server error.", status=500)


# ==========================================================================
# Application factory
# ==========================================================================
def create_app(
    *,
    save_dir: Optional[Union[str, Path]] = None,
    cors_origins: Optional[List[str]] = None,
) -> Flask:
    """Builds and configures the QuantumSim Flask application.

    Using a factory (rather than a module-level ``app``) keeps the server
    easy to test: a test can pass an isolated ``save_dir`` (e.g. a
    pytest ``tmp_path``) instead of touching the real saved-circuits
    directory on disk.

    Args:
        save_dir: Directory saved circuits are written to / read from.
            Defaults to :attr:`Config.SAVE_DIR`. Created if it does not
            already exist.
        cors_origins: Allowed CORS origins for the frontend. Defaults to
            :attr:`Config.CORS_ORIGINS`.

    Returns:
        A configured, ready-to-run :class:`flask.Flask` application.
    """
    resolved_save_dir = Path(save_dir).resolve() if save_dir is not None else Config.SAVE_DIR
    resolved_save_dir.mkdir(parents=True, exist_ok=True)
    resolved_cors_origins = cors_origins if cors_origins is not None else Config.CORS_ORIGINS

    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = Config.MAX_CONTENT_LENGTH
    app.config["JSON_SORT_KEYS"] = False
    # Exposed on the app so routes/tests can reach the *effective*
    # save directory without re-reading environment variables.
    app.config["QUANTUMSIM_SAVE_DIR"] = resolved_save_dir

    if CORS is not None:
        CORS(app, origins=resolved_cors_origins, supports_credentials=False)
    else:  # pragma: no cover - exercised only when flask-cors isn't installed
        logger.warning(
            "flask_cors is not installed; CORS headers will not be set. "
            "Install it with `pip install flask-cors` for frontend access."
        )

    _register_logging_hooks(app)
    _register_error_handlers(app)
    _register_routes(app, resolved_save_dir)

    return app


def _register_logging_hooks(app: Flask) -> None:
    """Registers request-timing/access logging hooks on ``app``.

    Logs method, path, status code, and duration for every request.
    Deliberately does not log request bodies (which may contain a full
    circuit's worth of data) to avoid noisy/unbounded log output.

    Args:
        app: The Flask application to instrument.
    """

    @app.before_request
    def _start_timer() -> None:
        g.request_start_time = time.monotonic()

    @app.after_request
    def _log_request(response: Response) -> Response:
        started = getattr(g, "request_start_time", None)
        duration_ms = (time.monotonic() - started) * 1000 if started is not None else -1.0
        logger.info(
            "%s %s -> %s (%.1f ms)",
            request.method,
            request.path,
            response.status_code,
            duration_ms,
        )
        return response


def _register_error_handlers(app: Flask) -> None:
    """Registers consistent JSON error handlers for framework-level errors.

    Covers cases that never reach a view function's own try/except (e.g.
    an unknown route, a disallowed HTTP method, or a request body over
    ``MAX_CONTENT_LENGTH``), plus a last-resort catch-all so any truly
    unexpected failure still returns the standard error shape instead of
    Flask's default HTML error page.

    Args:
        app: The Flask application to register handlers on.
    """

    @app.errorhandler(404)
    def _handle_not_found(_exc: Exception) -> Tuple[Response, int]:
        return _error("Resource not found.", status=404)

    @app.errorhandler(405)
    def _handle_method_not_allowed(_exc: Exception) -> Tuple[Response, int]:
        return _error("Method not allowed.", status=405)

    @app.errorhandler(413)
    def _handle_payload_too_large(_exc: Exception) -> Tuple[Response, int]:
        return _error("Request body too large.", status=413)

    @app.errorhandler(Exception)
    def _handle_unexpected_error(exc: Exception) -> Tuple[Response, int]:
        logger.exception("Unhandled exception reached the top-level handler: %s", exc)
        return _error("Internal server error.", status=500)


def _register_routes(app: Flask, save_dir: Path) -> None:
    """Registers every QuantumSim API route on ``app``.

    Args:
        app: The Flask application to register routes on.
        save_dir: The effective saved-circuits directory for this app
            instance (see :func:`create_app`).
    """

    @app.route("/", methods=["GET"])
    def health() -> Tuple[Response, int]:
        """Health/status check.

        Returns:
            200 with basic service metadata. Used by the frontend (and
            deployment tooling) to confirm the API is reachable.
        """
        return _success(
            {
                "status": "ok",
                "service": "QuantumSim API",
                "simulator_version": getattr(simulator_package, "__version__", "unknown"),
                "max_qubits": QuantumSimulator.MAX_QUBITS,
            }
        )

    @app.route("/ui", methods=["GET"])
    @app.route("/app", methods=["GET"])
    def serve_ui() -> Response:
        """Serves the interactive web interface."""
        from flask import send_file
        root_dir = Path(__file__).resolve().parent.parent
        index_path = root_dir / "index.html"
        if not index_path.is_file():
            return _error("index.html not found.", status=404)[0]
        return send_file(index_path)


    @app.route("/api/circuit/simulate", methods=["POST"])
    def simulate_circuit() -> Tuple[Response, int]:
        """Builds a circuit from the request body, runs it, and returns results.

        Expected JSON body::

            {
                "circuit": {<schema accepted by save_load.circuit_from_dict>},
                "shots": <int, optional>,
                "seed": <int, optional>,
                "include_history": <bool, optional, default false>
            }

        Returns:
            200 with ``data`` shaped like
            ``QuantumSimulator.export_results()`` (statevector,
            amplitudes, probabilities, statistics, circuit_summary, and
            -- only if requested -- history), plus a ``counts`` key when
            ``shots`` was supplied.
            400 for malformed/invalid circuit data, an unknown gate, an
            out-of-range qubit index, or invalid ``shots``/``seed``.
            500 if execution fails unexpectedly after validation passed.
        """
        try:
            body = _get_json_body()
            if "circuit" not in body:
                raise ValueError("Request body must include a 'circuit' field.")

            import sys
            cfd = getattr(sys.modules.get("server"), "circuit_from_dict", circuit_from_dict)
            circuit: Circuit = cfd(body["circuit"])


            engine = QuantumSimulator(circuit.num_qubits)
            _load_circuit_into_engine(engine, circuit)
            engine.run()

            results = engine.export_results()
            if not bool(body.get("include_history", False)):
                results.pop("history", None)

            shots = body.get("shots")
            if shots is not None:
                if isinstance(shots, bool) or not isinstance(shots, int):
                    raise ValueError("'shots' must be an integer.")
                seed = body.get("seed")
                if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
                    raise ValueError("'seed' must be an integer.")
                has_measure = any(op.gate_name.upper() in ("MEASURE", "M", "MEASUREMENT") for op in circuit.operations)
                if has_measure and shots > 0:
                    counts = {}
                    for s in range(shots):
                        sim_shot = QuantumSimulator(circuit.num_qubits)
                        _load_circuit_into_engine(sim_shot, circuit)
                        sim_shot.run()
                        dominant = sim_shot.statistics()["dominant_state"]
                        counts[dominant] = counts.get(dominant, 0) + 1
                    results["counts"] = counts
                else:
                    results["counts"] = sample_state(engine.current_state(), shots, seed=seed)

            results["bloch"] = [engine.bloch_data(q) for q in range(circuit.num_qubits)]
            results["state_plot"] = engine.state_plot().to_dict()

            return _success(results)
        except Exception as exc:  # noqa: BLE001 - translated centrally below
            return _exception_response(exc)

    @app.route("/api/circuit/save", methods=["POST"])
    def save_circuit_endpoint() -> Tuple[Response, int]:
        """Validates and saves a circuit under the server's save directory.

        Expected JSON body::

            {"circuit": {...}, "filename": "my_circuit.json"}

        Returns:
            201 with the saved filename and basic circuit metadata.
            400 for malformed circuit data or an invalid/unsafe filename.
            500 if the file cannot be written.
        """
        try:
            body = _get_json_body()
            if "circuit" not in body:
                raise ValueError("Request body must include a 'circuit' field.")
            if "filename" not in body:
                raise ValueError("Request body must include a 'filename' field.")

            circuit = circuit_from_dict(body["circuit"])
            destination = _resolve_saved_circuit_path(save_dir, body["filename"])

            save_circuit(circuit, destination)

            return _success(
                {
                    "filename": destination.name,
                    "num_qubits": circuit.num_qubits,
                    "gate_count": circuit.gate_count,
                },
                status=201,
            )
        except Exception as exc:  # noqa: BLE001 - translated centrally below
            return _exception_response(exc)

    @app.route("/api/circuit/load", methods=["POST"])
    def load_circuit_endpoint() -> Tuple[Response, int]:
        """Loads a previously saved circuit by filename.

        Expected JSON body::

            {"filename": "my_circuit.json"}

        Returns:
            200 with the loaded circuit's dict representation (as
            returned by ``save_load.circuit_to_dict``).
            400 for an invalid/unsafe filename.
            404 if no file with that name exists.
            400 if the file exists but its contents are malformed.
            500 for an unexpected read failure.
        """
        try:
            body = _get_json_body()
            if "filename" not in body:
                raise ValueError("Request body must include a 'filename' field.")

            source = _resolve_saved_circuit_path(save_dir, body["filename"])
            if not source.is_file():
                return _error("Circuit file not found.", status=404, details=source.name)

            circuit = load_circuit(source)
            return _success({"circuit": circuit_to_dict(circuit)})
        except Exception as exc:  # noqa: BLE001 - translated centrally below
            return _exception_response(exc)

    @app.route("/api/circuit/matrix", methods=["POST"])
    def calculate_matrix() -> Tuple[Response, int]:
        """Computes the exact 2^n x 2^n Unitary Transformation Matrix U of a circuit."""
        try:
            data = _get_json_body()

            if "circuit" in data and isinstance(data["circuit"], dict):
                circuit = circuit_from_dict(data["circuit"])
            else:
                num_qubits = int(data.get("numQubits", data.get("num_qubits", 2)))
                raw_ops = data.get("operations", data.get("gates", []))
                norm_ops = []
                for op in raw_ops:
                    if not isinstance(op, dict):
                        continue
                    gname = op.get("gate_name") or op.get("type") or op.get("gate") or ""
                    targets = op.get("targets")
                    if targets is None:
                        targets = [op.get("target")] if "target" in op and op.get("target") is not None else [0]
                    controls = op.get("controls")
                    if controls is None:
                        ctrl = op.get("control")
                        controls = [ctrl] if ctrl is not None and ctrl != op.get("target") else []
                    theta = op.get("theta", None)

                    norm_ops.append({
                        "gate_name": str(gname).upper(),
                        "targets": [int(t) for t in targets],
                        "controls": [int(c) for c in controls],
                        "theta": float(theta) if theta is not None else None,
                    })

                circuit_dict = {
                    "schema_version": 1,
                    "num_qubits": num_qubits,
                    "operations": norm_ops,
                }
                circuit = circuit_from_dict(circuit_dict)

            engine = QuantumSimulator(circuit.num_qubits)
            if circuit.operations:
                _load_circuit_into_engine(engine, circuit)
                engine.run()

            return _success(engine.compute_unitary())
        except Exception as exc:  # noqa: BLE001
            return _exception_response(exc)

    @app.route("/api/circuit/analyze", methods=["POST"])
    def analyze_circuit_endpoint() -> Tuple[Response, int]:
        """AI-assisted and deterministic circuit analysis endpoint using simulator.analyzer."""
        try:
            body = _get_json_body()
            if "circuit" not in body:
                raise ValueError("Request body must include a 'circuit' field.")
            import sys
            cfd = getattr(sys.modules.get("server"), "circuit_from_dict", circuit_from_dict)
            circuit = cfd(body["circuit"])
            from simulator.analyzer import analyze_circuit as run_analyzer
            from simulator.health_report import HealthReport
            use_ai = bool(body.get("use_ai", False))
            analysis_result = run_analyzer(circuit, use_ai=use_ai)
            report = HealthReport.from_analysis(analysis_result)
            return _success(report.to_dict())
        except Exception as exc:  # noqa: BLE001
            return _exception_response(exc)

    @app.route("/api/circuit/optimize", methods=["POST"])
    def optimize_circuit_endpoint() -> Tuple[Response, int]:
        """Circuit optimization endpoint using simulator.optimizer."""
        try:
            body = _get_json_body()
            if "circuit" not in body:
                raise ValueError("Request body must include a 'circuit' field.")
            import sys
            cfd = getattr(sys.modules.get("server"), "circuit_from_dict", circuit_from_dict)
            circuit = cfd(body["circuit"])
            from simulator.optimizer import CircuitOptimizer
            optimizer = CircuitOptimizer()
            opt_result = optimizer.optimize(circuit)
            return _success(opt_result.to_dict())
        except Exception as exc:  # noqa: BLE001
            return _exception_response(exc)

    @app.route("/api/circuit/export", methods=["POST"])
    def export_code_endpoint() -> Tuple[Response, int]:
        """Export circuit to Qiskit or Python code using simulator.code_generater."""
        try:
            body = _get_json_body()
            if "circuit" not in body:
                raise ValueError("Request body must include a 'circuit' field.")
            import sys
            cfd = getattr(sys.modules.get("server"), "circuit_from_dict", circuit_from_dict)
            circuit = cfd(body["circuit"])
            from simulator.code_generater import CodeGenerator
            lang = str(body.get("language", "python")).lower()
            if lang in ["qiskit", "python", "qiskit_python"]:
                lang = "python"
            generator = CodeGenerator(language=lang)
            code_res = generator.generate(circuit, include_measurement=body.get("include_measurement", True))
            return _success(code_res.to_dict())
        except Exception as exc:  # noqa: BLE001
            return _exception_response(exc)


# ==========================================================================
# Entry point
# ==========================================================================
if __name__ == "__main__":
    logging.basicConfig(
        level=os.environ.get("QUANTUMSIM_LOG_LEVEL", "INFO"),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    application = create_app()
    application.run(host=Config.HOST, port=Config.PORT, debug=Config.DEBUG)
