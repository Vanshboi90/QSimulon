"""save_load.py

Circuit persistence (save/load) layer for QuantumSim.

This module is the single place in QuantumSim responsible for turning a
:class:`simulator.circuit.Circuit` into JSON-safe data and back again. It
performs **no quantum simulation, visualization, AI analysis, health
reporting, optimization, or code generation** -- it only ever converts a
``Circuit`` to/from a plain, JSON-serializable representation.

Division of responsibility (mirrors the rest of the project):

    * ``circuit.py``     -- owns the *only* representation of a circuit
                             (``Circuit`` / ``CircuitOperation``) and
                             already knows how to validate and serialize
                             itself via :meth:`Circuit.to_dict` /
                             :meth:`Circuit.from_dict`.
    * ``gates.py``        -- the *only* gate registry/lookup table
                              (``get_gate``); this module never builds a
                              second one.
    * ``save_load.py``    -- (this module) wraps ``Circuit.to_dict`` /
                              ``Circuit.from_dict`` with:

          - an explicit, versioned on-disk schema,
          - defensive, field-by-field validation of *untrusted* input
            (a JSON file may have been hand-edited or corrupted) with
            clear, dedicated exceptions instead of raw ``KeyError`` /
            ``TypeError`` / ``ValueError`` leaking out,
          - JSON-safety guarantees (no NumPy scalars, no tuples) so the
            result of :func:`circuit_to_dict` can always be passed
            straight to ``json.dumps`` without a custom encoder,
          - file and JSON-string convenience wrappers.

Why this module reuses ``Circuit.to_dict`` / ``Circuit.from_dict``
--------------------------------------------------------------------
``simulator.circuit.Circuit`` already defines the project's canonical
serialization shape (``schema_version``, ``num_qubits``, ``operations``,
each operation carrying ``gate_name`` / ``targets`` / ``controls`` /
``theta`` / ``step``) and already validates every operation it is asked
to hold (via :meth:`Circuit.add_gate`, which resolves gate names through
``gates.get_gate`` and enforces qubit-range / duplicate / parameter
rules). Duplicating that logic here would create a second, competing
notion of what a valid circuit looks like. Instead:

    * :func:`circuit_to_dict` calls :meth:`Circuit.to_dict` and then only
      does the extra, save/load-specific work of guaranteeing the result
      is plain-JSON-safe (recursively converting any stray NumPy scalar
      types).
    * :func:`circuit_from_dict` performs *its own* front-line validation
      of the untrusted top-level JSON shape (missing keys, wrong types,
      unsupported schema version -- things ``Circuit`` itself has no
      reason to know how to diagnose), and then rebuilds the circuit
      operation-by-operation via :meth:`Circuit.add_gate`, translating
      any :class:`~simulator.circuit.CircuitError` raised by that call
      into an :class:`InvalidCircuitDataError` with operation-level
      context (which operation, and why).

Security
--------
This module never uses ``eval``, ``exec``, or ``pickle``, and never
deserializes arbitrary Python objects. The only data accepted from a
file or JSON string is the explicit schema documented on
:func:`circuit_from_dict`: a small tree of dicts/lists/str/int/float/
bool/``None``. Loading a circuit never executes it -- :func:`load_circuit`
/ :func:`load_circuit_json` / :func:`circuit_from_dict` only ever
*construct* a :class:`~simulator.circuit.Circuit` object; running it is
left entirely to the caller (e.g. via ``simulator.simulator.QuantumSimulator``).

Typical usage example::

    from simulator.circuit import Circuit
    from simulator.save_load import save_circuit, load_circuit

    circuit = Circuit(2)
    circuit.h(0)
    circuit.cnot(0, 1)

    save_circuit(circuit, "bell_pair.json")
    restored = load_circuit("bell_pair.json")
    assert restored.to_dict() == circuit.to_dict()
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Mapping, Union

import numpy as np

from simulator.circuit import (
    Circuit,
    CircuitError,
    DuplicateQubitError,
    InvalidGateError,
    InvalidQubitError,
    MissingParameterError,
)

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

__all__ = [
    "SaveLoadError",
    "InvalidCircuitDataError",
    "UnsupportedSchemaVersionError",
    "SCHEMA_VERSION",
    "save_circuit",
    "load_circuit",
    "circuit_to_dict",
    "circuit_from_dict",
    "save_circuit_json",
    "load_circuit_json",
]


# ==========================================================================
# Schema
# ==========================================================================
#: The only on-disk/wire schema version this module currently understands.
#: Matches :attr:`simulator.circuit.Circuit.SCHEMA_VERSION` today, but is
#: kept as an independent constant since save_load.py's compatibility
#: promise (what it will *load*) is a separate concern from Circuit's own
#: internal serialization version.
SCHEMA_VERSION: int = 1

#: Top-level keys every serialized circuit must contain.
_REQUIRED_TOP_LEVEL_FIELDS: tuple = ("schema_version", "num_qubits", "operations")

#: Keys every serialized operation must contain. ``controls`` and
#: ``theta`` are optional (default to ``[]`` / ``None``), matching
#: ``CircuitOperation.to_dict()``'s own shape.
_REQUIRED_OPERATION_FIELDS: tuple = ("gate_name", "targets")


# ==========================================================================
# Exceptions
# ==========================================================================
class SaveLoadError(Exception):
    """Base exception for every error raised by :mod:`save_load`.

    Catching just this one type is sufficient to cover every failure mode
    of saving, loading, or converting a circuit -- missing files, invalid
    JSON, and malformed circuit data all surface as (a subclass of) this.
    """


class InvalidCircuitDataError(SaveLoadError):
    """Raised when serialized circuit data is malformed.

    Covers: missing/invalid top-level fields, a non-list ``operations``
    value, a malformed individual operation (missing ``gate_name``/
    ``targets``, wrong types, non-integer qubit indices), an unknown gate
    name, an out-of-range or duplicate qubit index, a missing ``theta``
    for a parameterized gate, or an unexpected ``theta`` supplied for a
    non-parameterized gate.
    """


class UnsupportedSchemaVersionError(InvalidCircuitDataError):
    """Raised when ``schema_version`` is not one this module can load.

    A subclass of :class:`InvalidCircuitDataError` (not a sibling) so
    callers that only catch the parent still handle this case; the
    dedicated subclass exists for callers that specifically want to
    detect "this file is from a newer/older, unsupported version" and
    react differently (e.g. prompt for a migration tool).
    """


# ==========================================================================
# JSON-safety helpers
# ==========================================================================
def _json_safe(value: Any) -> Any:
    """Recursively converts ``value`` into a plain-JSON-safe structure.

    ``Circuit.to_dict()`` already returns plain ``dict``/``list``/``str``/
    ``int``/``float``/``None`` values for every field it controls, but a
    caller may have constructed a circuit using NumPy scalar types (e.g.
    ``circuit.h(np.int64(0))`` or ``circuit.rx(0, np.float64(1.57))``),
    which ``json.dumps`` cannot serialize without a custom encoder. This
    helper walks the structure once and converts any such stray NumPy
    scalar/array into the equivalent built-in Python type, so the output
    of :func:`circuit_to_dict` is always safe to pass directly to
    ``json.dumps`` with no encoder.

    Args:
        value: Any JSON-like value (possibly containing NumPy scalars).

    Returns:
        An equivalent value built only from ``dict``, ``list``, ``str``,
        ``int``, ``float``, ``bool``, and ``None``.
    """
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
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
# Circuit -> dict
# ==========================================================================
def circuit_to_dict(circuit: Circuit) -> Dict[str, Any]:
    """Converts a :class:`~simulator.circuit.Circuit` into JSON-safe data.

    Reuses :meth:`Circuit.to_dict` for the actual serialization shape
    (``schema_version``, ``num_qubits``, ``operations``) and only adds
    the guarantee that every value in the result is JSON-safe (no NumPy
    scalars, no tuples -- see :func:`_json_safe`). Never mutates
    ``circuit``.

    Args:
        circuit: The circuit to serialize.

    Returns:
        A dictionary that can be passed directly to ``json.dumps`` with
        no custom encoder.

    Raises:
        InvalidCircuitDataError: If ``circuit`` is not a
            :class:`~simulator.circuit.Circuit` instance.
        SaveLoadError: If serialization otherwise fails unexpectedly.
    """
    if not isinstance(circuit, Circuit):
        raise InvalidCircuitDataError(
            f"circuit must be a simulator.circuit.Circuit instance, got "
            f"{type(circuit).__name__}."
        )

    try:
        raw = circuit.to_dict()
    except Exception as exc:  # noqa: BLE001 - re-raised with context below
        raise SaveLoadError(f"Failed to serialize circuit: {exc}") from exc

    return _json_safe(raw)


# ==========================================================================
# dict -> Circuit
# ==========================================================================
def circuit_from_dict(data: Mapping[str, Any]) -> Circuit:
    """Reconstructs a :class:`~simulator.circuit.Circuit` from saved data.

    Performs its own front-line validation of the untrusted top-level
    shape (missing keys, wrong types, unsupported schema version), then
    rebuilds the circuit operation-by-operation via
    :meth:`Circuit.add_gate` -- reusing ``Circuit``'s own gate-name /
    qubit-range / parameter validation rather than re-implementing it.
    Always returns a brand-new ``Circuit``; never mutates ``data``.

    Args:
        data: A mapping produced by :func:`circuit_to_dict` (or matching
            its schema): ``{"schema_version": 1, "num_qubits": <int>,
            "operations": [{"gate_name": <str>, "targets": [<int>, ...],
            "controls": [<int>, ...], "theta": <float | null>}, ...]}``.

    Returns:
        A new, populated :class:`~simulator.circuit.Circuit`.

    Raises:
        InvalidCircuitDataError: If ``data`` is not a mapping, is missing
            a required field, has a field of the wrong type, or contains
            a malformed/invalid operation (unknown gate, bad qubit index,
            duplicate qubit, missing/unexpected ``theta``, etc.).
        UnsupportedSchemaVersionError: If ``schema_version`` is present
            and well-typed but not a version this module supports.
    """
    if not isinstance(data, Mapping):
        raise InvalidCircuitDataError(
            f"Circuit data must be a mapping/object, got {type(data).__name__}."
        )

    for field_name in _REQUIRED_TOP_LEVEL_FIELDS:
        if field_name not in data:
            raise InvalidCircuitDataError(
                f"Circuit data is missing required field '{field_name}'."
            )

    _validate_schema_version(data["schema_version"])
    num_qubits = _validate_num_qubits_field(data["num_qubits"])
    operations = data["operations"]

    if not isinstance(operations, list):
        raise InvalidCircuitDataError(
            f"'operations' must be a list, got {type(operations).__name__}."
        )

    try:
        circuit = Circuit(num_qubits)
    except ValueError as exc:
        raise InvalidCircuitDataError(f"Invalid 'num_qubits': {exc}") from exc

    for index, raw_operation in enumerate(operations):
        _add_operation_from_dict(circuit, index, raw_operation)

    logger.debug(
        "circuit_from_dict reconstructed a %d-qubit circuit with %d operation(s).",
        num_qubits,
        len(operations),
    )
    return circuit


def _validate_schema_version(schema_version: Any) -> None:
    """Validates the ``schema_version`` field of saved circuit data.

    Args:
        schema_version: The raw value found at ``data["schema_version"]``.

    Raises:
        InvalidCircuitDataError: If ``schema_version`` is not an ``int``.
        UnsupportedSchemaVersionError: If it is an ``int`` but not
            :data:`SCHEMA_VERSION`.
    """
    if isinstance(schema_version, bool) or not isinstance(schema_version, int):
        raise InvalidCircuitDataError(
            f"'schema_version' must be an int, got "
            f"{type(schema_version).__name__}."
        )
    if schema_version != SCHEMA_VERSION:
        raise UnsupportedSchemaVersionError(
            f"Unsupported schema_version {schema_version!r}; this version "
            f"of save_load.py only supports schema_version={SCHEMA_VERSION}."
        )


def _validate_num_qubits_field(num_qubits: Any) -> int:
    """Validates the ``num_qubits`` field of saved circuit data.

    Args:
        num_qubits: The raw value found at ``data["num_qubits"]``.

    Returns:
        ``num_qubits``, unchanged, if it is a plain ``int``.

    Raises:
        InvalidCircuitDataError: If ``num_qubits`` is not a plain ``int``
            (``bool`` is rejected too, since it is a subclass of ``int``
            in Python but never a semantically valid qubit count).
    """
    if isinstance(num_qubits, bool) or not isinstance(num_qubits, int):
        raise InvalidCircuitDataError(
            f"'num_qubits' must be an int, got {type(num_qubits).__name__}."
        )
    return num_qubits


def _add_operation_from_dict(circuit: Circuit, index: int, raw_operation: Any) -> None:
    """Validates and appends a single saved operation onto ``circuit``.

    Args:
        circuit: The circuit being reconstructed; mutated in place by
            appending the validated operation.
        index: Position of ``raw_operation`` within the saved
            ``operations`` list, used only for error messages.
        raw_operation: The raw, untrusted operation data.

    Raises:
        InvalidCircuitDataError: If ``raw_operation`` is not a mapping,
            is missing a required field, has a field of the wrong type,
            or fails :meth:`Circuit.add_gate`'s own validation (unknown
            gate, bad qubit index, duplicate qubit, missing/unexpected
            ``theta``).
    """
    if not isinstance(raw_operation, Mapping):
        raise InvalidCircuitDataError(
            f"Operation #{index} must be an object/mapping, got "
            f"{type(raw_operation).__name__}."
        )

    for field_name in _REQUIRED_OPERATION_FIELDS:
        if field_name not in raw_operation:
            raise InvalidCircuitDataError(
                f"Operation #{index} is missing required field '{field_name}'."
            )

    gate_name = raw_operation["gate_name"]
    if not isinstance(gate_name, str) or not gate_name.strip():
        raise InvalidCircuitDataError(
            f"Operation #{index}: 'gate_name' must be a non-empty string, "
            f"got {gate_name!r}."
        )

    targets = _validate_qubit_list(raw_operation["targets"], field_name="targets", op_index=index)
    controls = _validate_qubit_list(
        raw_operation.get("controls", []), field_name="controls", op_index=index
    )
    theta = _validate_theta_field(raw_operation.get("theta"), op_index=index)

    try:
        circuit.add_gate(gate_name=gate_name, targets=targets, controls=controls, theta=theta)
    except (InvalidGateError, InvalidQubitError, DuplicateQubitError, MissingParameterError) as exc:
        raise InvalidCircuitDataError(f"Operation #{index}: {exc}") from exc
    except CircuitError as exc:  # pragma: no cover - defensive catch-all
        raise InvalidCircuitDataError(f"Operation #{index}: {exc}") from exc


def _validate_qubit_list(value: Any, *, field_name: str, op_index: int) -> List[int]:
    """Validates a ``targets``/``controls`` field as a list of qubit ints.

    Args:
        value: The raw value to validate.
        field_name: ``"targets"`` or ``"controls"``, used only for error
            messages.
        op_index: Index of the owning operation, used only for error
            messages.

    Returns:
        ``value``, unchanged, as a plain ``List[int]``.

    Raises:
        InvalidCircuitDataError: If ``value`` is not a list, or contains
            a non-integer entry.
    """
    if not isinstance(value, list):
        raise InvalidCircuitDataError(
            f"Operation #{op_index}: '{field_name}' must be a list, got "
            f"{type(value).__name__}."
        )
    for entry in value:
        if isinstance(entry, bool) or not isinstance(entry, int):
            raise InvalidCircuitDataError(
                f"Operation #{op_index}: '{field_name}' must contain only "
                f"integer qubit indices, got {entry!r} "
                f"({type(entry).__name__})."
            )
    return list(value)


def _validate_theta_field(value: Any, *, op_index: int) -> Union[float, None]:
    """Validates an operation's ``theta`` field.

    Args:
        value: The raw ``theta`` value (``None`` when the key is absent).
        op_index: Index of the owning operation, used only for error
            messages.

    Returns:
        ``None``, or ``value`` as a plain ``float``.

    Raises:
        InvalidCircuitDataError: If ``value`` is present but is neither
            ``None`` nor a plain ``int``/``float``.
    """
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InvalidCircuitDataError(
            f"Operation #{op_index}: 'theta' must be a number or null, "
            f"got {value!r} ({type(value).__name__})."
        )
    return float(value)


# ==========================================================================
# JSON string convenience wrappers
# ==========================================================================
def save_circuit_json(circuit: Circuit, *, indent: int = 2) -> str:
    """Serializes a circuit directly to a JSON string (no file I/O).

    Args:
        circuit: The circuit to serialize.
        indent: Indentation level passed to ``json.dumps``, for stable,
            human-readable, deterministic output. Defaults to ``2``.

    Returns:
        A JSON string equivalent to
        ``json.dumps(circuit_to_dict(circuit), indent=indent)``.

    Raises:
        InvalidCircuitDataError: See :func:`circuit_to_dict`.
        SaveLoadError: See :func:`circuit_to_dict`.
    """
    payload = circuit_to_dict(circuit)
    return json.dumps(payload, indent=indent, sort_keys=False)


def load_circuit_json(json_text: str) -> Circuit:
    """Reconstructs a circuit directly from a JSON string (no file I/O).

    Args:
        json_text: JSON text, as produced by :func:`save_circuit_json`
            (or matching the schema documented on
            :func:`circuit_from_dict`).

    Returns:
        A new :class:`~simulator.circuit.Circuit`.

    Raises:
        InvalidCircuitDataError: If ``json_text`` is not valid JSON, or
            decodes to data that fails :func:`circuit_from_dict`'s
            validation.
        UnsupportedSchemaVersionError: See :func:`circuit_from_dict`.
    """
    if not isinstance(json_text, str):
        raise InvalidCircuitDataError(
            f"json_text must be a str, got {type(json_text).__name__}."
        )

    try:
        data = json.loads(json_text)
    except json.JSONDecodeError as exc:
        raise InvalidCircuitDataError(f"Circuit data is not valid JSON: {exc}") from exc

    return circuit_from_dict(data)


# ==========================================================================
# File I/O
# ==========================================================================
def save_circuit(circuit: Circuit, path: Union[str, Path], *, indent: int = 2) -> None:
    """Saves a circuit to a JSON file, in UTF-8, without mutating it.

    Args:
        circuit: The circuit to save.
        path: Destination file path (``str`` or ``pathlib.Path``). Parent
            directories are not created automatically -- the caller is
            expected to have already prepared the destination directory.
        indent: Indentation level used for the JSON output, for stable,
            human-readable, deterministic output. Defaults to ``2``.

    Raises:
        InvalidCircuitDataError: See :func:`circuit_to_dict`.
        SaveLoadError: If the file cannot be written (e.g. the parent
            directory does not exist, or a permissions error occurs).
    """
    payload = circuit_to_dict(circuit)
    destination = Path(path)

    try:
        with destination.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=indent, sort_keys=False)
    except OSError as exc:
        raise SaveLoadError(f"Failed to write circuit to '{path}': {exc}") from exc

    logger.info("Saved circuit (%d qubit(s)) to '%s'.", circuit.num_qubits, destination)


def load_circuit(path: Union[str, Path]) -> Circuit:
    """Loads a circuit previously saved with :func:`save_circuit`.

    Args:
        path: Path to a JSON file, as produced by :func:`save_circuit`
            (or matching the schema documented on
            :func:`circuit_from_dict`). Read as UTF-8.

    Returns:
        A new :class:`~simulator.circuit.Circuit`. The circuit is never
        executed -- only constructed.

    Raises:
        SaveLoadError: If ``path`` does not exist or cannot be read.
        InvalidCircuitDataError: If the file's contents are not valid
            JSON, or decode to data that fails :func:`circuit_from_dict`'s
            validation.
        UnsupportedSchemaVersionError: See :func:`circuit_from_dict`.
    """
    source = Path(path)

    try:
        text = source.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise SaveLoadError(f"Circuit file not found: '{path}'.") from exc
    except OSError as exc:
        raise SaveLoadError(f"Failed to read circuit file '{path}': {exc}") from exc

    circuit = load_circuit_json(text)
    logger.info("Loaded circuit (%d qubit(s)) from '%s'.", circuit.num_qubits, source)
    return circuit
