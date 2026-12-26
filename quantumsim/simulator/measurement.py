"""measurement.py

Quantum measurement operations for QuantumSim.

This module is the single place in QuantumSim where the *Born rule* is
applied. It performs projective measurements (full-register, single-qubit,
and multi-qubit), shot-based sampling, and the standard measurement-derived
quantities (probabilities, expectation values, fidelity, and state overlap).

Design principles (mirrors ``validator.py``):
    * **Measure, never build.** This module does not construct circuits,
      does not apply quantum gates, and contains no frontend/Flask code.
      It only consumes a :class:`~simulator.statevector.StateVector` (or
      two, for fidelity/overlap) that some other layer already prepared.
    * **Collapse via the public StateVector API.** State collapse is
      implemented on top of :meth:`StateVector.apply_unitary` (with
      ``validate=False``, exactly like :class:`~simulator.gate_engine.GateEngine`
      already does for genuine unitary gates) followed by
      :meth:`StateVector.normalize`. Projectors are not unitary, so
      ``validate=False`` is required -- this module is the trusted,
      first-party caller that the ``apply_unitary`` docstring anticipates.
    * **No global mutable state.** Only read-only lookup tables exist at
      module scope.
    * **Fail loudly.** Every invalid input raises one of the custom
      exceptions defined below rather than returning a sentinel value.

Typical usage example:

    from simulator.statevector import StateVector
    from simulator.measurement import measure, sample, expectation_value

    state = StateVector.from_amplitudes([1, 0, 0, 1] / np.sqrt(2))
    result = measure(state, seed=42)
    print(result.bitstring, result.collapsed_state)

    counts = sample(state, shots=1024, seed=42)
    print(counts)  # {"00": 512, "11": 512} (approximately)

    z0z1 = expectation_value(state, "ZZ")
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Union

import numpy as np

from simulator.gates import GATE_REGISTRY
from simulator.statevector import StateVector
from simulator.utils import (
    basis_label,
    binary_index,
    is_power_of_two,
    probability_distribution,
    tensor_product,
    validate_state_vector,
)
from simulator.validator import validate_qubit_index, validate_qubit_indices

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())


# ==========================================================================
# Custom exceptions
# ==========================================================================
class MeasurementError(Exception):
    """Base class for every exception raised by :mod:`measurement`.

    All other exceptions in this module inherit from ``MeasurementError``,
    so callers that don't need fine-grained handling can catch just this
    one type and be confident they've covered every measurement failure.
    """


class InvalidMeasurementError(MeasurementError):
    """Raised when the *inputs* to a measurement operation are invalid.

    Covers ``None`` inputs, wrong types, out-of-range qubit indices, and
    non-normalized state vectors.
    """


class ObservableError(MeasurementError):
    """Raised when an observable passed to :func:`expectation_value` is
    malformed -- wrong length, unknown Pauli symbol, or otherwise not a
    valid tensor-product observable.
    """


class SamplingError(MeasurementError):
    """Raised when :func:`sample` is asked for an invalid number of shots
    (negative, zero, non-integer, or non-finite).
    """


# ==========================================================================
# Pauli operators (reused, not redefined -- sourced from gates.py so the
# single-qubit Z used here for <Z> is byte-for-byte the same matrix used
# by the gate engine for the Z gate).
# ==========================================================================
_PAULI: Dict[str, np.ndarray] = {
    "I": GATE_REGISTRY["I"].matrix,
    "X": GATE_REGISTRY["X"].matrix,
    "Y": GATE_REGISTRY["Y"].matrix,
    "Z": GATE_REGISTRY["Z"].matrix,
}

#: Absolute tolerance used when checking that an expectation value's
#: imaginary part has vanished (as it must for a Hermitian observable).
_IMAG_TOLERANCE: float = 1e-8


# ==========================================================================
# Result containers
# ==========================================================================
@dataclass(frozen=True)
class MeasurementResult:
    """Outcome of a full-register projective measurement.

    Attributes:
        bitstring: The measured computational-basis outcome, e.g. ``"0101"``.
        probabilities: Pre-measurement Born-rule probabilities, keyed by
            ket label (e.g. ``"|0101>"``), as returned by
            :func:`probabilities`.
        collapsed_state: The (renormalized) post-measurement state -- a
            computational basis state consistent with ``bitstring``.
    """

    bitstring: str
    probabilities: "Dict[str, float]"
    collapsed_state: StateVector

    def to_dict(self) -> Dict[str, object]:
        """Convert this result into a JSON-serializable dictionary.

        Returns:
            A dict with keys ``"bitstring"``, ``"probabilities"``, and
            ``"collapsed_state"`` (the latter via
            :meth:`StateVector.to_dict`).

        Example:
            >>> result = measure(StateVector(2), seed=0)
            >>> result.to_dict()["bitstring"]
            '00'
        """
        return {
            "bitstring": self.bitstring,
            "probabilities": dict(self.probabilities),
            "collapsed_state": self.collapsed_state.to_dict(),
        }


@dataclass(frozen=True)
class SamplingResult:
    """Outcome of a shot-based sampling run.

    Attributes:
        counts: Mapping of observed bitstring -> number of times observed.
            Only outcomes with a nonzero count are included.
        shots: Total number of shots requested.
    """

    counts: Dict[str, int]
    shots: int

    def to_dict(self) -> Dict[str, object]:
        """Convert this result into a JSON-serializable dictionary."""
        return {"counts": dict(self.counts), "shots": self.shots}


# ==========================================================================
# Internal validation helpers
# ==========================================================================
def _require_state(state: object, *, name: str = "state") -> StateVector:
    """Validates that ``state`` is a normalized :class:`StateVector`.

    Args:
        state: Candidate object to validate.
        name: Parameter name to use in error messages.

    Returns:
        ``state``, unchanged, for convenient call-site chaining.

    Raises:
        InvalidMeasurementError: If ``state`` is ``None``, is not a
            :class:`StateVector`, or is not normalized / contains
            non-finite amplitudes.
    """
    if state is None:
        raise InvalidMeasurementError(f"{name} must not be None")
    if not isinstance(state, StateVector):
        raise InvalidMeasurementError(
            f"{name} must be a StateVector, got {type(state).__name__}"
        )
    try:
        validate_state_vector(state.amplitudes)
    except ValueError as exc:
        raise InvalidMeasurementError(f"{name} is invalid: {exc}") from exc
    return state


def _require_rng(seed: Optional[int]) -> np.random.Generator:
    """Builds a NumPy random Generator, validating the seed's type.

    Args:
        seed: Either ``None`` (non-deterministic) or a non-negative int
            seed for deterministic, reproducible sampling/measurement.

    Returns:
        A ``numpy.random.Generator`` seeded accordingly.

    Raises:
        InvalidMeasurementError: If ``seed`` is neither ``None`` nor an
            ``int``, or is a negative int.
    """
    if seed is None:
        return np.random.default_rng()
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise InvalidMeasurementError(
            f"seed must be an int or None, got {type(seed).__name__}"
        )
    if seed < 0:
        raise InvalidMeasurementError(f"seed must be non-negative, got {seed}")
    return np.random.default_rng(int(seed))


def _single_qubit_projector(bit: int) -> np.ndarray:
    """Returns the rank-1 projector ``|bit><bit|`` for a single qubit."""
    matrix = np.zeros((2, 2), dtype=complex)
    matrix[bit, bit] = 1.0
    return matrix


def _basis_projector(index: int, dimension: int) -> np.ndarray:
    """Returns the rank-1 projector onto computational basis state ``index``."""
    matrix = np.zeros((dimension, dimension), dtype=complex)
    matrix[index, index] = 1.0
    return matrix


# ==========================================================================
# Collapse (shared, internal-use primitive -- also part of the public API)
# ==========================================================================
def collapse_state(
    state: StateVector,
    outcome: Union[int, str, Sequence[int]],
    qubit_indices: Optional[Sequence[int]] = None,
    *,
    in_place: bool = True,
) -> StateVector:
    """Projects ``state`` onto a measurement outcome and renormalizes it.

    This is the single primitive used internally by :func:`measure`,
    :func:`measure_qubit`, and :func:`measure_qubits` to perform state
    collapse; it is also exposed publicly for callers that already know
    which outcome occurred (e.g. when replaying a recorded measurement).

    Collapse is implemented as a (non-unitary) projector applied through
    :meth:`StateVector.apply_unitary` with ``validate=False``, followed by
    :meth:`StateVector.normalize` -- the same mechanism
    :class:`~simulator.gate_engine.GateEngine` uses to mutate a state, just
    with a projector instead of a unitary gate matrix.

    Args:
        state: The state to collapse.
        outcome: If ``qubit_indices`` is ``None``, the full-register
            outcome: either an ``int`` basis index or a bitstring (e.g.
            ``"0101"``). Otherwise, a sequence of ``0``/``1`` values, one
            per entry of ``qubit_indices``, in the same order.
        qubit_indices: ``None`` to collapse the entire register, or a
            sequence of qubit indices to collapse only those qubits.
        in_place: If ``True`` (default), ``state`` is mutated and
            returned. If ``False``, a copy is collapsed and returned,
            leaving ``state`` untouched.

    Returns:
        The collapsed, renormalized :class:`StateVector`.

    Raises:
        InvalidMeasurementError: If ``state`` is invalid, if a qubit
            index is out of range, or if ``outcome`` is malformed for
            the requested collapse.

    Example:
        >>> s = StateVector.from_amplitudes([1, 1] / np.sqrt(2))
        >>> collapsed = collapse_state(s, outcome=0)
        >>> collapsed.to_ket_notation()
        '1.0|0>'
    """
    _require_state(state)
    target = state if in_place else state.copy()
    num_qubits = target.num_qubits

    if qubit_indices is None:
        if isinstance(outcome, str):
            if len(outcome) != num_qubits or any(b not in "01" for b in outcome):
                raise InvalidMeasurementError(
                    f"outcome bitstring must have length {num_qubits} and "
                    f"contain only '0'/'1', got {outcome!r}"
                )
            index = binary_index(outcome)
        elif isinstance(outcome, (int, np.integer)) and not isinstance(outcome, bool):
            index = int(outcome)
            if not 0 <= index < target.dimension:
                raise InvalidMeasurementError(
                    f"outcome index {index} out of range for dimension "
                    f"{target.dimension}"
                )
        else:
            raise InvalidMeasurementError(
                "outcome must be an int basis index or a bitstring when "
                "qubit_indices is None"
            )

        projector = _basis_projector(index, target.dimension)
        target.apply_unitary(
            projector, target_qubits=list(range(num_qubits)), validate=False
        )
    else:
        validate_qubit_indices(list(qubit_indices), num_qubits)
        if isinstance(outcome, (int, np.integer)) and not isinstance(outcome, bool):
            raise InvalidMeasurementError(
                "outcome must be a sequence of 0/1 bits when qubit_indices "
                "is provided"
            )
        bits = [int(b) for b in outcome]
        if len(bits) != len(qubit_indices):
            raise InvalidMeasurementError(
                f"outcome must supply exactly {len(qubit_indices)} bit(s) "
                f"to match qubit_indices, got {len(bits)}"
            )
        if any(b not in (0, 1) for b in bits):
            raise InvalidMeasurementError("outcome bits must each be 0 or 1")

        projectors = [_single_qubit_projector(b) for b in bits]
        joint_projector = (
            projectors[0] if len(projectors) == 1 else tensor_product(*projectors)
        )
        target.apply_unitary(
            joint_projector, target_qubits=list(qubit_indices), validate=False
        )

    target.normalize()
    return target


# ==========================================================================
# Probabilities
# ==========================================================================
def probabilities(state: StateVector) -> Dict[str, float]:
    """Returns the Born-rule measurement probabilities of ``state``.

    Args:
        state: The state to compute probabilities for.

    Returns:
        An ``OrderedDict`` mapping ket labels (e.g. ``"|00>"``) to their
        probability, in ascending basis-index order.

    Raises:
        InvalidMeasurementError: If ``state`` is ``None``, not a
            ``StateVector``, or not normalized.

    Example:
        >>> probabilities(StateVector(1))
        OrderedDict([('|0>', 1.0), ('|1>', 0.0)])
    """
    _require_state(state)
    return probability_distribution(state.amplitudes)


# ==========================================================================
# Measurement
# ==========================================================================
def measure(state: StateVector, *, seed: Optional[int] = None) -> MeasurementResult:
    """Performs a full-register projective measurement.

    Samples a computational basis outcome according to the Born rule,
    collapses ``state`` in place onto that outcome, and returns the
    result.

    Args:
        state: The state to measure. Mutated in place (collapsed).
        seed: Optional seed for deterministic testing.

    Returns:
        A :class:`MeasurementResult` with the sampled ``bitstring``, the
        pre-measurement ``probabilities``, and the ``collapsed_state``.

    Raises:
        InvalidMeasurementError: If ``state`` is ``None``, not a
            ``StateVector``, or not normalized.

    Example:
        >>> result = measure(StateVector(2), seed=0)
        >>> result.bitstring
        '00'
    """
    _require_state(state)
    pre_measurement_probabilities = probabilities(state)
    rng = _require_rng(seed)

    probs = state.probabilities()
    index = int(rng.choice(state.dimension, p=probs))
    bitstring = basis_label(index, state.num_qubits)

    collapsed = collapse_state(state, outcome=index, in_place=True)
    logger.info("Measured full register: %s", bitstring)
    return MeasurementResult(
        bitstring=bitstring,
        probabilities=pre_measurement_probabilities,
        collapsed_state=collapsed,
    )


def measure_qubit(
    state: StateVector, qubit_index: int, *, seed: Optional[int] = None
) -> int:
    """Measures a single qubit, collapsing only that qubit.

    The remaining qubits stay a valid, correctly renormalized quantum
    state -- any entanglement with the measured qubit is resolved
    consistently with the sampled outcome.

    Args:
        state: The state to measure. Mutated in place (collapsed).
        qubit_index: Index of the qubit to measure.
        seed: Optional seed for deterministic testing.

    Returns:
        The measured outcome, ``0`` or ``1``.

    Raises:
        InvalidMeasurementError: If ``state`` is invalid or
            ``qubit_index`` is out of range.

    Example:
        >>> measure_qubit(StateVector(1), qubit_index=0, seed=0)
        0
    """
    _require_state(state)
    try:
        validate_qubit_index(qubit_index, state.num_qubits)
    except (TypeError, ValueError) as exc:
        raise InvalidMeasurementError(str(exc)) from exc

    rng = _require_rng(seed)
    marginal = state.marginal_probabilities(qubit_index)
    outcome = int(rng.choice(2, p=marginal))

    collapse_state(state, outcome=[outcome], qubit_indices=[qubit_index], in_place=True)
    logger.info("Measured qubit %d: %d", qubit_index, outcome)
    return outcome


def measure_qubits(
    state: StateVector, qubit_indices: Sequence[int], *, seed: Optional[int] = None
) -> str:
    """Jointly measures several qubits, collapsing only those qubits.

    Args:
        state: The state to measure. Mutated in place (collapsed).
        qubit_indices: Indices of the qubits to measure, in the order the
            returned bitstring should follow.
        seed: Optional seed for deterministic testing.

    Returns:
        The measured outcomes as a bitstring, one character per entry of
        ``qubit_indices``, in the same order (e.g. ``measure_qubits(state,
        [0, 2])`` might return ``"10"``: qubit 0 measured ``1``, qubit 2
        measured ``0``).

    Raises:
        InvalidMeasurementError: If ``state`` is invalid, ``qubit_indices``
            is empty, contains duplicates, or contains an out-of-range
            index.

    Example:
        >>> measure_qubits(StateVector(2), [0, 1], seed=0)
        '00'
    """
    _require_state(state)
    validate_qubit_indices(list(qubit_indices), state.num_qubits)

    n = state.num_qubits
    k = len(qubit_indices)
    rng = _require_rng(seed)

    # Joint probability distribution over the target qubits: sum |amplitude|^2
    # over every axis that is NOT one of the target qubits.
    prob_tensor = state.probabilities().reshape([2] * n)
    other_axes = tuple(axis for axis in range(n) if axis not in qubit_indices)
    joint_tensor = np.sum(prob_tensor, axis=other_axes) if other_axes else prob_tensor

    # `joint_tensor` axes are ordered by ascending qubit index, not
    # necessarily the caller's requested order -- realign before sampling.
    sorted_targets = sorted(qubit_indices)
    permutation = [sorted_targets.index(q) for q in qubit_indices]
    joint_tensor = np.transpose(joint_tensor, axes=permutation)

    joint_probs = joint_tensor.reshape(-1)
    joint_probs = joint_probs / joint_probs.sum()  # guard tiny FP drift
    flat_index = int(rng.choice(2 ** k, p=joint_probs))
    bits = [int(bit) for bit in basis_label(flat_index, k)]

    collapse_state(state, outcome=bits, qubit_indices=list(qubit_indices), in_place=True)
    bitstring = "".join(str(b) for b in bits)
    logger.info("Measured qubits %s: %s", list(qubit_indices), bitstring)
    return bitstring


# ==========================================================================
# Sampling
# ==========================================================================
def sample(
    state: StateVector, shots: int, *, seed: Optional[int] = None
) -> Dict[str, int]:
    """Repeatedly samples full-register measurement outcomes.

    Does not collapse ``state`` -- sampling is a read-only, repeatable
    statistical estimate of the measurement distribution, not a physical
    measurement.

    Args:
        state: The state to sample from.
        shots: Number of samples to draw. Must be a positive integer.
        seed: Optional seed for deterministic testing.

    Returns:
        A dict mapping observed bitstring -> count, for every outcome
        observed at least once, in ascending basis-index order.

    Raises:
        InvalidMeasurementError: If ``state`` is invalid.
        SamplingError: If ``shots`` is not a positive integer.

    Example:
        >>> counts = sample(StateVector(1), shots=1024, seed=0)
        >>> sum(counts.values())
        1024
    """
    _require_state(state)
    if isinstance(shots, bool) or not isinstance(shots, (int, np.integer)):
        raise SamplingError(f"shots must be an int, got {type(shots).__name__}")
    if shots <= 0:
        raise SamplingError(f"shots must be a positive integer, got {shots}")

    rng = _require_rng(seed)
    probs = state.probabilities()

    # Vectorized sampling via numpy.random.choice, then a single bincount --
    # no Python-level loop over individual shots.
    outcomes = rng.choice(state.dimension, size=int(shots), p=probs)
    tallies = np.bincount(outcomes, minlength=state.dimension)

    counts: Dict[str, int] = {
        basis_label(index, state.num_qubits): int(count)
        for index, count in enumerate(tallies)
        if count > 0
    }
    logger.info("Sampled %d shots, %d distinct outcomes", shots, len(counts))
    return counts


# ==========================================================================
# Expectation value
# ==========================================================================
def expectation_value(state: StateVector, observable: Union[str, Sequence[str]]) -> float:
    """Computes the expectation value ``<psi| O |psi>`` of a Pauli-string observable.

    Args:
        state: The state to evaluate the observable on.
        observable: A tensor-product Pauli observable, given either as a
            string (e.g. ``"ZZ"``, ``"XI"``, ``"IY"``) or a sequence of
            single-character Pauli labels, one per qubit, drawn from
            ``{"I", "X", "Y", "Z"}``.

    Returns:
        The (real-valued) expectation value.

    Raises:
        InvalidMeasurementError: If ``state`` is invalid.
        ObservableError: If ``observable`` is ``None``, empty, has a
            length that doesn't match ``state.num_qubits``, or contains a
            symbol other than ``I``/``X``/``Y``/``Z``.

    Example:
        >>> expectation_value(StateVector(1), "Z")
        1.0
    """
    _require_state(state)
    if observable is None:
        raise ObservableError("observable must not be None")
    if isinstance(observable, str):
        symbols: List[str] = list(observable)
    elif isinstance(observable, Sequence):
        symbols = list(observable)
    else:
        raise ObservableError(
            f"observable must be a str or sequence of str, got "
            f"{type(observable).__name__}"
        )

    if len(symbols) != state.num_qubits:
        raise ObservableError(
            f"observable has {len(symbols)} term(s), expected "
            f"{state.num_qubits} for a {state.num_qubits}-qubit state"
        )

    matrices = []
    for symbol in symbols:
        key = str(symbol).strip().upper()
        if key not in _PAULI:
            raise ObservableError(
                f"unknown Pauli symbol {symbol!r}; expected one of "
                f"'I', 'X', 'Y', 'Z'"
            )
        matrices.append(_PAULI[key])

    full_observable = matrices[0] if len(matrices) == 1 else tensor_product(*matrices)
    amplitudes = state.amplitudes
    expectation = np.vdot(amplitudes, full_observable @ amplitudes)

    if abs(expectation.imag) > _IMAG_TOLERANCE:
        logger.warning(
            "Expectation value has non-negligible imaginary part (%.2e); "
            "observable may not be Hermitian",
            expectation.imag,
        )
    return float(expectation.real)


# ==========================================================================
# Fidelity / overlap
# ==========================================================================
def overlap(state1: StateVector, state2: StateVector) -> complex:
    """Computes the complex inner product ``<state1|state2>``.

    Args:
        state1: The "bra" state.
        state2: The "ket" state. Must have the same dimension as
            ``state1``.

    Returns:
        The complex overlap ``<state1|state2>``.

    Raises:
        InvalidMeasurementError: If either state is invalid, or if the
            two states have different dimensions.

    Example:
        >>> overlap(StateVector(1), StateVector(1))
        (1+0j)
    """
    _require_state(state1, name="state1")
    _require_state(state2, name="state2")
    if state1.dimension != state2.dimension:
        raise InvalidMeasurementError(
            f"Dimension mismatch: state1 has dimension {state1.dimension}, "
            f"state2 has dimension {state2.dimension}"
        )
    return complex(np.vdot(state1.amplitudes, state2.amplitudes))


def fidelity(state1: StateVector, state2: StateVector) -> float:
    """Computes the quantum state fidelity ``|<state1|state2>|^2``.

    Args:
        state1: The first state.
        state2: The second state. Must have the same dimension as
            ``state1``.

    Returns:
        The fidelity, a float in ``[0, 1]``.

    Raises:
        InvalidMeasurementError: If either state is invalid, or if the
            two states have different dimensions.

    Example:
        >>> fidelity(StateVector(1), StateVector(1))
        1.0
    """
    return float(abs(overlap(state1, state2)) ** 2)


# ==========================================================================
# Public API
# ==========================================================================
__all__ = [
    "MeasurementError",
    "InvalidMeasurementError",
    "ObservableError",
    "SamplingError",
    "MeasurementResult",
    "SamplingResult",
    "measure",
    "measure_qubit",
    "measure_qubits",
    "sample",
    "probabilities",
    "expectation_value",
    "fidelity",
    "overlap",
    "collapse_state",
]
