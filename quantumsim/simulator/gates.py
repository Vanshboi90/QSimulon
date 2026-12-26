"""Quantum gate definitions for QuantumSim.

This module defines the *mathematical* representation of quantum gates used
throughout QuantumSim: their matrices, names, symbols, qubit counts,
categories, and descriptions.

Definition vs. execution:
    This module does **not** execute gates against a `Qubit` or
    `Statevector`. Applying a gate to a quantum state is the
    responsibility of ``gate_engine.py``. ``gates.py`` only defines *what*
    a gate is (its matrix and metadata), never *what it does* to a state.
    Keeping these concerns separate means the same `Gate` definitions can
    be reused by a statevector simulator, a density-matrix simulator, a
    circuit visualizer, or a transpiler, without any of them depending on
    *how* a particular backend chooses to apply a unitary.

Why gate matrices are immutable:
    `Gate.matrix` always returns a defensive copy of the underlying NumPy
    array, and the cached matrices backing the parameterized gates (see
    below) are marked read-only at the source. A `Gate` is meant to be a
    safe, shareable value object: code anywhere in the system (the
    engine, the visualizer, a test, a notebook) can hold a reference to
    the *same* `Gate` instance without risk that one consumer's in-place
    edit silently corrupts the matrix seen by everyone else. Immutability
    is also what makes `Gate` safe to cache and to use as a dictionary
    key / set member (see `__hash__`).

Why parameterized matrices are cached:
    `RX`, `RY`, `RZ`, and `PHASE` gates are frequently rebuilt with the
    same angle -- for example, a variational quantum circuit may
    instantiate ``RX(theta)`` once per optimization iteration, or a
    visualizer may re-render the same circuit on every frame. Recomputing
    trigonometric functions for the same angle on every call is wasted
    work, so the underlying matrix builders are wrapped with
    ``functools.lru_cache``. Because the cached arrays are immutable
    (see above), sharing them across many `Gate` instances is safe.

How gate metadata is used downstream:
    * The **visualization layer** reads `symbol`, `name`, `category`, and
      `num_qubits` to render circuit diagrams (e.g. choosing a box label
      and width) without needing to know anything about the matrix math.
    * An **AI/heuristic circuit-optimization engine** can use `category`
      and `num_qubits` to quickly group, filter, or pattern-match gates
      (e.g. "collapse adjacent single-qubit gates" or "decompose
      three-qubit gates") before touching any matrix data, and can use
      `to_dict` / `from_dict` to serialize circuits for caching, RPC, or
      storage between optimization passes.

Typical usage example:

    from quantumsim.gates import get_gate, list_available_gates

    h = get_gate("H")
    cnot = get_gate("CNOT")
    rx = get_gate("RX", theta=math.pi / 2)
    print(list_available_gates())

Note:
    This module expects ``utils.py`` to expose helpers used for
    validation and matrix construction:

        * ``is_square(matrix: np.ndarray) -> bool`` (or
          ``is_square_matrix``)
        * ``is_unitary(matrix: np.ndarray, tol: float = 1e-8) -> bool``
          (or ``is_unitary_matrix``)
        * ``identity(n: int) -> np.ndarray`` (optional)

    The import block below tries both naming conventions automatically.
    If the project's actual ``utils.py`` names these differently still,
    update the import block. A local fallback implementation is provided
    so this module keeps working even if no matching names are found.
"""

from __future__ import annotations

import cmath
import functools
import math
from typing import Callable, Dict, List, Optional, Union

import numpy as np

# --------------------------------------------------------------------------
# Helpers expected from utils.py (see module docstring "Note" above).
#
# Two naming conventions are tried automatically -- ``is_square`` /
# ``is_unitary`` and ``is_square_matrix`` / ``is_unitary_matrix`` -- so this
# module reuses whichever helpers the project's actual ``utils.py`` exposes
# instead of duplicating that validation logic. An optional ``identity``
# helper is also picked up, if present, to build the Identity gate's
# matrix instead of calling ``numpy.eye`` directly.
# --------------------------------------------------------------------------
try:
    from .utils import is_square, is_unitary  # type: ignore
except ImportError:  # pragma: no cover - allow flat (non-package) imports
    try:
        from .utils import (  # type: ignore
            is_square_matrix as is_square,
            is_unitary_matrix as is_unitary,
        )
    except ImportError:
        try:
            from utils import is_square, is_unitary  # type: ignore
        except ImportError:
            try:
                from utils import (  # type: ignore
                    is_square_matrix as is_square,
                    is_unitary_matrix as is_unitary,
                )
            except ImportError:  # pragma: no cover - last-resort local fallback
                def is_square(matrix: np.ndarray) -> bool:
                    """Returns True if ``matrix`` is a 2D square array.

                    Args:
                        matrix: Array to check.

                    Returns:
                        True if the matrix has two equal dimensions.
                    """
                    return matrix.ndim == 2 and matrix.shape[0] == matrix.shape[1]

                def is_unitary(matrix: np.ndarray, tol: float = 1e-8) -> bool:
                    """Returns True if ``matrix`` is unitary within tolerance ``tol``.

                    A matrix U is unitary if U @ U-dagger == U-dagger @ U == I.

                    Args:
                        matrix: Square matrix to check.
                        tol: Absolute tolerance for the comparison.

                    Returns:
                        True if the matrix is unitary within ``tol``.
                    """
                    identity = np.eye(matrix.shape[0], dtype=complex)
                    return bool(
                        np.allclose(matrix @ matrix.conj().T, identity, atol=tol)
                        and np.allclose(matrix.conj().T @ matrix, identity, atol=tol)
                    )

# Optional ``identity(n)`` helper from utils.py, reused by `_identity_matrix`
# below instead of duplicating that construction with `numpy.eye` directly.
try:
    from .utils import identity as _utils_identity  # type: ignore
except ImportError:  # pragma: no cover - allow flat (non-package) imports
    try:
        from utils import identity as _utils_identity  # type: ignore
    except ImportError:  # pragma: no cover - no identity() helper available
        _utils_identity = None


DEFAULT_TOLERANCE: float = 1e-8


class GateValidationError(ValueError):
    """Raised when a `Gate` is constructed with an invalid matrix."""


class Gate:
    """Represents a quantum logic gate as a unitary matrix with metadata.

    A `Gate` is a pure data object: it stores *what* the gate is (matrix,
    name, symbol, qubit count, description) but never applies itself to a
    state. Application belongs to ``gate_engine.py``.

    Attributes:
        name: Human-readable gate name, e.g. ``"Hadamard"``.
        symbol: Short symbol used in circuit diagrams, e.g. ``"H"``.
        matrix: Unitary matrix representation as a NumPy complex array.
        num_qubits: Number of qubits the gate acts on.
        description: Free-text description of the gate.
    """

    __slots__ = (
        "_name",
        "_symbol",
        "_matrix",
        "_num_qubits",
        "_description",
        "_category_override",
    )

    def __init__(
        self,
        name: str,
        symbol: str,
        matrix: np.ndarray,
        num_qubits: int,
        description: str = "",
        *,
        tol: float = DEFAULT_TOLERANCE,
        category: Optional[str] = None,
    ) -> None:
        """Initializes and validates a `Gate`.

        Args:
            name: Human-readable gate name.
            symbol: Short symbol, e.g. ``"H"``, ``"X"``, ``"CNOT"``.
            matrix: Square unitary matrix representing the gate, of shape
                ``(2 ** num_qubits, 2 ** num_qubits)``.
            num_qubits: Number of qubits the gate acts on.
            description: Optional free-text description.
            tol: Absolute tolerance used for the unitarity check.
            category: Optional explicit category override (e.g.
                ``"Parameterized"``). When omitted, `category` is
                inferred automatically from ``num_qubits``.

        Raises:
            ValueError: If ``num_qubits`` is not a positive integer.
            GateValidationError: If the matrix is not square, has the
                wrong dimensions for ``num_qubits``, or is not unitary.
        """
        if not isinstance(num_qubits, int) or num_qubits < 1:
            raise ValueError(
                f"num_qubits must be a positive integer, got {num_qubits!r}"
            )

        matrix = np.asarray(matrix, dtype=complex)

        if not is_square(matrix):
            raise GateValidationError(
                f"Gate '{name}' matrix must be square, got shape {matrix.shape}"
            )

        expected_dim = 2 ** num_qubits
        if matrix.shape[0] != expected_dim:
            raise GateValidationError(
                f"Gate '{name}' matrix has dimension {matrix.shape[0]}, "
                f"expected {expected_dim} for {num_qubits} qubit(s)"
            )

        if not is_unitary(matrix, tol=tol):
            raise GateValidationError(f"Gate '{name}' matrix is not unitary")

        self._name = name
        self._symbol = symbol
        self._matrix = matrix
        self._num_qubits = num_qubits
        self._description = description
        self._category_override = category

    # ---- metadata (read-only) -------------------------------------------
    @property
    def name(self) -> str:
        """str: Human-readable gate name."""
        return self._name

    @property
    def symbol(self) -> str:
        """str: Short symbol used in circuit diagrams."""
        return self._symbol

    @property
    def matrix(self) -> np.ndarray:
        """np.ndarray: A copy of the gate's unitary matrix."""
        return self._matrix.copy()

    @property
    def num_qubits(self) -> int:
        """int: Number of qubits the gate acts on."""
        return self._num_qubits

    @property
    def number_of_qubits(self) -> int:
        """int: Alias for `num_qubits` (naming-convention compatibility)."""
        return self._num_qubits

    @property
    def description(self) -> str:
        """str: Free-text description of the gate."""
        return self._description

    @property
    def dimension(self) -> int:
        """int: Matrix dimension, i.e. ``2 ** num_qubits``."""
        return self._matrix.shape[0]

    @property
    def category(self) -> str:
        """str: Gate category, used by the visualization layer and the
        AI/heuristic circuit-optimization engine to group or filter gates
        without inspecting matrix data.

        Returns ``"Parameterized"`` for gates built via the `RX`, `RY`,
        `RZ`, and `PHASE` factories. For all other (fixed) gates, the
        category is inferred automatically from `num_qubits`:
        ``"Single Qubit"``, ``"Two Qubit"``, or ``"Three Qubit"``.
        """
        if self._category_override is not None:
            return self._category_override
        inferred = {1: "Single Qubit", 2: "Two Qubit", 3: "Three Qubit"}
        return inferred.get(self._num_qubits, f"{self._num_qubits} Qubit")

    # ---- serialization ---------------------------------------------------
    def to_dict(self) -> Dict[str, Union[str, int, List]]:
        """Serializes the gate to a JSON-friendly dictionary.

        Complex matrix entries are stored as ``[real, imag]`` pairs so the
        result can be passed directly to ``json.dumps``.

        Returns:
            A dictionary with keys ``name``, ``symbol``, ``num_qubits``,
            ``description``, and ``matrix``.
        """
        matrix_list = [
            [[float(entry.real), float(entry.imag)] for entry in row]
            for row in self._matrix
        ]
        return {
            "name": self._name,
            "symbol": self._symbol,
            "num_qubits": self._num_qubits,
            "description": self._description,
            "matrix": matrix_list,
        }

    @classmethod
    def from_dict(cls, data: Dict) -> "Gate":
        """Reconstructs a `Gate` from a dictionary produced by `to_dict`.

        Args:
            data: Dictionary with keys matching `to_dict`'s output:
                ``name``, ``symbol``, ``num_qubits``, ``description``,
                and ``matrix`` (a nested list of ``[real, imag]`` pairs).

        Returns:
            A new, validated `Gate` instance.

        Raises:
            KeyError: If a required key is missing from ``data``.
            GateValidationError: If the reconstructed matrix fails
                validation (not square, wrong size, or not unitary).
        """
        matrix = np.array(
            [[complex(real, imag) for real, imag in row] for row in data["matrix"]],
            dtype=complex,
        )
        return cls(
            name=data["name"],
            symbol=data["symbol"],
            matrix=matrix,
            num_qubits=data["num_qubits"],
            description=data.get("description", ""),
        )

    # ---- pretty printing ---------------------------------------------------
    def __repr__(self) -> str:
        return (
            f"Gate(name={self._name!r}, symbol={self._symbol!r}, "
            f"num_qubits={self._num_qubits})"
        )

    def __str__(self) -> str:
        matrix_str = np.array2string(
            self._matrix, precision=3, suppress_small=True, separator=", "
        )
        return (
            f"{self._name} ({self._symbol})\n"
            f"  qubits: {self._num_qubits}\n"
            f"  description: {self._description or 'N/A'}\n"
            f"  matrix:\n{matrix_str}"
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Gate):
            return NotImplemented
        return (
            self._name == other._name
            and self._symbol == other._symbol
            and self._num_qubits == other._num_qubits
            and self._description == other._description
            and np.allclose(self._matrix, other._matrix, atol=DEFAULT_TOLERANCE)
        )

    def __hash__(self) -> int:
        return hash((self._name, self._symbol, self._num_qubits, self._description))


# ==========================================================================
# Matrix builders
# ==========================================================================
_SQRT2_INV: float = 1.0 / math.sqrt(2)


def _identity_matrix() -> np.ndarray:
    """Builds the 1-qubit identity matrix.

    Reuses ``utils.identity(1)`` when the project's ``utils.py`` exposes
    that helper (``identity`` takes a qubit count and returns a
    2**n x 2**n matrix, so one qubit maps to a 2x2 matrix), so this
    module doesn't duplicate that mathematical primitive. Falls back to
    ``numpy.eye`` if no such helper is found.
    """
    if _utils_identity is not None:
        return np.asarray(_utils_identity(1), dtype=complex)
    return np.eye(2, dtype=complex)


def _pauli_x_matrix() -> np.ndarray:
    """Builds the Pauli-X (bit-flip) matrix."""
    return np.array([[0, 1], [1, 0]], dtype=complex)


def _pauli_y_matrix() -> np.ndarray:
    """Builds the Pauli-Y matrix."""
    return np.array([[0, -1j], [1j, 0]], dtype=complex)


def _pauli_z_matrix() -> np.ndarray:
    """Builds the Pauli-Z (phase-flip) matrix."""
    return np.array([[1, 0], [0, -1]], dtype=complex)


def _hadamard_matrix() -> np.ndarray:
    """Builds the Hadamard matrix."""
    return _SQRT2_INV * np.array([[1, 1], [1, -1]], dtype=complex)


def _s_matrix() -> np.ndarray:
    """Builds the S (phase, pi/2) matrix."""
    return np.array([[1, 0], [0, 1j]], dtype=complex)


def _s_dagger_matrix() -> np.ndarray:
    """Builds the S-dagger matrix (inverse of S)."""
    return np.array([[1, 0], [0, -1j]], dtype=complex)


def _t_matrix() -> np.ndarray:
    """Builds the T (pi/4 phase) matrix."""
    return np.array([[1, 0], [0, cmath.exp(1j * math.pi / 4)]], dtype=complex)


def _t_dagger_matrix() -> np.ndarray:
    """Builds the T-dagger matrix (inverse of T)."""
    return np.array([[1, 0], [0, cmath.exp(-1j * math.pi / 4)]], dtype=complex)


@functools.lru_cache(maxsize=256)
def _rx_matrix(theta: float) -> np.ndarray:
    """Builds an RX(theta) rotation matrix.

    Cached per angle with ``functools.lru_cache``: RX/RY/RZ/PHASE gates
    are often rebuilt with the same angle (e.g. inside an optimization
    loop or when a visualizer re-renders a circuit), so recomputing the
    trigonometric terms every time is wasted work. The returned array is
    marked read-only so the cached matrix can be shared safely across
    multiple `Gate` instances without risk of one caller mutating the
    array seen by everyone else.
    """
    c, s = math.cos(theta / 2.0), math.sin(theta / 2.0)
    matrix = np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)
    matrix.setflags(write=False)
    return matrix


@functools.lru_cache(maxsize=256)
def _ry_matrix(theta: float) -> np.ndarray:
    """Builds an RY(theta) rotation matrix (cached, see `_rx_matrix`)."""
    c, s = math.cos(theta / 2.0), math.sin(theta / 2.0)
    matrix = np.array([[c, -s], [s, c]], dtype=complex)
    matrix.setflags(write=False)
    return matrix


@functools.lru_cache(maxsize=256)
def _rz_matrix(theta: float) -> np.ndarray:
    """Builds an RZ(theta) rotation matrix (cached, see `_rx_matrix`)."""
    matrix = np.array(
        [[cmath.exp(-1j * theta / 2.0), 0], [0, cmath.exp(1j * theta / 2.0)]],
        dtype=complex,
    )
    matrix.setflags(write=False)
    return matrix


@functools.lru_cache(maxsize=256)
def _phase_matrix(theta: float) -> np.ndarray:
    """Builds a Phase(theta) (a.k.a. P / U1) matrix (cached, see `_rx_matrix`)."""
    matrix = np.array([[1, 0], [0, cmath.exp(1j * theta)]], dtype=complex)
    matrix.setflags(write=False)
    return matrix


def _permutation_matrix(perm: Dict[int, int], dim: int) -> np.ndarray:
    """Builds a permutation matrix from a basis-state mapping.

    Args:
        perm: Mapping ``{input_index: output_index}`` over computational
            basis states, e.g. ``{0: 0, 1: 1, 2: 3, 3: 2}`` for CNOT.
        dim: Dimension of the (square) matrix, i.e. ``2 ** num_qubits``.

    Returns:
        A ``dim x dim`` complex permutation matrix ``M`` such that
        ``M @ e_i == e_{perm[i]}`` for every computational basis vector
        ``e_i``.
    """
    matrix = np.zeros((dim, dim), dtype=complex)
    for src, dst in perm.items():
        matrix[dst, src] = 1.0
    return matrix


def _cnot_matrix() -> np.ndarray:
    """Builds the CNOT matrix (control = qubit 0, target = qubit 1)."""
    perm = {0: 0, 1: 1, 2: 3, 3: 2}
    return _permutation_matrix(perm, 4)


def _cz_matrix() -> np.ndarray:
    """Builds the controlled-Z matrix."""
    return np.diag([1, 1, 1, -1]).astype(complex)


def _swap_matrix() -> np.ndarray:
    """Builds the SWAP matrix."""
    perm = {0: 0, 1: 2, 2: 1, 3: 3}
    return _permutation_matrix(perm, 4)


def _toffoli_matrix() -> np.ndarray:
    """Builds the Toffoli / CCX matrix (controls = qubits 0,1; target = 2)."""
    perm = {i: i for i in range(8)}
    perm[6], perm[7] = 7, 6
    return _permutation_matrix(perm, 8)


def _fredkin_matrix() -> np.ndarray:
    """Builds the Fredkin / CSWAP matrix (control = qubit 0; swap 1,2)."""
    perm = {i: i for i in range(8)}
    perm[5], perm[6] = 6, 5
    return _permutation_matrix(perm, 8)


# ==========================================================================
# Parameterized gate factories (public API)
# ==========================================================================
def RX(theta: float) -> Gate:
    """Builds an RX(theta) rotation gate (rotation about the X axis).

    Args:
        theta: Rotation angle in radians.

    Returns:
        A single-qubit `Gate` instance.
    """
    return Gate(
        "RX", "RX", _rx_matrix(theta), 1,
        f"Rotation by {theta:.4f} rad about the X axis.",
        category="Parameterized",
    )


def RY(theta: float) -> Gate:
    """Builds an RY(theta) rotation gate (rotation about the Y axis).

    Args:
        theta: Rotation angle in radians.

    Returns:
        A single-qubit `Gate` instance.
    """
    return Gate(
        "RY", "RY", _ry_matrix(theta), 1,
        f"Rotation by {theta:.4f} rad about the Y axis.",
        category="Parameterized",
    )


def RZ(theta: float) -> Gate:
    """Builds an RZ(theta) rotation gate (rotation about the Z axis).

    Args:
        theta: Rotation angle in radians.

    Returns:
        A single-qubit `Gate` instance.
    """
    return Gate(
        "RZ", "RZ", _rz_matrix(theta), 1,
        f"Rotation by {theta:.4f} rad about the Z axis.",
        category="Parameterized",
    )


def PHASE(theta: float) -> Gate:
    """Builds a Phase(theta) gate (a.k.a. P or U1).

    Args:
        theta: Phase angle in radians applied to the |1> state.

    Returns:
        A single-qubit `Gate` instance.
    """
    return Gate(
        "Phase", "P", _phase_matrix(theta), 1,
        f"Applies a phase of {theta:.4f} rad to |1>.",
        category="Parameterized",
    )


# ==========================================================================
# Registries
# ==========================================================================
GATE_REGISTRY: Dict[str, Gate] = {
    "I": Gate("Identity", "I", _identity_matrix(), 1,
               "Leaves the qubit state unchanged."),
    "X": Gate("Pauli-X", "X", _pauli_x_matrix(), 1,
               "Bit-flip gate; rotation by pi about the X axis."),
    "Y": Gate("Pauli-Y", "Y", _pauli_y_matrix(), 1,
               "Rotation by pi about the Y axis."),
    "Z": Gate("Pauli-Z", "Z", _pauli_z_matrix(), 1,
               "Phase-flip gate; rotation by pi about the Z axis."),
    "H": Gate("Hadamard", "H", _hadamard_matrix(), 1,
               "Creates an equal superposition of |0> and |1>."),
    "S": Gate("S (Phase)", "S", _s_matrix(), 1,
               "Applies a pi/2 phase to |1>."),
    "SDG": Gate("S-dagger", "S\u2020", _s_dagger_matrix(), 1,
                "Inverse of the S gate."),
    "T": Gate("T (pi/8)", "T", _t_matrix(), 1,
               "Applies a pi/4 phase to |1>."),
    "TDG": Gate("T-dagger", "T\u2020", _t_dagger_matrix(), 1,
                "Inverse of the T gate."),
    "CNOT": Gate("CNOT", "CX", _cnot_matrix(), 2,
                  "Flips the target qubit if the control qubit is |1>."),
    "CZ": Gate("Controlled-Z", "CZ", _cz_matrix(), 2,
                "Applies a Z gate to the target if the control qubit is |1>."),
    "SWAP": Gate("SWAP", "SWAP", _swap_matrix(), 2,
                  "Exchanges the states of two qubits."),
    "CCX": Gate("Toffoli", "CCX", _toffoli_matrix(), 3,
                 "Flips the target qubit if both control qubits are |1>."),
    "CSWAP": Gate("Fredkin", "CSWAP", _fredkin_matrix(), 3,
                   "Swaps two target qubits if the control qubit is |1>."),
    "MEASURE": Gate("Measure", "M", _identity_matrix(), 1,
                     "Measures the qubit state in the computational basis.", category="Measurement"),
}

# Alternative spellings -> canonical key in GATE_REGISTRY.
ALIASES: Dict[str, str] = {
    "ID": "I",
    "IDENTITY": "I",
    "PAULI_X": "X",
    "NOT": "X",
    "PAULI_Y": "Y",
    "PAULI_Z": "Z",
    "HADAMARD": "H",
    "SDAG": "SDG",
    "S_DAGGER": "SDG",
    "SDAGGER": "SDG",
    "TDAG": "TDG",
    "T_DAGGER": "TDG",
    "TDAGGER": "TDG",
    "CX": "CNOT",
    "TOFFOLI": "CCX",
    "CCNOT": "CCX",
    "FREDKIN": "CSWAP",
    "M": "MEASURE",
    "MEASUREMENT": "MEASURE",
}

# Parameterized gate factories, keyed by canonical name.
PARAMETERIZED_GATE_BUILDERS: Dict[str, Callable[[float], Gate]] = {
    "RX": RX,
    "RY": RY,
    "RZ": RZ,
    "PHASE": PHASE,
}

# Alternative spellings -> canonical key in PARAMETERIZED_GATE_BUILDERS.
PARAMETERIZED_ALIASES: Dict[str, str] = {
    "P": "PHASE",
    "U1": "PHASE",
}


# ==========================================================================
# Public lookup API
# ==========================================================================
def get_gate(name: str, theta: Optional[float] = None) -> Gate:
    """Looks up a gate by name (case-insensitive, alias-aware).

    Args:
        name: Gate name or alias, e.g. ``"H"``, ``"cnot"``, ``"Toffoli"``,
            ``"RX"``.
        theta: Rotation/phase angle in radians. Required for parameterized
            gates (``RX``, ``RY``, ``RZ``, ``PHASE``); ignored otherwise.

    Returns:
        The requested `Gate` instance.

    Raises:
        ValueError: If ``name`` is not a recognized gate, or if ``theta``
            is missing for a parameterized gate.
    """
    key = name.strip().upper()

    parameterized_key = PARAMETERIZED_ALIASES.get(key, key)
    if parameterized_key in PARAMETERIZED_GATE_BUILDERS:
        if theta is None:
            raise ValueError(
                f"Gate '{name}' is parameterized and requires a 'theta' argument"
            )
        return PARAMETERIZED_GATE_BUILDERS[parameterized_key](theta)

    fixed_key = ALIASES.get(key, key)
    if fixed_key in GATE_REGISTRY:
        return GATE_REGISTRY[fixed_key]

    raise ValueError(
        f"Unknown gate '{name}'. Use list_available_gates() to see valid names."
    )


def list_available_gates() -> List[str]:
    """Lists the canonical names of all gates implemented in this module.

    Returns:
        A sorted list of gate names. Parameterized gates are suffixed
        with ``"(theta)"`` to indicate they require an angle argument.
    """
    fixed = sorted(GATE_REGISTRY.keys())
    parameterized = sorted(f"{name}(theta)" for name in PARAMETERIZED_GATE_BUILDERS)
    return fixed + parameterized


# Matrix dictionary for standard unparameterized gates
GATE_MATRICES: Dict[str, np.ndarray] = {
    "H": _hadamard_matrix(),
    "X": _pauli_x_matrix(),
    "Y": _pauli_y_matrix(),
    "Z": _pauli_z_matrix(),
    "S": _s_matrix(),
    "S_DAGGER": _s_dagger_matrix(),
    "T": _t_matrix(),
    "T_DAGGER": _t_dagger_matrix(),
    "CNOT": _cnot_matrix(),
    "CX": _cnot_matrix(),
    "CZ": _cz_matrix(),
    "SWAP": _swap_matrix(),
    "TOFFOLI": _toffoli_matrix(),
    "FREDKIN": _fredkin_matrix(),
    "MEASURE": _identity_matrix(),
    "M": _identity_matrix(),
}


# ==========================================================================
# Public API
# ==========================================================================
# Only the gate-definition surface intended for external use is exported
# via `from gates import *`. Private helpers (anything prefixed with
# ``_``) and internal registries/lookup tables are intentionally left out
# -- they remain importable explicitly (e.g. for tests), but are not part
# of the module's advertised public interface.
__all__ = [
    "Gate",
    "GateValidationError",
    "get_gate",
    "list_available_gates",
    "RX",
    "RY",
    "RZ",
    "PHASE",
]


