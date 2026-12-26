"""bloch.py

Single-qubit Bloch sphere geometry for QSimulon.

Purpose
-------
This module turns a single qubit's pure state -- a normalized, two-amplitude
complex vector ``|psi> = alpha|0> + beta|1>`` -- into Bloch sphere
coordinates (Cartesian ``x``/``y``/``z`` and spherical ``theta``/``phi``)
and, optionally, a Plotly figure of the sphere itself.

Like :mod:`simulator.histogram` and :mod:`simulator.statevectorplot`, this
module performs **no quantum simulation** of its own: it never applies a
gate, evolves a state, or reasons about a multi-qubit register. It only
ever sees an already-computed, finite, single-qubit amplitude pair and
turns it into geometry and (optionally) a picture.

Scope note -- pure states only
-------------------------------
The Bloch equations implemented here (see :meth:`BlochSphere._compute_point`)
assume ``|psi>`` is a genuine single-qubit pure state -- exactly the
amplitude pair a lone, unentangled :class:`~simulator.qubit.Qubit` carries.
For an *individual* qubit that is part of a larger, possibly entangled
register (e.g. one qubit of a Bell pair), the qubit's own reduced state is
in general **mixed**, not pure, and does not reduce to a two-amplitude
ket at all -- it is a 2x2 density matrix whose Bloch vector can have
length less than 1. That case is already handled separately by
``QuantumSimulator.bloch_data()`` / ``StateVector.reduced_density_matrix()``,
which work directly from the density matrix. Feeding a reduced amplitude
pair to :class:`BlochSphere` would silently produce a purity of exactly
``1.0`` regardless of the qubit's true entanglement -- see "Future
Extensibility" below for how this module could grow to cover that case
without breaking today's API.

Features
--------
* Strict, descriptive validation of the input amplitude pair, with
  automatic re-normalization when the input is only slightly off-norm
  (mirroring the tolerance-based normalization already used throughout
  QSimulon, e.g. :func:`simulator.utils.normalize`).
* Cartesian (``x``, ``y``, ``z``) and spherical (``theta``, ``phi``)
  coordinates, computed once at construction time and cached on an
  immutable :class:`BlochPoint`.
* ``to_dict()`` / ``to_json()`` for frontend-friendly export -- plain
  floats, no backend-specific objects -- suitable for a React component,
  Three.js Bloch-sphere widget, or :mod:`simulator.histogram`-style
  reporting.
* An optional Plotly ``plot()`` that renders the sphere, axes, basis-state
  labels, and the state vector as an arrow, with a transparent background
  so it composes cleanly into any dashboard. Plotly is an optional
  dependency: :func:`plot` imports it lazily and raises a clear
  :class:`BlochError` if it is not installed.
* Convenience constructors for the six cardinal single-qubit states
  (:meth:`BlochSphere.basis_zero`, :meth:`~BlochSphere.basis_one`,
  :meth:`~BlochSphere.plus`, :meth:`~BlochSphere.minus`,
  :meth:`~BlochSphere.plus_i`, :meth:`~BlochSphere.minus_i`) plus a
  named :meth:`BlochSphere.from_statevector` alternative to the
  constructor.

Dependencies
------------
* ``numpy`` -- amplitude arithmetic and validation.
* ``plotly`` -- **optional**, imported lazily only inside :meth:`plot`.
  Nothing else in this module requires it.
* :mod:`simulator.utils` -- reuses ``normalize``/``is_normalized`` rather
  than re-implementing normalization math, so it lives in exactly one
  place.

Integration with ``statevector.py``, ``simulator.py``, and ``histogram.py``
-----------------------------------------------------------------------------
* A single, unentangled :class:`~simulator.qubit.Qubit`'s own
  ``_state``/amplitude pair (or any two-amplitude slice a caller has
  independently verified is a genuine pure state) is exactly the input
  :class:`BlochSphere` expects.
* :class:`BlochSphere` intentionally does **not** import
  ``simulator.simulator`` or ``simulator.statevector``, to avoid a
  circular dependency and keep this module a leaf in the import graph;
  either module may import :class:`BlochSphere` in the future without
  issue.
* :meth:`BlochSphere.to_dict` mirrors the shape of
  :meth:`simulator.histogram.Histogram.to_dict` /
  :meth:`simulator.statevectorplot.StateVectorPlot.to_dict` (plain
  ``metadata`` + data keys), so a frontend already consuming those two
  can consume this one the same way.

Extension points (documented, not implemented here)
------------------------------------------------------
The immutable, read-only design keeps the door open for, without
requiring changes to this module:

* Multi-qubit Bloch visualization -- a caller can already build one
  :class:`BlochSphere` per qubit today and lay the resulting figures out
  side by side; a future ``BlochGrid`` helper could formalize that.
* Mixed-state / reduced-density-matrix Bloch coordinates (purity < 1) --
  would need a sibling constructor (e.g. ``BlochSphere.from_density_matrix``)
  that computes ``x = 2*Re(rho[0,1])``, ``y = 2*Im(rho[0,1])``,
  ``z = rho[0,0] - rho[1,1]`` directly from a 2x2 density matrix instead
  of an amplitude pair; :attr:`BlochSphere.purity` is already exposed
  today specifically so that extension does not need to add a new field.
* Animated Bloch evolution -- a caller can already build one
  :class:`BlochSphere` per circuit step (see
  :mod:`simulator.step_visualizer`) and interpolate/step through their
  ``.point`` values; nothing here needs to change to support that.
* Measurement visualization (e.g. shading the post-measurement pole) --
  would consume :attr:`BlochSphere.point` as its input.
* State comparison / trajectory plotting across two or more
  :class:`BlochSphere` instances -- straightforward given each instance's
  read-only :attr:`BlochSphere.coordinates`.

Typical usage example::

    from simulator.bloch import BlochSphere

    plus_state = BlochSphere.plus()
    print(plus_state.coordinates())      # (1.0, 0.0, 0.0)
    print(plus_state.summary())

    fig = plus_state.plot()              # a plotly.graph_objects.Figure
    payload = plus_state.to_json()
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np

from simulator.utils import is_normalized, normalize

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())


__all__ = [
    "BlochSphere",
    "BlochPoint",
    "BlochError",
    "InvalidStateError",
    "InvalidQubitError",
]


# ==========================================================================
# Custom exceptions
# ==========================================================================
class BlochError(Exception):
    """Base class for every exception raised by :mod:`bloch`.

    Catching just this one type is sufficient to cover every failure mode
    of :class:`BlochSphere` construction, validation, or export.
    """


class InvalidStateError(BlochError):
    """Raised when the supplied amplitude data is malformed or invalid.

    Covers ``None`` input, non-array-like input, non-numeric/complex
    dtypes, empty input, NaN/Infinity amplitudes, and an all-zero
    (non-normalizable) amplitude vector.
    """


class InvalidQubitError(BlochError):
    """Raised when the supplied state does not represent a single qubit.

    A valid single-qubit pure state always has exactly two complex
    amplitudes (``alpha`` and ``beta``); anything else -- a bare scalar,
    a multi-qubit register, or a higher-rank array -- raises this.
    """


# ==========================================================================
# Data structures
# ==========================================================================
@dataclass(frozen=True)
class BlochPoint:
    """An immutable snapshot of one qubit's position on the Bloch sphere.

    All angles are in radians. For any state built from a genuine
    single-qubit *pure* state (the only kind :class:`BlochSphere` accepts
    today), ``purity`` is ``1.0`` within floating-point tolerance --
    it is exposed as an explicit field mainly so that a future
    mixed-state extension (see the module docstring) can populate it
    with a value below ``1.0`` without changing this dataclass's shape.

    Attributes:
        x: Bloch-vector x-coordinate, ``2 * Re(alpha * conj(beta))``.
        y: Bloch-vector y-coordinate, ``2 * Im(alpha * conj(beta))``.
        z: Bloch-vector z-coordinate, ``|alpha|^2 - |beta|^2``.
        theta: Polar angle from the +z axis (``|0>``), in ``[0, pi]``.
        phi: Azimuthal angle in the x-y plane, in ``[0, 2*pi)``.
        purity: Squared length of the Bloch vector, ``x^2 + y^2 + z^2``.
            ``1.0`` for a valid pure single-qubit state; provided as a
            numerical sanity check and as a forward-compatible hook for
            mixed states.
    """

    x: float
    y: float
    z: float
    theta: float
    phi: float
    purity: float

    def to_dict(self) -> Dict[str, float]:
        """Serialize this point into a JSON-safe dictionary.

        Returns:
            A flat dictionary with every field of this point.
        """
        return {
            "x": self.x,
            "y": self.y,
            "z": self.z,
            "theta": self.theta,
            "phi": self.phi,
            "purity": self.purity,
        }


# ==========================================================================
# BlochSphere
# ==========================================================================
class BlochSphere:
    """An immutable Bloch sphere representation of a single-qubit pure state.

    Given a two-amplitude state ``|psi> = alpha|0> + beta|1>``,
    :class:`BlochSphere` validates it, normalizes it if it is only
    slightly off-norm, and computes -- once, at construction time -- its
    Cartesian and spherical Bloch coordinates. All computed values are
    cached on an internal :class:`BlochPoint` and exposed read-only via
    properties; nothing about a constructed instance can be mutated.

    Attributes:
        precision: Default number of decimal places used when rounding
            values for :meth:`to_dict` / :meth:`to_json` / :meth:`summary`.
    """

    #: Amplitudes whose Born-rule total differs from 1 by more than this
    #: are rejected outright rather than silently renormalized -- beyond
    #: this point the input is more likely a bug than float noise.
    NORMALIZATION_REJECT_TOLERANCE: float = 1e-2

    #: Amplitudes whose Born-rule total differs from 1 by up to this much
    #: (but more than strict equality) are renormalized in place, matching
    #: the tolerance-based normalization used elsewhere in QSimulon.
    NORMALIZATION_TOLERANCE: float = 1e-6

    #: Default number of decimal places used when rounding values for
    #: display, unless a call overrides it.
    DEFAULT_PRECISION: int = 6

    __slots__ = ("_amplitudes", "_point", "precision")

    def __init__(
        self,
        statevector: Union[np.ndarray, Sequence[complex]],
        *,
        precision: int = DEFAULT_PRECISION,
    ) -> None:
        """Validate a two-amplitude state and compute its Bloch coordinates.

        Args:
            statevector: A length-2 sequence (or NumPy array) of complex
                amplitudes ``[alpha, beta]`` representing
                ``|psi> = alpha|0> + beta|1>``. Renormalized automatically
                if it is only slightly off-norm (see
                :attr:`NORMALIZATION_TOLERANCE`).
            precision: Default number of decimal places used when rounding
                values for display. Must be a non-negative integer.

        Raises:
            ValueError: If ``precision`` is negative.
            InvalidStateError: If ``statevector`` is ``None``, not
                array-like, empty, contains non-finite (NaN/Infinity)
                values, is all-zero, or is off-norm by more than
                :attr:`NORMALIZATION_REJECT_TOLERANCE`.
            InvalidQubitError: If ``statevector`` does not have exactly
                two amplitudes.
        """
        if precision < 0:
            raise ValueError(f"precision must be >= 0, got {precision}.")
        self.precision: int = precision

        self._amplitudes: np.ndarray = self._validate_and_normalize(statevector)
        self._point: BlochPoint = self._compute_point(self._amplitudes)

        logger.debug(
            "BlochSphere constructed: x=%.6f y=%.6f z=%.6f theta=%.6f phi=%.6f",
            self._point.x, self._point.y, self._point.z,
            self._point.theta, self._point.phi,
        )

    # ---------------------------------------------------------------- #
    # Alternative constructors
    # ---------------------------------------------------------------- #
    @classmethod
    def from_statevector(
        cls, statevector: Union[np.ndarray, Sequence[complex]], *, precision: int = DEFAULT_PRECISION
    ) -> "BlochSphere":
        """Build a :class:`BlochSphere` from a two-amplitude state.

        A named alternative to the constructor, kept for symmetry with the
        ``from_*`` factory methods used throughout QSimulon (e.g.
        ``StateVector.from_amplitudes``).

        Args:
            statevector: See :meth:`__init__`.
            precision: See :meth:`__init__`.

        Returns:
            The constructed :class:`BlochSphere`.

        Raises:
            InvalidStateError: See :meth:`__init__`.
            InvalidQubitError: See :meth:`__init__`.
        """
        return cls(statevector, precision=precision)

    @classmethod
    def basis_zero(cls, *, precision: int = DEFAULT_PRECISION) -> "BlochSphere":
        """Return the Bloch representation of ``|0>`` (north pole, ``z=1``).

        Args:
            precision: See :meth:`__init__`.

        Returns:
            A :class:`BlochSphere` for ``|0>``.
        """
        return cls([1, 0], precision=precision)

    @classmethod
    def basis_one(cls, *, precision: int = DEFAULT_PRECISION) -> "BlochSphere":
        """Return the Bloch representation of ``|1>`` (south pole, ``z=-1``).

        Args:
            precision: See :meth:`__init__`.

        Returns:
            A :class:`BlochSphere` for ``|1>``.
        """
        return cls([0, 1], precision=precision)

    @classmethod
    def plus(cls, *, precision: int = DEFAULT_PRECISION) -> "BlochSphere":
        """Return the Bloch representation of ``|+> = (|0>+|1>)/sqrt(2)``.

        Args:
            precision: See :meth:`__init__`.

        Returns:
            A :class:`BlochSphere` for ``|+>`` (``x=1``, on the equator).
        """
        inv_sqrt2 = 1.0 / np.sqrt(2.0)
        return cls([inv_sqrt2, inv_sqrt2], precision=precision)

    @classmethod
    def minus(cls, *, precision: int = DEFAULT_PRECISION) -> "BlochSphere":
        """Return the Bloch representation of ``|-> = (|0>-|1>)/sqrt(2)``.

        Args:
            precision: See :meth:`__init__`.

        Returns:
            A :class:`BlochSphere` for ``|->`` (``x=-1``, on the equator).
        """
        inv_sqrt2 = 1.0 / np.sqrt(2.0)
        return cls([inv_sqrt2, -inv_sqrt2], precision=precision)

    @classmethod
    def plus_i(cls, *, precision: int = DEFAULT_PRECISION) -> "BlochSphere":
        """Return the Bloch representation of ``|+i> = (|0>+i|1>)/sqrt(2)``.

        Args:
            precision: See :meth:`__init__`.

        Returns:
            A :class:`BlochSphere` for ``|+i>`` (``y=1``, on the equator).
        """
        inv_sqrt2 = 1.0 / np.sqrt(2.0)
        return cls([inv_sqrt2, 1j * inv_sqrt2], precision=precision)

    @classmethod
    def minus_i(cls, *, precision: int = DEFAULT_PRECISION) -> "BlochSphere":
        """Return the Bloch representation of ``|-i> = (|0>-i|1>)/sqrt(2)``.

        Args:
            precision: See :meth:`__init__`.

        Returns:
            A :class:`BlochSphere` for ``|-i>`` (``y=-1``, on the equator).
        """
        inv_sqrt2 = 1.0 / np.sqrt(2.0)
        return cls([inv_sqrt2, -1j * inv_sqrt2], precision=precision)

    # ---------------------------------------------------------------- #
    # Properties
    # ---------------------------------------------------------------- #
    @property
    def x(self) -> float:
        """float: Bloch-vector x-coordinate."""
        return self._point.x

    @property
    def y(self) -> float:
        """float: Bloch-vector y-coordinate."""
        return self._point.y

    @property
    def z(self) -> float:
        """float: Bloch-vector z-coordinate."""
        return self._point.z

    @property
    def theta(self) -> float:
        """float: Polar angle from the +z axis, in ``[0, pi]`` radians."""
        return self._point.theta

    @property
    def phi(self) -> float:
        """float: Azimuthal angle in the x-y plane, in ``[0, 2*pi)`` radians."""
        return self._point.phi

    @property
    def purity(self) -> float:
        """float: Squared Bloch-vector length (``1.0`` for a pure state)."""
        return self._point.purity

    @property
    def point(self) -> BlochPoint:
        """BlochPoint: The full cached coordinate snapshot."""
        return self._point

    @property
    def amplitudes(self) -> np.ndarray:
        """np.ndarray: A copy of the validated, normalized ``[alpha, beta]``."""
        return self._amplitudes.copy()

    # ---------------------------------------------------------------- #
    # Utility methods
    # ---------------------------------------------------------------- #
    def coordinates(self) -> Tuple[float, float, float]:
        """Return the Cartesian Bloch coordinates as a plain tuple.

        Returns:
            ``(x, y, z)``.
        """
        return (self._point.x, self._point.y, self._point.z)

    def cartesian(self) -> Dict[str, float]:
        """Return the Cartesian Bloch coordinates as a dictionary.

        Returns:
            A dictionary with keys ``"x"``, ``"y"``, ``"z"``.
        """
        return {"x": self._point.x, "y": self._point.y, "z": self._point.z}

    def spherical(self) -> Dict[str, float]:
        """Return the spherical Bloch coordinates as a dictionary.

        Returns:
            A dictionary with keys ``"theta"``, ``"phi"``, and ``"r"``
            (``r`` being ``sqrt(purity)``, i.e. the Bloch-vector length --
            ``1.0`` for a valid pure state).
        """
        return {
            "theta": self._point.theta,
            "phi": self._point.phi,
            "r": float(np.sqrt(max(self._point.purity, 0.0))),
        }

    def to_dict(self, *, precision: Optional[int] = None) -> Dict[str, Any]:
        """Export this Bloch point as a JSON-safe, frontend-friendly dictionary.

        The output uses only plain floats (no backend-specific objects),
        so it can be handed directly to a React component or a Three.js
        Bloch-sphere widget.

        Args:
            precision: If given, round every numeric value to this many
                decimal places; otherwise :attr:`precision` (this
                instance's default) is used.

        Returns:
            A dictionary with ``cartesian``, ``spherical``, ``purity``,
            and ``metadata`` keys.
        """
        effective_precision = self.precision if precision is None else precision

        def _round(value: float) -> float:
            return round(float(value), effective_precision)

        return {
            "cartesian": {key: _round(value) for key, value in self.cartesian().items()},
            "spherical": {key: _round(value) for key, value in self.spherical().items()},
            "purity": _round(self._point.purity),
            "metadata": {
                "precision": effective_precision,
                "amplitudes": {
                    "alpha": {
                        "real": _round(self._amplitudes[0].real),
                        "imag": _round(self._amplitudes[0].imag),
                    },
                    "beta": {
                        "real": _round(self._amplitudes[1].real),
                        "imag": _round(self._amplitudes[1].imag),
                    },
                },
            },
        }

    def to_json(self, *, precision: Optional[int] = None, indent: Optional[int] = None) -> str:
        """Export this Bloch point as a JSON string.

        Args:
            precision: See :meth:`to_dict`.
            indent: Optional indentation passed through to ``json.dumps``
                for pretty-printing.

        Returns:
            A JSON-encoded string equivalent to
            ``json.dumps(self.to_dict(precision=precision))``.
        """
        return json.dumps(self.to_dict(precision=precision), indent=indent)

    def copy(self) -> "BlochSphere":
        """Return an independent :class:`BlochSphere` for the same state.

        Since :class:`BlochSphere` is already immutable, this mainly
        exists for API symmetry with the rest of QSimulon (e.g.
        ``StateVector.copy()``) and for callers that want a guaranteed-
        fresh object identity.

        Returns:
            A new :class:`BlochSphere` built from a copy of this
            instance's validated amplitudes.
        """
        return BlochSphere(self._amplitudes.copy(), precision=self.precision)

    def summary(self) -> str:
        """Return a human-readable text summary of this Bloch point.

        Returns:
            A multi-line formatted string covering the amplitudes and all
            computed coordinates.
        """
        alpha, beta = self._amplitudes
        lines = [
            "Bloch Sphere Summary",
            "=====================",
            f"State       : {alpha:.4f}|0> + {beta:.4f}|1>",
            f"Cartesian   : x={self.x:.4f}, y={self.y:.4f}, z={self.z:.4f}",
            f"Spherical   : theta={self.theta:.4f} rad, phi={self.phi:.4f} rad",
            f"Purity      : {self.purity:.6f}",
        ]
        return "\n".join(lines)

    # ---------------------------------------------------------------- #
    # Visualization
    # ---------------------------------------------------------------- #
    def plot(
        self,
        *,
        title: Optional[str] = None,
        sphere_opacity: float = 0.18,
        sphere_color: str = "#3d7dd6",
        vector_color: str = "#e4572e",
        show_axes: bool = True,
        show_labels: bool = True,
    ):
        """Render this Bloch point as an interactive Plotly figure.

        The figure has a transparent background (both the overall paper
        and the 3D scene) so it composes cleanly into any dashboard, and
        includes the unit sphere, x/y/z axis lines, the six cardinal-state
        labels, and the state vector itself as an arrow from the origin.

        Args:
            title: Optional figure title. Defaults to a generic
                "Bloch Sphere" title when omitted.
            sphere_opacity: Opacity of the sphere surface mesh, in
                ``[0, 1]``.
            sphere_color: CSS-style color string for the sphere surface.
            vector_color: CSS-style color string for the state-vector
                arrow.
            show_axes: Whether to draw the x/y/z axis lines through the
                sphere.
            show_labels: Whether to draw the ``|0>``/``|1>``/``|+>``/``|->``/
                ``|+i>``/``|-i>`` basis-state labels at their respective
                poles/equator points.

        Returns:
            A ``plotly.graph_objects.Figure``. The figure is returned, not
            displayed -- callers decide whether/how to render it (e.g.
            ``fig.show()`` in a notebook, or serializing it for a React
            frontend via ``fig.to_json()``).

        Raises:
            BlochError: If Plotly is not installed.
        """
        try:
            import plotly.graph_objects as go
        except ImportError as exc:
            raise BlochError(
                "Plotly is required for BlochSphere.plot() but is not "
                "installed. Install it with 'pip install plotly', or use "
                "coordinates()/to_dict() for a visualization-free export."
            ) from exc

        figure = go.Figure()
        self._add_sphere_surface(figure, go, opacity=sphere_opacity, color=sphere_color)
        if show_axes:
            self._add_axis_lines(figure, go)
        if show_labels:
            self._add_basis_labels(figure, go)
        self._add_state_vector(figure, go, color=vector_color)

        figure.update_layout(
            title=title or "Bloch Sphere",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            showlegend=False,
            scene=dict(
                bgcolor="rgba(0,0,0,0)",
                xaxis=dict(visible=False, range=[-1.2, 1.2]),
                yaxis=dict(visible=False, range=[-1.2, 1.2]),
                zaxis=dict(visible=False, range=[-1.2, 1.2]),
                aspectmode="cube",
            ),
            margin=dict(l=0, r=0, t=40, b=0),
        )

        logger.debug("BlochSphere.plot() built a figure for point %s.", self._point.to_dict())
        return figure

    # ---------------------------------------------------------------- #
    # Internal helpers -- validation
    # ---------------------------------------------------------------- #
    @classmethod
    def _validate_and_normalize(cls, statevector: Union[np.ndarray, Sequence[complex]]) -> np.ndarray:
        """Validate a raw amplitude pair and return a normalized copy.

        Args:
            statevector: The raw input to validate (see :meth:`__init__`).

        Returns:
            A length-2 ``np.ndarray`` of complex amplitudes, normalized to
            unit Born-rule total probability.

        Raises:
            InvalidStateError: If the input is ``None``, not array-like,
                empty, contains non-finite values, is all-zero, or is
                off-norm by more than :attr:`NORMALIZATION_REJECT_TOLERANCE`.
            InvalidQubitError: If the input does not have exactly two
                amplitudes.
        """
        if statevector is None:
            raise InvalidStateError("statevector must not be None.")

        try:
            amplitudes = np.asarray(statevector, dtype=complex)
        except (TypeError, ValueError) as exc:
            raise InvalidStateError(
                f"statevector could not be interpreted as a complex array: {exc}"
            ) from exc

        if amplitudes.ndim != 1:
            raise InvalidStateError(
                f"statevector must be one-dimensional, got shape {amplitudes.shape}."
            )
        if amplitudes.size == 0:
            raise InvalidStateError("statevector must not be empty.")
        if amplitudes.size != 2:
            raise InvalidQubitError(
                f"BlochSphere represents a single qubit and requires exactly "
                f"2 amplitudes (alpha, beta); got {amplitudes.size}."
            )
        if np.any(np.isnan(amplitudes)) or np.any(np.isinf(amplitudes)):
            raise InvalidStateError("statevector contains NaN or Infinity amplitudes.")

        norm = float(np.linalg.norm(amplitudes))
        if np.isclose(norm, 0.0):
            raise InvalidStateError(
                "statevector is all-zero and cannot be normalized."
            )

        total_probability = norm ** 2
        deviation = abs(total_probability - 1.0)
        if deviation > cls.NORMALIZATION_REJECT_TOLERANCE:
            raise InvalidStateError(
                f"statevector is not normalized (sum of |amplitude|^2 = "
                f"{total_probability:.6f}, expected 1.0 within "
                f"{cls.NORMALIZATION_REJECT_TOLERANCE}). Pass an already-"
                f"normalized state, or one only slightly off-norm due to "
                f"floating-point error."
            )

        if not is_normalized(amplitudes, tol=cls.NORMALIZATION_TOLERANCE):
            logger.debug(
                "BlochSphere: renormalizing near-unit-norm input "
                "(total probability=%.9f).",
                total_probability,
            )
            amplitudes = normalize(amplitudes)

        return amplitudes

    # ---------------------------------------------------------------- #
    # Internal helpers -- coordinate computation
    # ---------------------------------------------------------------- #
    @staticmethod
    def _compute_point(amplitudes: np.ndarray) -> BlochPoint:
        """Compute Bloch coordinates from a validated, normalized amplitude pair.

        Implements the standard single-qubit Bloch equations for
        ``|psi> = alpha|0> + beta|1>``::

            x = 2 * Re(alpha * conj(beta))
            y = 2 * Im(alpha * conj(beta))
            z = |alpha|^2 - |beta|^2

        Args:
            amplitudes: A validated, normalized length-2 complex array.

        Returns:
            The computed :class:`BlochPoint`.
        """
        alpha, beta = complex(amplitudes[0]), complex(amplitudes[1])

        cross = alpha * beta.conjugate()
        x = 2.0 * cross.real
        y = 2.0 * cross.imag
        z = (abs(alpha) ** 2) - (abs(beta) ** 2)

        # Clamp to [-1, 1] to absorb floating-point overshoot before it
        # propagates into arccos (which is undefined outside that range).
        x = float(np.clip(x, -1.0, 1.0))
        y = float(np.clip(y, -1.0, 1.0))
        z = float(np.clip(z, -1.0, 1.0))

        purity = x * x + y * y + z * z
        theta = float(np.arccos(np.clip(z, -1.0, 1.0)))
        phi = float(np.arctan2(y, x) % (2.0 * np.pi))

        return BlochPoint(x=x, y=y, z=z, theta=theta, phi=phi, purity=purity)

    # ---------------------------------------------------------------- #
    # Internal helpers -- plotting
    # ---------------------------------------------------------------- #
    @staticmethod
    def _add_sphere_surface(figure, go, *, opacity: float, color: str) -> None:
        """Add the translucent unit-sphere surface mesh to ``figure``.

        Args:
            figure: The ``plotly.graph_objects.Figure`` being built.
            go: The imported ``plotly.graph_objects`` module (passed in so
                :meth:`plot`'s single lazy import is reused everywhere).
            opacity: Surface opacity, in ``[0, 1]``.
            color: CSS-style color string for the surface.
        """
        u = np.linspace(0, 2 * np.pi, 48)
        v = np.linspace(0, np.pi, 24)
        sphere_x = np.outer(np.cos(u), np.sin(v))
        sphere_y = np.outer(np.sin(u), np.sin(v))
        sphere_z = np.outer(np.ones_like(u), np.cos(v))

        figure.add_trace(
            go.Surface(
                x=sphere_x,
                y=sphere_y,
                z=sphere_z,
                opacity=opacity,
                showscale=False,
                colorscale=[[0, color], [1, color]],
                hoverinfo="skip",
                name="Bloch sphere",
            )
        )

    @staticmethod
    def _add_axis_lines(figure, go) -> None:
        """Add x/y/z axis reference lines through the sphere to ``figure``.

        Args:
            figure: The ``plotly.graph_objects.Figure`` being built.
            go: The imported ``plotly.graph_objects`` module.
        """
        axis_endpoints = {
            "x": ((-1.15, 1.15), (0, 0), (0, 0)),
            "y": ((0, 0), (-1.15, 1.15), (0, 0)),
            "z": ((0, 0), (0, 0), (-1.15, 1.15)),
        }
        for axis_name, (xs, ys, zs) in axis_endpoints.items():
            figure.add_trace(
                go.Scatter3d(
                    x=xs,
                    y=ys,
                    z=zs,
                    mode="lines",
                    line=dict(color="rgba(120,120,120,0.6)", width=3),
                    hoverinfo="skip",
                    name=f"{axis_name}-axis",
                )
            )

    @staticmethod
    def _add_basis_labels(figure, go) -> None:
        """Add the six cardinal single-qubit basis-state labels to ``figure``.

        Args:
            figure: The ``plotly.graph_objects.Figure`` being built.
            go: The imported ``plotly.graph_objects`` module.
        """
        labeled_points = {
            "|0>": (0, 0, 1.15),
            "|1>": (0, 0, -1.15),
            "|+>": (1.15, 0, 0),
            "|->": (-1.15, 0, 0),
            "|+i>": (0, 1.15, 0),
            "|-i>": (0, -1.15, 0),
        }
        figure.add_trace(
            go.Scatter3d(
                x=[point[0] for point in labeled_points.values()],
                y=[point[1] for point in labeled_points.values()],
                z=[point[2] for point in labeled_points.values()],
                mode="text",
                text=list(labeled_points.keys()),
                textfont=dict(size=14, color="#444444"),
                hoverinfo="skip",
                name="basis labels",
            )
        )

    def _add_state_vector(self, figure, go, *, color: str) -> None:
        """Add the state-vector arrow (line + cone tip) to ``figure``.

        Args:
            figure: The ``plotly.graph_objects.Figure`` being built.
            go: The imported ``plotly.graph_objects`` module.
            color: CSS-style color string for the arrow.
        """
        x, y, z = self.x, self.y, self.z

        figure.add_trace(
            go.Scatter3d(
                x=[0, x],
                y=[0, y],
                z=[0, z],
                mode="lines",
                line=dict(color=color, width=8),
                hoverinfo="skip",
                name="state vector",
            )
        )
        # A small cone at the tip gives the line an arrowhead. The cone's
        # own direction vector is the (unnormalized) state vector itself;
        # a zero vector (only possible if x=y=z=0, i.e. purity=0) is
        # skipped since Plotly cannot orient a zero-length cone.
        magnitude = float(np.sqrt(x * x + y * y + z * z))
        if magnitude > 1e-9:
            figure.add_trace(
                go.Cone(
                    x=[x],
                    y=[y],
                    z=[z],
                    u=[x / magnitude * 0.15],
                    v=[y / magnitude * 0.15],
                    w=[z / magnitude * 0.15],
                    anchor="tip",
                    showscale=False,
                    colorscale=[[0, color], [1, color]],
                    hoverinfo="skip",
                    name="state vector tip",
                )
            )

    # ---------------------------------------------------------------- #
    # Dunder methods
    # ---------------------------------------------------------------- #
    def __repr__(self) -> str:
        return (
            f"BlochSphere(x={self.x:.4f}, y={self.y:.4f}, z={self.z:.4f}, "
            f"purity={self.purity:.4f})"
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, BlochSphere):
            return NotImplemented
        return np.allclose(self._amplitudes, other._amplitudes, atol=1e-9)

    def __hash__(self) -> int:
        return hash((round(self.x, 9), round(self.y, 9), round(self.z, 9)))
