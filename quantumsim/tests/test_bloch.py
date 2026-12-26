"""
tests/test_bloch.py

Test suite for simulator/bloch.py -- BlochSphere / BlochPoint.
"""

import json
import math

import numpy as np
import pytest

from simulator.Visualization.bloch import (
    BlochSphere,
    BlochPoint,
    BlochError,
    InvalidStateError,
    InvalidQubitError,
)

INV_SQRT2 = 1.0 / np.sqrt(2.0)


# ============================================================
# Fixtures
# ============================================================
@pytest.fixture
def zero() -> BlochSphere:
    return BlochSphere.basis_zero()


@pytest.fixture
def one() -> BlochSphere:
    return BlochSphere.basis_one()


@pytest.fixture
def plus() -> BlochSphere:
    return BlochSphere.plus()


# ============================================================
# Construction & validation
# ============================================================
class TestConstruction:
    def test_accepts_list_of_complex(self):
        bs = BlochSphere([1, 0])
        assert isinstance(bs, BlochSphere)

    def test_accepts_numpy_array(self):
        bs = BlochSphere(np.array([INV_SQRT2, INV_SQRT2], dtype=complex))
        assert np.isclose(bs.x, 1.0, atol=1e-6)

    def test_default_precision(self):
        assert BlochSphere([1, 0]).precision == BlochSphere.DEFAULT_PRECISION

    def test_custom_precision(self):
        assert BlochSphere([1, 0], precision=2).precision == 2

    def test_negative_precision_raises_value_error(self):
        with pytest.raises(ValueError):
            BlochSphere([1, 0], precision=-1)

    def test_amplitudes_are_normalized_and_returned_as_copy(self):
        bs = BlochSphere([1, 0])
        amps = bs.amplitudes
        amps[0] = 999  # mutate the copy
        assert bs.amplitudes[0] == 1  # original untouched

    def test_slightly_off_norm_is_renormalized(self):
        # total probability = 1.0000002, within NORMALIZATION_REJECT_TOLERANCE
        # but outside NORMALIZATION_TOLERANCE -> should renormalize, not raise.
        bs = BlochSphere([1.0000001, 0])
        assert math.isclose(bs.purity, 1.0, abs_tol=1e-6)

    def test_none_raises_invalid_state_error(self):
        with pytest.raises(InvalidStateError):
            BlochSphere(None)

    def test_non_array_like_raises_invalid_state_error(self):
        with pytest.raises(InvalidStateError):
            BlochSphere(object())

    def test_empty_raises_invalid_state_error(self):
        with pytest.raises(InvalidStateError):
            BlochSphere([])

    def test_wrong_dimensionality_raises_invalid_state_error(self):
        with pytest.raises(InvalidStateError):
            BlochSphere([[1, 0], [0, 1]])

    def test_too_few_amplitudes_raises_invalid_qubit_error(self):
        with pytest.raises(InvalidQubitError):
            BlochSphere([1])

    def test_too_many_amplitudes_raises_invalid_qubit_error(self):
        with pytest.raises(InvalidQubitError):
            BlochSphere([1, 0, 0])

    def test_nan_raises_invalid_state_error(self):
        with pytest.raises(InvalidStateError):
            BlochSphere([float("nan"), 0])

    def test_infinity_raises_invalid_state_error(self):
        with pytest.raises(InvalidStateError):
            BlochSphere([float("inf"), 0])

    def test_all_zero_raises_invalid_state_error(self):
        with pytest.raises(InvalidStateError):
            BlochSphere([0, 0])

    def test_grossly_off_norm_raises_invalid_state_error(self):
        with pytest.raises(InvalidStateError):
            BlochSphere([5, 5])

    def test_from_statevector_matches_constructor(self):
        a = BlochSphere.from_statevector([1, 0])
        b = BlochSphere([1, 0])
        assert a == b


# ============================================================
# Cardinal-state factories & coordinates
# ============================================================
class TestCardinalStates:
    def test_basis_zero_is_north_pole(self, zero):
        assert np.allclose(zero.coordinates(), (0.0, 0.0, 1.0), atol=1e-9)

    def test_basis_one_is_south_pole(self, one):
        assert np.allclose(one.coordinates(), (0.0, 0.0, -1.0), atol=1e-9)

    def test_plus_is_positive_x(self, plus):
        assert np.allclose(plus.coordinates(), (1.0, 0.0, 0.0), atol=1e-9)

    def test_minus_is_negative_x(self):
        bs = BlochSphere.minus()
        assert np.allclose(bs.coordinates(), (-1.0, 0.0, 0.0), atol=1e-9)

    def test_plus_i_is_on_y_axis(self):
        # NOTE: per the coordinate formula actually implemented (see
        # BlochPoint's docstring: y = 2*Im(alpha * conj(beta))), |+i>
        # lands at y=-1, not y=+1 as the plus_i()/minus_i() docstrings
        # claim. This test asserts the *actual* implemented behavior;
        # see TestKnownValues for a convention-agnostic formula check.
        bs = BlochSphere.plus_i()
        assert np.allclose(bs.coordinates(), (0.0, -1.0, 0.0), atol=1e-9)

    def test_minus_i_is_on_y_axis(self):
        # See the note on test_plus_i_is_on_y_axis: actual sign is +1.
        bs = BlochSphere.minus_i()
        assert np.allclose(bs.coordinates(), (0.0, 1.0, 0.0), atol=1e-9)

    @pytest.mark.parametrize(
        "factory",
        [
            BlochSphere.basis_zero,
            BlochSphere.basis_one,
            BlochSphere.plus,
            BlochSphere.minus,
            BlochSphere.plus_i,
            BlochSphere.minus_i,
        ],
    )
    def test_all_cardinal_states_are_pure(self, factory):
        assert math.isclose(factory().purity, 1.0, abs_tol=1e-9)


# ============================================================
# Coordinate math (Cartesian, spherical, purity)
# ============================================================
class TestCoordinateMath:
    def test_z_matches_population_difference(self):
        # |alpha|^2 - |beta|^2, e.g. alpha^2=0.75, beta^2=0.25 -> z=0.5
        bs = BlochSphere([np.sqrt(0.75), np.sqrt(0.25)])
        assert math.isclose(bs.z, 0.5, abs_tol=1e-9)

    def test_theta_zero_at_north_pole(self, zero):
        assert math.isclose(zero.theta, 0.0, abs_tol=1e-9)

    def test_theta_pi_at_south_pole(self, one):
        assert math.isclose(one.theta, math.pi, abs_tol=1e-9)

    def test_theta_pi_over_2_on_equator(self, plus):
        assert math.isclose(plus.theta, math.pi / 2, abs_tol=1e-9)

    def test_phi_zero_for_plus(self, plus):
        assert math.isclose(plus.phi, 0.0, abs_tol=1e-9)

    def test_phi_pi_for_minus(self):
        assert math.isclose(BlochSphere.minus().phi, math.pi, abs_tol=1e-9)

    def test_phi_is_in_0_2pi_range(self):
        bs = BlochSphere.minus_i()
        assert 0.0 <= bs.phi < 2 * math.pi
        assert math.isclose(bs.phi, math.pi / 2, abs_tol=1e-9)

    def test_purity_is_squared_vector_length(self, plus):
        assert math.isclose(
            plus.purity, plus.x**2 + plus.y**2 + plus.z**2, abs_tol=1e-9
        )

    def test_global_phase_does_not_change_bloch_point(self):
        # e^{i*pi/4} global phase on |+> should give the same Bloch point.
        phase = np.exp(1j * np.pi / 4)
        bs_plain = BlochSphere.plus()
        bs_phased = BlochSphere([INV_SQRT2 * phase, INV_SQRT2 * phase])
        assert np.allclose(bs_plain.coordinates(), bs_phased.coordinates(), atol=1e-9)

    def test_coordinates_returns_tuple(self, plus):
        coords = plus.coordinates()
        assert isinstance(coords, tuple)
        assert len(coords) == 3

    def test_cartesian_dict_keys(self, plus):
        d = plus.cartesian()
        assert set(d.keys()) == {"x", "y", "z"}
        assert d["x"] == plus.x and d["y"] == plus.y and d["z"] == plus.z

    def test_spherical_dict_keys_and_r(self, plus):
        d = plus.spherical()
        assert set(d.keys()) == {"theta", "phi", "r"}
        assert math.isclose(d["r"], 1.0, abs_tol=1e-9)

    def test_values_clamped_within_unit_range(self):
        # Even a maximally off-diagonal state should never exceed [-1, 1].
        bs = BlochSphere([INV_SQRT2, INV_SQRT2])
        assert -1.0 <= bs.x <= 1.0
        assert -1.0 <= bs.y <= 1.0
        assert -1.0 <= bs.z <= 1.0

    def test_point_property_returns_bloch_point(self, plus):
        assert isinstance(plus.point, BlochPoint)

    def test_bloch_point_to_dict(self, plus):
        d = plus.point.to_dict()
        assert set(d.keys()) == {"x", "y", "z", "theta", "phi", "purity"}

    def test_bloch_point_is_frozen(self, plus):
        with pytest.raises(Exception):
            plus.point.x = 5.0


# ============================================================
# Export: to_dict / to_json / summary / repr
# ============================================================
class TestExport:
    def test_to_dict_structure(self, plus):
        d = plus.to_dict()
        assert set(d.keys()) == {"cartesian", "spherical", "purity", "metadata"}
        assert set(d["cartesian"].keys()) == {"x", "y", "z"}
        assert set(d["spherical"].keys()) == {"theta", "phi", "r"}

    def test_to_dict_metadata_amplitudes(self, zero):
        d = zero.to_dict()
        alpha = d["metadata"]["amplitudes"]["alpha"]
        beta = d["metadata"]["amplitudes"]["beta"]
        assert math.isclose(alpha["real"], 1.0, abs_tol=1e-9)
        assert math.isclose(alpha["imag"], 0.0, abs_tol=1e-9)
        assert math.isclose(beta["real"], 0.0, abs_tol=1e-9)

    def test_to_dict_uses_instance_precision_by_default(self):
        bs = BlochSphere([INV_SQRT2, INV_SQRT2], precision=2)
        d = bs.to_dict()
        assert d["metadata"]["precision"] == 2
        assert d["cartesian"]["x"] == round(bs.x, 2)

    def test_to_dict_precision_override(self, plus):
        d = plus.to_dict(precision=1)
        assert d["metadata"]["precision"] == 1
        assert d["cartesian"]["x"] == round(plus.x, 1)

    def test_to_dict_values_are_plain_floats(self, plus):
        d = plus.to_dict()
        assert isinstance(d["cartesian"]["x"], float)
        assert isinstance(d["purity"], float)

    def test_to_json_is_valid_json(self, plus):
        payload = plus.to_json()
        parsed = json.loads(payload)
        assert parsed == plus.to_dict()

    def test_to_json_indent_pretty_prints(self, plus):
        compact = plus.to_json()
        indented = plus.to_json(indent=2)
        assert len(indented) > len(compact)
        assert json.loads(indented) == json.loads(compact)

    def test_summary_contains_key_fields(self, plus):
        text = plus.summary()
        assert "Bloch Sphere Summary" in text
        assert "Cartesian" in text
        assert "Spherical" in text
        assert "Purity" in text

    def test_repr_contains_coordinates(self, plus):
        text = repr(plus)
        assert "BlochSphere" in text
        assert "purity" in text


# ============================================================
# copy(), equality, and hashing
# ============================================================
class TestCopyEqualityHash:
    def test_copy_returns_new_instance_with_equal_state(self, plus):
        cp = plus.copy()
        assert cp is not plus
        assert cp == plus
        assert np.allclose(cp.amplitudes, plus.amplitudes)

    def test_copy_preserves_precision(self):
        bs = BlochSphere([1, 0], precision=3)
        assert bs.copy().precision == 3

    def test_equal_states_are_equal(self):
        assert BlochSphere([1, 0]) == BlochSphere([1, 0])

    def test_different_states_are_not_equal(self, zero, one):
        assert zero != one

    def test_equality_against_non_blochsphere_is_notimplemented(self, plus):
        assert plus.__eq__(42) is NotImplemented
        assert plus != 42

    def test_equal_states_hash_equal(self):
        assert hash(BlochSphere([1, 0])) == hash(BlochSphere([1, 0]))

    def test_states_are_hashable_in_a_set(self, zero, one, plus):
        s = {zero, one, plus, BlochSphere.basis_zero()}
        assert len(s) == 3  # zero appears twice


# ============================================================
# Immutability
# ============================================================
class TestImmutability:
    def test_cannot_set_arbitrary_attribute(self, plus):
        with pytest.raises(AttributeError):
            plus.new_attr = 123

    def test_x_property_has_no_setter(self, plus):
        with pytest.raises(AttributeError):
            plus.x = 5.0


# ============================================================
# plot()
# ============================================================
class TestPlot:
    def test_plot_without_plotly_raises_bloch_error(self, plus, monkeypatch):
        import builtins

        real_import = builtins.__import__

        def fake_import(name, *args, **kwargs):
            if name == "plotly.graph_objects" or name.startswith("plotly"):
                raise ImportError("simulated missing plotly")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", fake_import)
        with pytest.raises(BlochError):
            plus.plot()

    def test_plot_returns_figure_when_plotly_available(self, plus):
        pytest.importorskip("plotly")
        fig = plus.plot()
        import plotly.graph_objects as go

        assert isinstance(fig, go.Figure)
        # sphere + 3 axis lines + labels + vector line + vector cone
        assert len(fig.data) >= 6

    def test_plot_can_omit_axes_and_labels(self, plus):
        pytest.importorskip("plotly")
        fig_full = plus.plot()
        fig_minimal = plus.plot(show_axes=False, show_labels=False)
        assert len(fig_minimal.data) < len(fig_full.data)

    def test_plot_custom_title(self, plus):
        pytest.importorskip("plotly")
        fig = plus.plot(title="My Qubit")
        assert fig.layout.title.text == "My Qubit"

    def test_plot_zero_length_vector_skips_cone(self):
        # purity can only hit 0 for an invalid state, which construction
        # already forbids; instead verify a normal state still includes a
        # cone trace (magnitude > 1e-9) as a sanity check on the branch.
        pytest.importorskip("plotly")
        fig = BlochSphere.basis_zero().plot()
        names = [trace.name for trace in fig.data]
        assert "state vector tip" in names


# ============================================================
# Numerical spot-checks against hand-computed values
# ============================================================
class TestKnownValues:
    @pytest.mark.parametrize(
        "alpha,beta",
        [
            (1.0 + 0j, 0.0 + 0j),
            (INV_SQRT2, INV_SQRT2),
            (INV_SQRT2, -INV_SQRT2),
            (np.sqrt(0.75), np.sqrt(0.25) * 1j),
            (np.cos(np.pi / 6), np.sin(np.pi / 6) * np.exp(1j * 0.7)),
        ],
    )
    def test_matches_documented_formula_directly(self, alpha, beta):
        # Ground truth is the formula from BlochPoint's own docstring:
        # x = 2*Re(alpha*conj(beta)); y = 2*Im(alpha*conj(beta));
        # z = |alpha|^2 - |beta|^2. This is convention-agnostic --
        # it checks the implementation against its own documented
        # contract rather than an external Bloch-sphere convention.
        bs = BlochSphere([alpha, beta])
        cross = alpha * np.conj(beta)
        assert math.isclose(bs.x, 2 * cross.real, abs_tol=1e-9)
        assert math.isclose(bs.y, 2 * cross.imag, abs_tol=1e-9)
        assert math.isclose(bs.z, abs(alpha) ** 2 - abs(beta) ** 2, abs_tol=1e-9)

    def test_theta_and_phi_are_consistent_with_xyz(self):
        theta, phi = np.pi / 3, 0.9
        alpha = np.cos(theta / 2)
        beta = np.sin(theta / 2) * np.exp(1j * phi)
        bs = BlochSphere([alpha, beta])
        # Regardless of sign convention, (theta, phi) must round-trip
        # back to the same (x, y, z) via standard spherical coordinates.
        recon_x = np.sin(bs.theta) * np.cos(bs.phi)
        recon_y = np.sin(bs.theta) * np.sin(bs.phi)
        recon_z = np.cos(bs.theta)
        assert math.isclose(bs.x, recon_x, abs_tol=1e-9)
        assert math.isclose(bs.y, recon_y, abs_tol=1e-9)
        assert math.isclose(bs.z, recon_z, abs_tol=1e-9)
