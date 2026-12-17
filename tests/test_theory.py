import numpy as np
import pytest
from astropy import units

from preion.theory import Pee_model


def test_pee_model_construction(fast_pee_model):
    assert fast_pee_model.zre_h == 7.0
    assert fast_pee_model.tau > 0.


def test_xe_monotonic_in_redshift(fast_pee_model):
    z = np.linspace(0, 20, 50)
    xe = fast_pee_model.xe(z)
    # ionisation fraction should be ~1 well after reionisation (low z)
    # and drop towards 0 well before it (high z)
    assert xe[0] > xe[-1]
    assert 0. <= xe.min()
    assert xe.max() <= 1. + fast_pee_model.f + 1e-6  # allow for helium double-reionisation bump


def test_xe2tau_matches_init_tau(fast_pee_model):
    z = np.linspace(0, 30, 3000)
    tau_of_z = fast_pee_model.xe2tau(z)
    # xe2tau(z) is the *remaining* optical depth integrated from z out to
    # z.max(), so it starts at the model's total tau (z=0) and decreases
    # towards 0 as z grows past the reionisation era.
    assert tau_of_z[0] == pytest.approx(fast_pee_model.tau, rel=1e-6)
    assert tau_of_z[-1] == pytest.approx(0., abs=1e-6)
    assert np.all(np.diff(tau_of_z) <= 1e-12)


def test_check_ps_raises_on_negative():
    m = Pee_model(run_camb=False, verbose=False)
    with pytest.raises(ValueError):
        m.check_ps(np.array([1.0, -1.0, 2.0]))


def test_check_ps_raises_on_nan():
    m = Pee_model(run_camb=False, verbose=False)
    with pytest.raises(ValueError):
        m.check_ps(np.array([1.0, np.nan, 2.0]))


@pytest.mark.slow
def test_get_tau_and_ksz_with_camb(tiny_ells):
    m = Pee_model(
        zre_h=7.0, dz_h=1.5, alpha0=3.7, kappa=0.10,
        verbose=False, run_camb=True,
    )
    tau_ps = m.get_tau(ells=tiny_ells[0], signal='both', Dells=True)
    assert tau_ps.shape[0] == len(tiny_ells[0])
    assert np.all(np.isfinite(tau_ps))

    ksz_ps = m.get_ksz(ells=tiny_ells[1], signal='patchy', Dells=True)
    assert ksz_ps.shape[0] == len(tiny_ells[1])
    assert np.all(np.isfinite(ksz_ps))


@pytest.fixture(scope="module")
def camb_pee_model():
    """A single CAMB-backed Pee_model, shared across this module's slow
    tests to avoid re-running CAMB (~1 min) for each one."""
    return Pee_model(
        zre_h=7.0, dz_h=1.5, alpha0=3.7, kappa=0.10,
        verbose=False, run_camb=True,
    )


@pytest.mark.slow
def test_get_p21_positive_and_finite(camb_pee_model):
    k = np.logspace(-2, 0, 20)
    p21 = camb_pee_model.get_p21(k, 9.0, mK=True, log=False, pk_units=True)
    assert np.all(np.isfinite(p21))
    assert np.all(p21 > 0)


@pytest.mark.slow
def test_delta_nu_float_or_quantity(camb_pee_model):
    # get_cl21, get_tau_21_cross and get_BB_21_cross all accept delta_nu
    # either as a bare float (in MHz) or as an astropy Quantity.
    ells = np.array([500., 1000.])
    for func in (camb_pee_model.get_cl21,
                 camb_pee_model.get_tau_21_cross,
                 camb_pee_model.get_BB_21_cross):
        for dnu in (0., 8.):
            out_float = func(7.0, ells, Dells=True, delta_nu=dnu)
            out_qty = func(7.0, ells, Dells=True, delta_nu=dnu * units.MHz)
            assert out_float.unit == out_qty.unit
            np.testing.assert_allclose(out_float.value, out_qty.value)


@pytest.mark.slow
def test_get_cl21_with_camb(camb_pee_model):
    ells = np.array([500., 1000., 2000.])
    out = camb_pee_model.get_cl21(7.0, ells, Dells=True, delta_nu=0. * units.MHz)
    assert out.shape == ells.shape
    out.to(units.uK**2)
    assert np.all(np.isfinite(out))


@pytest.mark.slow
def test_get_cl21_nonzero_delta_nu_top_hat(camb_pee_model):
    ells = np.array([500., 1000., 2000.])
    out_zero = camb_pee_model.get_cl21(7.0, ells, Dells=True, delta_nu=0. * units.MHz)
    out_wide = camb_pee_model.get_cl21(7.0, ells, Dells=True, delta_nu=50. * units.MHz)
    assert np.all(np.isfinite(out_wide))
    assert np.all(out_wide > 0)
    assert not np.allclose(out_zero.value, out_wide.value)


@pytest.mark.slow
def test_get_tau_21_cross_with_camb(camb_pee_model):
    ells = np.array([500., 1000., 2000.])
    out = camb_pee_model.get_tau_21_cross(7.0, ells, Dells=True, delta_nu=0.)
    assert out.shape == ells.shape
    out.to(units.uK)
    assert np.all(np.isfinite(out))


@pytest.mark.slow
def test_get_BB_21_cross_with_camb(camb_pee_model):
    # Regression test for two bugs fixed in this method: (1) it used
    # self.tau_z_integ (evaluated on a fixed, unrelated module-level z
    # grid) instead of self.xe2tau(zlin) (its own local z grid), causing a
    # shape mismatch; (2) prefac_scat/prefac_scr were folded into the trapz
    # operand but not into the unit reattached afterward, and the final
    # conversion used units.uK instead of units.uK**2 (contradicting the
    # method's own docstring). A clean run with finite uK2 output for every
    # mode confirms both are fixed.
    ells = np.array([500., 1000., 2000.])
    for mode in ("scattering", "screening", "both"):
        out = camb_pee_model.get_BB_21_cross(7.0, ells, Dells=True, delta_nu=0., mode=mode)
        assert out.shape == ells.shape
        out.to(units.uK**2)
        assert np.all(np.isfinite(out))


@pytest.mark.slow
def test_get_BB_21_cross_multiple_z21(camb_pee_model):
    ells = np.array([500., 1000., 2000.])
    for z in (6.5, 7.5, 9.0):
        out = camb_pee_model.get_BB_21_cross(z, ells, Dells=True, delta_nu=0., mode='both')
        assert np.all(np.isfinite(out))


@pytest.mark.slow
def test_get_primary_spectra_column_layout_consistent(fast_pee_model):
    # a single lmax and an explicit grid both give [ell, TT, EE, TE, BB]
    full = fast_pee_model.get_primary_spectra(ells=300, Dells=True)
    assert full.shape == (301, 5)
    np.testing.assert_array_equal(full[:, 0], np.arange(301))
    some = fast_pee_model.get_primary_spectra(ells=[10, 100, 300], Dells=True)
    assert some.shape == (3, 5)
    np.testing.assert_allclose(some[:, 1:], full[[10, 100, 300], 1:])


@pytest.mark.slow
def test_get_primary_spectra_default_ells(fast_pee_model):
    assert fast_pee_model.get_primary_spectra().shape == (2001, 5)


# --- scattering B-modes (issue #2) ---

_BB_ELLS = np.array([100, 500, 1000])


@pytest.fixture(scope="module")
def fiducial_camb_model():
    from astropy import cosmology
    from preion.forecast.utils import _build_fiducial_model
    return _build_fiducial_model([7.0, 1.5, 3.7, 0.10], cosmology.Planck18, False)


@pytest.mark.slow
@pytest.mark.parametrize("signal, empty_col", [("patchy", 1), ("late-time", 0)])
def test_scattering_B_modes_single_component(fiducial_camb_model, signal, empty_col):
    bb = fiducial_camb_model.get_scattering_B_modes(_BB_ELLS, signal=signal, Dells=True)
    assert bb.shape == (_BB_ELLS.size, 2)
    assert np.all(bb[:, empty_col] == 0.)
    assert np.all(bb[:, 1 - empty_col] > 0.)


@pytest.mark.slow
def test_scattering_B_modes_components_consistent(fiducial_camb_model):
    both = fiducial_camb_model.get_scattering_B_modes(_BB_ELLS, signal='both', Dells=True)
    patchy = fiducial_camb_model.get_scattering_B_modes(_BB_ELLS, signal='patchy', Dells=True)
    late = fiducial_camb_model.get_scattering_B_modes(_BB_ELLS, signal='late-time', Dells=True)
    # same mask (z >= zend) for the patchy part
    np.testing.assert_allclose(both[:, 0], patchy[:, 0], rtol=1e-12)
    # 'both' late-time = total - patchy also holds the trapezoid straddling
    # zend, which the standalone late-time integral (z < zend) does not
    assert np.all(late[:, 1] <= both[:, 1])
    np.testing.assert_allclose(late[:, 1], both[:, 1], rtol=0.05)


@pytest.mark.slow
def test_scattering_B_modes_scale_as_Qrms_squared(fiducial_camb_model):
    bb1 = fiducial_camb_model.get_scattering_B_modes(_BB_ELLS, signal='both', Qrms=17.)
    bb2 = fiducial_camb_model.get_scattering_B_modes(_BB_ELLS, signal='both', Qrms=34.)
    np.testing.assert_allclose(bb2, 4. * bb1, rtol=1e-12)


@pytest.mark.slow
def test_B_modes_reference_values(fiducial_camb_model):
    """Reference D_ell^BB [uK^2] for the fiducial model
    zre=7, dz=1.5, alpha0=3.7, kappa=0.10 (Planck18 cosmology, Qrms=17 uK),
    at ell = 100, 500, 1000. The scattering total was computed with the code
    *before* the issue #2 fix (and must be unchanged by it); the per-component
    and total (scattering + screening) values were recorded after the fix,
    on 2026-12-17. Regression anchors, not an independent physics check."""
    rtol = 1e-3
    scat_total_ref = np.array([8.5473119363e-07, 6.1162765370e-06, 1.1557343820e-05])
    scat_patchy_ref = np.array([1.5360678667e-07, 2.7081979441e-06, 6.7685247478e-06])
    scat_late_ref = np.array([7.0112440696e-07, 3.4080785929e-06, 4.7888190727e-06])
    total_bb_ref = np.array([1.2990441268e-06, 1.5187765561e-05, 3.3898932457e-05])

    both = fiducial_camb_model.get_scattering_B_modes(_BB_ELLS, signal='both', Qrms=17., Dells=True)
    np.testing.assert_allclose(both.sum(axis=1), scat_total_ref, rtol=rtol)
    np.testing.assert_allclose(both[:, 0], scat_patchy_ref, rtol=rtol)
    np.testing.assert_allclose(both[:, 1], scat_late_ref, rtol=rtol)
    np.testing.assert_allclose(
        fiducial_camb_model.get_B_modes(_BB_ELLS, Dells=True, Qrms=17.), total_bb_ref, rtol=rtol)
