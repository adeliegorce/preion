import numpy as np
import pytest
from astropy import units

pytest.importorskip("preion.forecast.utils")

from preion.parameters import telescope_specs
from preion.forecast.utils import (
    sample_var, noise, get_lbins, _survey_label, get_fsky_21cm,
    get_sensitivity, get_cl21_noise, invert_covariance,
)


def test_sample_var_shape_mismatch_raises():
    with pytest.raises(ValueError):
        sample_var(np.array([1., 2.]), np.array([1., 2., 3.]), 0.5)


def test_sample_var_with_fsky_float():
    ls = np.array([10., 20., 30.])
    dl = np.array([1., 1., 1.])
    out = sample_var(ls, dl, 0.5)
    expected = dl * np.sqrt(2. / 0.5 / (2. * ls + 1.))
    np.testing.assert_allclose(out, expected)


def test_sample_var_with_telescope_dict():
    ls = np.array([10., 20.])
    dl = np.array([1., 1.])
    out_dict = sample_var(ls, dl, {'fsky': 0.4})
    out_float = sample_var(ls, dl, 0.4)
    np.testing.assert_allclose(out_dict, out_float)


def test_noise_positive_and_scales_with_pol():
    ls = np.array([100, 500, 1000])
    tel = telescope_specs['SO-LAT']
    nl = noise(ls, tel, pol=False)
    nl_pol = noise(ls, tel, pol=True)
    assert np.all(nl > 0)
    np.testing.assert_allclose(nl_pol, nl * 2.)


def test_get_lbins_within_telescope_range():
    ells, edges, _ = get_lbins('CMB-HD')
    tel = telescope_specs['CMB-HD']
    assert ells.min() >= tel['lmin']
    assert ells.max() <= tel['lmax']
    assert edges.size == ells.size + 1


@pytest.mark.parametrize("tel", ["SO-SAT", "Planck", "CMB-HD"])
def test_get_lbins_dells_are_actual_bin_widths(tel):
    # SO-SAT's first bin (30-50) and Planck's clipped last bin (2000) are
    # narrower than the nominal Delta_ell.
    _, edges, dells = get_lbins(tel)
    np.testing.assert_allclose(dells, np.diff(edges))
    assert edges[0] == telescope_specs[tel]['lmin']
    assert edges[-1] <= telescope_specs[tel]['lmax']


def test_get_lbins_custom_edges_warns_on_nonstandard_width():
    with pytest.warns(UserWarning, match="Delta l diff"):
        get_lbins('Planck', lbin_edges=[30, 100, 300, 1000])


def test_get_lbins_custom_edges_dells_after_clipping():
    with pytest.warns(UserWarning):
        _, edges, dells = get_lbins('Planck', lbin_edges=[0, 50, 100, 2100])
    np.testing.assert_allclose(edges, [30, 50, 100, 2000])
    np.testing.assert_allclose(dells, [20, 50, 1900])


# --- tau reconstruction noise ---

_TAU_LMAX = 300
_TAU_TEL = {'noise': 5., 'fwhm': 30., 'lmin': 20, 'lmax': _TAU_LMAX}


def _requires_plancklens_wigner():
    pytest.importorskip("plancklens")
    from plancklens import utils_spin
    if not utils_spin.HASWIGNER:
        pytest.skip("plancklens built without its Wigner extension")


@pytest.fixture
def toy_tau_cls():
    """Toy (primary, lensed, tau) spectra up to _TAU_LMAX, columns
    [ell, TT, EE, BB, TE] (muK^2), with a small lensing contribution, and
    fixed screened spectra (a perturbed copy of the primary ones)."""
    ls = np.arange(_TAU_LMAX + 1)
    shape = np.r_[0., 0., 1. / (ls[2:] * (ls[2:] + 1.))]
    primary = np.c_[ls, 1e3 * shape, 10. * shape, 0. * shape, 50. * shape]
    lensed = np.c_[ls, 1.05e3 * shape, 10.5 * shape, 0.1 * shape, 52. * shape]
    tau_cls = 1e-7 * shape
    rng = np.random.default_rng(0)
    screened = {
        k: primary[:, i + 1] * (1. + 0.01 * rng.standard_normal(ls.size))
        for i, k in enumerate(['tt', 'ee', 'bb', 'te'])
    }
    screened['eb'] = screened['tb'] = 1e-3 * shape
    screened.update(et=screened['te'], be=screened['eb'], bt=screened['tb'])
    return primary, lensed, tau_cls, screened


def test_tau_nside():
    from preion.forecast.utils import tau_nside
    assert tau_nside(300) == 512
    assert tau_nside(512) == 512
    with pytest.warns(UserWarning):
        assert tau_nside(10000) == 8192


def test_tau_qe_inputs_epsilon(toy_tau_cls):
    from preion.forecast.utils import tau_qe_inputs
    primary, lensed, tau_cls, screened = toy_tau_cls
    kw = dict(existing_telescope=False, screened_cls=screened)
    _, ftl1, w1, ivf1 = tau_qe_inputs(_TAU_TEL, primary, lensed, tau_cls, **kw)
    # perfect delensing: weights are the primary spectra
    for i, k in enumerate(['tt', 'ee', 'bb', 'te']):
        np.testing.assert_array_equal(w1[k], primary[:, i + 1])
    _, ftl0, w0, _ = tau_qe_inputs(_TAU_TEL, primary, lensed, tau_cls,
                                   epsilon=0., epsilon_te=0., **kw)
    # no delensing: weights are the lensed spectra (BB stays primary)
    for i, k in enumerate(['tt', 'ee', 'te']):
        np.testing.assert_allclose(w0[k], lensed[:, [1, 2, 4][i]])
    np.testing.assert_array_equal(w0['bb'], primary[:, 3])
    # residual lensing lowers the filters (more power in the observed maps)
    lmin = _TAU_TEL['lmin']
    for k in 'teb':
        assert np.all(ftl0[k][lmin:] < ftl1[k][lmin:])
    # the filtered-map spectra are ftl * dat * ftl, so equal ftl on the diagonal
    for k in 'teb':
        np.testing.assert_allclose(ivf1[k + k], ftl1[k], rtol=1e-12)
    assert set(ivf1) == {'tt', 'ee', 'bb', 'te'}


def test_tau_qe_inputs_epsilon_array(toy_tau_cls):
    from preion.forecast.utils import tau_qe_inputs
    primary, lensed, tau_cls, screened = toy_tau_cls
    kw = dict(existing_telescope=False, screened_cls=screened)
    eps = np.full(_TAU_LMAX + 1, 0.3)
    a = tau_qe_inputs(_TAU_TEL, primary, lensed, tau_cls, epsilon=eps, epsilon_te=eps, **kw)
    b = tau_qe_inputs(_TAU_TEL, primary, lensed, tau_cls, epsilon=0.3, epsilon_te=0.3, **kw)
    for k in 'teb':
        np.testing.assert_array_equal(a[1][k], b[1][k])


def test_tau_qe_inputs_lmax_cuts(toy_tau_cls):
    from preion.forecast.utils import tau_qe_inputs
    primary, lensed, tau_cls, screened = toy_tau_cls
    kw = dict(existing_telescope=False, screened_cls=screened)
    lmax_ivf, ftl, _, ivf = tau_qe_inputs(_TAU_TEL, primary, lensed, tau_cls,
                                          lmax_t=200, lmax_p=250, **kw)
    assert lmax_ivf == 250
    assert np.all(ftl['t'][201:] == 0.) and np.all(ftl['t'][20:201] > 0.)
    for k in 'eb':
        assert ftl[k].size == 251 and np.all(ftl[k][20:] > 0.)
    assert np.all(ivf['tt'][201:] == 0.) and np.all(ivf['te'][201:] == 0.)
    # cuts above the telescope lmax are capped
    lmax_ivf, _, _, _ = tau_qe_inputs(_TAU_TEL, primary, lensed, tau_cls,
                                      lmax_t=1000, lmax_p=1000, **kw)
    assert lmax_ivf == _TAU_LMAX
    # cuts must stay above the telescope lmin
    with pytest.raises(AssertionError):
        tau_qe_inputs(_TAU_TEL, primary, lensed, tau_cls, lmax_t=10, **kw)


def _old_eb_tau_noise(tel, primary, screened):
    """EB tau noise as computed before the delensing options were added
    (perfect delensing, filtered-map spectra equal to the filters)."""
    import healpy as hp
    from plancklens import utils as plancklens_utils, qresp, nhl
    lmax = tel['lmax']
    nlev_p = tel['noise'] * np.sqrt(2.)
    cl_beam = hp.gauss_beam(fwhm=tel['fwhm'] * np.pi / 180 / 60, lmax=lmax)
    ftl = {}
    for k in 'teb':
        nlev = tel['noise'] if k == 't' else nlev_p
        ftl[k] = plancklens_utils.cli(screened[k + k][:lmax + 1] + (nlev / 60. / 180. * np.pi / cl_beam) ** 2)
        ftl[k][:tel['lmin']] *= 0.
    w = {k: primary[:, i + 1] for i, k in enumerate(['tt', 'ee', 'bb', 'te'])}
    w['eb'] = w['tb'] = np.zeros(lmax + 1)
    resp = qresp.get_response('f_eb', lmax, 'f', w, w, ftl, lmax_qlm=lmax)[0]
    n0 = nhl.get_nhl('f_eb', 'f_eb', w, {'ee': ftl['e'], 'bb': ftl['b']}, lmax, lmax)[0]
    return n0[:lmax + 1] * plancklens_utils.cli(resp) ** 2


@pytest.mark.slow
def test_tau_noise_defaults_match_previous_eb(toy_tau_cls):
    _requires_plancklens_wigner()
    from preion.forecast.utils import tau_noise
    primary, lensed, tau_cls, screened = toy_tau_cls
    n = tau_noise(_TAU_TEL, primary, lensed, tau_cls, is_cl=True,
                  existing_telescope=False, screened_cls=screened)
    ref = _old_eb_tau_noise(_TAU_TEL, primary, screened)
    np.testing.assert_allclose(n[20:], ref[20:], rtol=1e-8)


@pytest.mark.slow
def test_tau_noise_increases_with_lensing_residual(toy_tau_cls):
    _requires_plancklens_wigner()
    from preion.forecast.utils import tau_noise
    primary, lensed, tau_cls, screened = toy_tau_cls
    kw = dict(is_cl=True, existing_telescope=False, screened_cls=screened)
    n1 = tau_noise(_TAU_TEL, primary, lensed, tau_cls, **kw)
    n_b = tau_noise(_TAU_TEL, primary, lensed, tau_cls, epsilon=0.5, **kw)
    n_0 = tau_noise(_TAU_TEL, primary, lensed, tau_cls, epsilon=0., epsilon_te=0., **kw)
    sl = slice(20, None)
    assert np.all(n_b[sl] > n1[sl])
    assert np.all(n_0[sl] > n_b[sl])


@pytest.mark.slow
@pytest.mark.parametrize("key", ["ftt", "f_te", "f_tb", "f_eb"])
def test_tau_noise_all_keys(toy_tau_cls, key):
    _requires_plancklens_wigner()
    from preion.forecast.utils import tau_noise
    primary, lensed, tau_cls, screened = toy_tau_cls
    n = tau_noise(_TAU_TEL, primary, lensed, tau_cls, is_cl=True, key=key,
                  existing_telescope=False, screened_cls=screened, epsilon_te=0.5)
    assert n.size == _TAU_LMAX + 1
    assert np.all(np.isfinite(n[20:])) and np.all(n[20:] > 0.)


@pytest.mark.slow
def test_tau_noise_seed_is_reproducible(toy_tau_cls):
    _requires_plancklens_wigner()
    from preion.forecast.utils import tau_noise
    primary, lensed, tau_cls, _ = toy_tau_cls
    state = np.random.get_state()
    kw = dict(is_cl=True, existing_telescope=False, seed=3)
    n1 = tau_noise(_TAU_TEL, primary, lensed, tau_cls, **kw)
    n2 = tau_noise(_TAU_TEL, primary, lensed, tau_cls, **kw)
    np.testing.assert_array_equal(n1, n2)
    # the global numpy random state is restored
    np.testing.assert_array_equal(np.random.get_state()[1], state[1])


@pytest.mark.slow
def test_screened_cls_from_sims_realisations(toy_tau_cls):
    from preion.forecast.utils import screened_cls_from_sims
    primary, _, tau_cls, _ = toy_tau_cls
    state = np.random.get_state()
    one = screened_cls_from_sims(primary, tau_cls, 128, 200, n_realisations=1, seed=7)
    one_again = screened_cls_from_sims(primary, tau_cls, 128, 200, n_realisations=1, seed=7)
    three = screened_cls_from_sims(primary, tau_cls, 128, 200, n_realisations=3, seed=7)
    np.testing.assert_array_equal(np.random.get_state()[1], state[1])
    np.testing.assert_array_equal(one['ee'], one_again['ee'])
    assert set(one) == {'tt', 'ee', 'bb', 'te', 'eb', 'tb', 'et', 'be', 'bt'}
    assert one['tt'].size == 201
    # the first realisation does not depend on n_realisations:
    # the mean of 3 equals (rlz0 + rlz1 + rlz2) / 3 with rlz0 == `one`
    assert not np.allclose(three['tt'], one['tt'])
    rest = 3. * three['tt'] - one['tt']
    assert np.all(rest[2:] > 0.)
    # averaging reduces the scatter around the input spectrum
    ls = np.arange(30, 150)
    def scatter(cls):
        return np.std(cls['tt'][ls] / primary[ls, 1])
    assert scatter(three) < scatter(one)


# --- _survey_label ---

def test_survey_label_non_ska_without_n_fields():
    assert _survey_label("hera", "moderate") == "hera_moderate"


def test_survey_label_non_ska_ignores_n_fields():
    # n_fields is only ever meaningful for 'ska'; must not be appended here.
    assert _survey_label("hera", "moderate", n_fields=3) == "hera_moderate"


def test_survey_label_ska_without_n_fields():
    assert _survey_label("ska", "optimistic", ska_array="aast") == "ska_aast_optimistic"


def test_survey_label_ska_with_n_fields():
    # Matches a real file on disk: sensitivity_21cm/ska_aast_optimistic_3fields_*.
    assert _survey_label("ska", "optimistic", ska_array="aast", n_fields=3) == "ska_aast_optimistic_3fields"


def test_survey_label_ska_requires_ska_array():
    with pytest.raises(ValueError):
        _survey_label("ska", "optimistic")


# --- get_fsky_21cm ---

def test_get_fsky_21cm_known_telescopes_are_positive_and_small():
    for tel in ("hera", "ska", "mwa"):
        fsky = get_fsky_21cm(tel)
        assert 0. < float(fsky) < 1.


def test_get_fsky_21cm_ska_scales_with_n_fields():
    fsky1 = get_fsky_21cm("ska")
    fsky3 = get_fsky_21cm("ska", n_fields=3)
    assert np.isclose(float(fsky3), 3. * float(fsky1))


def test_get_fsky_21cm_unknown_telescope_raises():
    with pytest.raises(ValueError):
        get_fsky_21cm("bogus")


# --- get_sensitivity ---

def test_get_sensitivity_returns_callable_interpolator():
    sens = get_sensitivity("hera", "moderate")
    out = sens([6.8, 0.2])
    assert np.isfinite(out).all()
    assert (out >= 0).all()


def test_get_sensitivity_out_of_range_is_inf():
    sens = get_sensitivity("hera", "moderate")
    out = sens([6.8, 1e6])  # k far outside the tabulated range
    assert np.isinf(out).all()


def test_get_sensitivity_bogus_combination_raises():
    with pytest.raises(OSError):
        get_sensitivity("hera", "bogus_case")


def test_get_sensitivity_custom_sensitivity_dir(tmp_path):
    from preion.forecast.utils import _SENSITIVITY_DIR
    import shutil
    for f in ("hera_moderate_thermal_94.7.txt",):
        shutil.copy(f"{_SENSITIVITY_DIR}/{f}", tmp_path / f)
    sens = get_sensitivity("hera", "moderate", zs=[14.0], sensitivity_dir=str(tmp_path))
    assert np.isfinite(sens([14.0, 0.2])).all()


# --- get_cl21_noise ---

def test_get_cl21_noise_shape_and_units():
    sens = get_sensitivity("hera", "moderate")
    ells = np.array([500., 1000., 2000.])
    out = get_cl21_noise(sens, 7.0, ells, Dells=True, delta_nu=0.)
    assert out.shape == ells.shape
    out.to(units.uK**2)  # raises if not convertible
    assert np.all(np.isfinite(out) | np.isinf(out))


def test_get_cl21_noise_accepts_float_or_quantity_delta_nu():
    sens = get_sensitivity("hera", "moderate")
    ells = np.array([500., 1000., 2000.])
    out_float = get_cl21_noise(sens, 7.0, ells, Dells=True, delta_nu=50.)
    out_quantity = get_cl21_noise(sens, 7.0, ells, Dells=True, delta_nu=50. * units.MHz)
    np.testing.assert_allclose(out_float.value, out_quantity.value)


# --- invert_covariance ---

def test_invert_covariance_zeroes_infinite_variance():
    cov = np.diag([1., 2., np.inf, 4.])
    inv_cov = invert_covariance(cov)
    np.testing.assert_allclose(np.diagonal(inv_cov), [1., 0.5, 0., 0.25])
    assert np.all(inv_cov[2, :] == 0.)
    assert np.all(inv_cov[:, 2] == 0.)
    resid = np.array([1., 1., 1e12, 1.])  # arbitrarily large residual at the inf-variance index
    chi2 = resid.T.dot(inv_cov).dot(resid)
    assert np.isfinite(chi2)
    assert chi2 == pytest.approx(1. + 0.5 + 0.25)


def test_invert_covariance_handles_off_diagonal_terms():
    cov = np.array([[2.0, 0.5], [0.5, 1.0]])
    inv_cov = invert_covariance(cov)
    np.testing.assert_allclose(inv_cov, np.linalg.inv(cov))
