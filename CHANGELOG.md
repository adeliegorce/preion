# Changelog

## Unreleased

- `tau_noise` (#29) models imperfect delensing: `epsilon` (B) and
  `epsilon_te` (T, E, TE) are delensing efficiencies, and the residual
  lensing power `(1 - epsilon)(lensed - primary)` is added to the observed
  spectra and to the spectra in the QE weights. The default, 1, is perfect
  delensing, as before. It also takes `n_realisations` (average the screened
  spectra over several simulations), `screened_cls` (precomputed screened
  spectra, skipping the simulation) and `lmax_t`/`lmax_p` (separate maximum
  multipoles for T and for E, B). The computation is split into
  `tau_nside`, `screened_cls_from_sims` and `tau_qe_inputs`. `use_lensed` is
  removed: use `epsilon=epsilon_te=0` for fully lensed spectra. A given
  `seed` now draws different maps than before (each realisation is seeded
  from `np.random.SeedSequence(seed)`).
- `tau_noise` computes the full TT, EE, BB and TE spectra of the
  inverse-variance-filtered maps, so the T-based estimators (`ftt`,
  `f_te`, `f_tb`) give a correct N0; before, only the EE and BB spectra
  were passed, which was only valid for EB (#29).
- `make_autos_datapoints`, `make_cross_datapoints` take `epsilon` and
  `epsilon_te`, passed to `tau_noise`, and the run config takes the
  optional keys `delens_epsilon` and `delens_epsilon_te` (numbers in
  [0, 1], default 1) (#29).
- New `Pee_model.x_HII(z)`: the hydrogen ionised fraction (from `xe_recomb`
  to 1), with `xe(z) = x_HII + fHe x_h + x_HeII` (values of `xe`
  unchanged). `Pee` and the 21cm neutral fraction in `get_p21`/`get_cl21`,
  `get_tau_21_cross` and `get_BB_21_cross` now use `x_HII` instead of
  `xe / f`, which was capped at ~0.93 before HeII reionisation when
  `helium2=True` (#4). The 21cm signal and its crosses now vanish after
  reionisation, the 21cm power rises by ~5-15% during it, and kSZ, tau-tau
  and B-modes shift by a few percent. The packaged tutorial datapoints were
  generated with the previous model.
- `Pee_model.get_scattering_B_modes`: `signal='patchy'` (the default) and
  `'late-time'` no longer crash, and with `signal='both'` both components
  include the `Qrms**2` factor (the patchy one was ~290x too small, the
  late-time one too large). The total, and hence `get_B_modes`, is
  unchanged (#2).

Fixes for the minor bugs collected in #8:

- `Pee_model.get_ksz` with the emulator and `Dells=False`: correct D_ell to
  C_ell conversion (#9).
- `Pee_model.get_primary_spectra`: `ells=None` and scalar `ells` no longer
  crash (#10); output always has 5 columns `[ell, TT, EE, TE, BB]` (#11).
  Note: with a single `ells` value the result now also has a BB column.
- MCMC (`run_mcmc`) and prior-cache (`generate_prior_cache`) models are built
  at `theta_true` instead of `Pee_model` defaults (via `_build_fiducial_model`,
  moved to `preion.forecast.utils`), so the cached primary CMB
  spectra (and the `tau_prior` mean) correspond to the fiducial model;
  the caching behaviour is documented (#12).
- `get_lbins`: `dells` are the actual bin widths, after clipping (narrower
  first SAT bin and last clipped bin) (#13); the custom-edges width warning
  now fires (#14).
- `tau_noise` takes a `seed` (also `make_*_datapoints(seed=...)` and an
  optional `seed` config key) for reproducible mock covariances (#15); fixed
  nside warning formatting (#16); removed the unused `cls_ivf` (#17).
- `get_tau` no longer integrates beyond the P(k) interpolator's `z_max`
  (#18).
- `parameters.blobnames`: missing comma (#19).
- `preion-read-mcmc --with-zend` no longer mutates `read_mcmc.PARAM_NAMES`
  (#20).
- `run_mcmc` draws initial walkers that satisfy `zend_prior` (#22).

## 0.2.0

Added tau x 21cm cross-correlation forecasting alongside the existing
kSZ/tau/BB (auto) pipeline:

- New `data: tau21` config option, with `telescope_21`/`sensitivity_case`/
  `ska_array`/`n_fields` keys selecting the 21cm survey and
  `delta_nu`/`z21` selecting the cross-spectrum's frequency resolution and
  redshift(s).
- `preion.forecast.datapoints.make_cross_datapoints`/`load_cross_datapoints`.
- `preion.forecast.mcmc`'s `get_model`/`lnlike`/`lnprob`/`get_or_make_datapoints`
  are unified across both auto and cross configs (branching on `cfg['data']`)
  rather than duplicated; `plot_cross_obs` for mock-data plots. `run_mcmc`
  backfills `inv_cov_*` (and, for cross, `z21`/`delta_nu`) into `datapoints`
  if not already present, so datapoints obtained any way (not just via
  `get_or_make_datapoints`) work with it directly.
- `preion.forecast.read_mcmc.plot_cross_models`, `generate_prior_cache`
  (ported from the old `prior_distributions.py` script), and a
  `--with-prior-background` flag on `preion-compare-mcmc`.
- New optional `zend_prior`/`tau_prior` config keys, usable with **any**
  `data` value (not cross-only): a lower-limit prior on `zre-dz` and a
  Gaussian prior on the model's integrated optical depth.
- New optional `sensitivity_dir`/`lbin_edges` config keys; `ells` is now
  optional whenever `telescopes` is set (the grid then defaults to
  `get_lbins(telescope)`), for both auto and cross configs.
- `preion.forecast.utils.invert_covariance`: covariance inversion shared by
  auto and cross likelihoods, computed once per run instead of every MCMC
  step, and exact (not approximate) about excluding out-of-coverage,
  infinite-variance datapoints from the likelihood.
- Renamed the previously-auto-only, unmarked functions/notebook/config for
  symmetry with the new cross ones: `make_datapoints` -> `make_autos_datapoints`,
  `load_datapoints` -> `load_autos_datapoints`, `plot_obs` -> `plot_autos_obs`,
  `plot_models` -> `plot_autos_models`, `configs/config_tutorial_mcmc.yaml` ->
  `configs/config_tutorial_mcmc_autos.yaml`, `notebooks/forecast_tutorial.ipynb`
  -> `notebooks/forecast_tutorial_autos.ipynb`. The former `load_packaged_datapoints`
  convenience wrapper is gone entirely -- call `load_autos_datapoints`/
  `load_cross_datapoints` directly with the packaged `_PACKAGED_DATA_DIR`/
  `_PACKAGED_LABEL`/`_PACKAGED_CROSS_LABEL`/`_PACKAGED_CROSS_Z21` constants
  (see the tutorial notebooks for the exact call).
- Fixed two bugs in `theory.Pee_model.get_BB_21_cross` (unrelated to the
  cross-forecast port, found while adding test coverage for it): it used
  `self.tau_z_integ` (evaluated on an unrelated fixed z grid) instead of
  `self.xe2tau(zlin)` (its own local z grid), and returned `uK` instead of
  `uK**2` (contradicting its own docstring).
- Fixed a dormant bug in `make_autos_datapoints`/`make_cross_datapoints`
  where passing both `telescopes` and an explicit `ells` override together
  raised `IndexError` (a pre-existing variable-shadowing bug, exercised for
  the first time by the new "ells overrides the telescope-derived grid"
  feature).

## 0.1.0

Initial release: `preion.theory.Pee_model` (kSZ, tau-tau, 21cm, B-mode
power spectra) and the auto (kSZ/tau/BB) MCMC forecast pipeline
(`preion.forecast`).
