import copy

import numpy as np
import pytest
import yaml

pytest.importorskip("preion.forecast.config")

from preion.forecast.config import build_ells, cfg_title, load_config, run_label

# Base config built inline rather than read from configs/, so these tests
# don't depend on a run config that may be edited, moved or deleted.
_BASE_CFG = {
    "label": "unittest", "title": "Unit test", "data": "all",
    "theta_true": [7.0, 1.5, 3.7, 0.10],
    "log_kappa": True, "niterations": 10, "nwalkers": 8, "fsky": 1.0,
    "use_ksz_emulator": False, "overwrite": True, "plot": False, "progress": True,
    "telescopes": None, "output_dir": ".",
    "ells": {
        "tau": {"start": 100, "stop": 5000, "step": 100},
        "ksz": {"start": 1000, "stop": 8000, "step": 500},
        "bb": {"start": 10, "stop": 1000, "num": 50},
    },
}


@pytest.fixture
def full_cfg_dict():
    """A complete, valid config dict (no load_config validation applied yet)
    so tests can mutate it and dump it to YAML to check load_config's
    validation in isolation."""
    return copy.deepcopy(_BASE_CFG)


@pytest.fixture
def cfg(tmp_path, full_cfg_dict):
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.dump(full_cfg_dict))
    return load_config(path)


def test_load_config_defaults(cfg):
    assert cfg["label"] == "unittest"
    assert cfg["data"] == "all"
    assert cfg["theta_true"] == [7.0, 1.5, 3.7, 0.10]
    assert cfg["nwalkers"] == 8


def test_load_config_rejects_bad_data(tmp_path, full_cfg_dict):
    full_cfg_dict["data"] = "bogus"
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.dump(full_cfg_dict))
    with pytest.raises(ValueError):
        load_config(bad)


def test_load_config_requires_all_keys(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("data: all\n")
    with pytest.raises(KeyError):
        load_config(bad)


def test_load_config_requires_ells_entries(tmp_path, full_cfg_dict):
    del full_cfg_dict["ells"]["bb"]
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.dump(full_cfg_dict))
    with pytest.raises(KeyError):
        load_config(bad)


def test_load_config_rejects_mixed_ells_keys(tmp_path, full_cfg_dict):
    # Has both 'step' and 'num': not one of the two valid key sets.
    full_cfg_dict["ells"]["bb"] = {
        "start": 100, "stop": 5000, "step": 100, "num": 50,
    }
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.dump(full_cfg_dict))
    with pytest.raises(ValueError):
        load_config(bad)


def test_load_config_accepts_either_ells_keyset(tmp_path, full_cfg_dict):
    # Either {start, stop, step} or {start, stop, num} is valid for any entry.
    full_cfg_dict["ells"]["bb"] = {"start": 100, "stop": 5000, "step": 100}
    ok = tmp_path / "ok.yaml"
    ok.write_text(yaml.dump(full_cfg_dict))
    load_config(ok)


@pytest.mark.parametrize("key", ["delens_epsilon", "delens_epsilon_te"])
@pytest.mark.parametrize("value", [-0.1, 1.5, "half", True, [0.5]])
def test_load_config_rejects_bad_delensing(tmp_path, full_cfg_dict, key, value):
    full_cfg_dict[key] = value
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.dump(full_cfg_dict))
    with pytest.raises(ValueError):
        load_config(bad)


def test_load_config_accepts_delensing(tmp_path, full_cfg_dict):
    full_cfg_dict["delens_epsilon"] = 0.5
    full_cfg_dict["delens_epsilon_te"] = 0
    ok = tmp_path / "ok.yaml"
    ok.write_text(yaml.dump(full_cfg_dict))
    cfg = load_config(ok)
    assert cfg["delens_epsilon"] == 0.5 and cfg["delens_epsilon_te"] == 0


def test_build_ells_shapes(cfg):
    ells_tau, ells_ksz, ells_bb = build_ells(cfg)
    assert np.all(ells_tau == np.arange(100, 5000, step=100))
    assert np.all(ells_ksz == np.arange(1000, 8000, step=500))
    assert ells_bb.size == 50
    assert ells_bb[0] == 10
    assert ells_bb[-1] == 1000


def test_build_ells_step_based_bb(tmp_path, full_cfg_dict):
    # bb given a {start, stop, step} spec instead of {start, stop, num}
    # should build with np.arange, same as tau/ksz.
    full_cfg_dict["ells"]["bb"] = {"start": 100, "stop": 5000, "step": 100}
    ok = tmp_path / "ok.yaml"
    ok.write_text(yaml.dump(full_cfg_dict))
    cfg = load_config(ok)
    _, _, ells_bb = build_ells(cfg)
    assert np.all(ells_bb == np.arange(100, 5000, step=100))


@pytest.mark.parametrize("data,expected", [
    ("bb", "unittest_bb_only"),
    ("ksz", "unittest_ksz_only"),
    ("tau", "unittest_tau_only"),
    ("all", "unittest_all"),
])
def test_run_label(cfg, data, expected):
    assert run_label(cfg, data) == expected


def test_run_label_rejects_bad_data(cfg):
    with pytest.raises(ValueError):
        run_label(cfg, "bogus")


def test_cfg_title_uses_title_when_set(cfg):
    assert cfg["title"] == "Unit test"
    assert cfg_title(cfg) == "Unit test"


def test_cfg_title_falls_back_to_run_label(tmp_path, full_cfg_dict):
    del full_cfg_dict["title"]
    ok = tmp_path / "no_title.yaml"
    ok.write_text(yaml.dump(full_cfg_dict))
    cfg = load_config(ok)
    assert cfg_title(cfg) == run_label(cfg)
