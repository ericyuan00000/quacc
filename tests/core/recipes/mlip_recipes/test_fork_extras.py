"""Tests for the fork-only MLIP libraries."""

from __future__ import annotations

import sys
import types

import pytest
from ase.calculators.calculator import Calculator

from quacc.recipes.mlip._base import pick_calculator


class _FakeCalculator(Calculator):
    """Stand-in calculator that records how it was constructed."""

    implemented_properties = ("energy", "forces")

    def __init__(self, *args, **kwargs):
        super().__init__()
        self.args = args
        self.kwargs = kwargs


def _fake_module(name: str, **attrs) -> types.ModuleType:
    module = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    return module


@pytest.fixture(autouse=True)
def _clear_cache():
    """Clear pick_calculator's lru_cache before and after every test."""
    pick_calculator.__wrapped__.cache_clear()
    yield
    pick_calculator.__wrapped__.cache_clear()


@pytest.fixture
def fake_newtonnet(monkeypatch):
    modules = {
        "newtonnet": _fake_module("newtonnet", __version__="2.0.1"),
        "newtonnet.utils": _fake_module("newtonnet.utils"),
        "newtonnet.utils.ase_interface": _fake_module(
            "newtonnet.utils.ase_interface", MLAseCalculator=_FakeCalculator
        ),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)


@pytest.fixture
def fake_torchani(monkeypatch):
    modules = {
        "torchani": _fake_module("torchani", __version__="2.2.4"),
        "torchani.calculator": _fake_module(
            "torchani.calculator", ANICalculator=_FakeCalculator
        ),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)


@pytest.fixture
def fake_leftnet(monkeypatch):
    modules = {
        "oa_reactdiff": _fake_module("oa_reactdiff", __version__="0.1.0"),
        "oa_reactdiff.trainer": _fake_module("oa_reactdiff.trainer"),
        "oa_reactdiff.trainer.calculator": _fake_module(
            "oa_reactdiff.trainer.calculator", LeftNetCalculator=_FakeCalculator
        ),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)


@pytest.fixture
def fake_mace(monkeypatch):
    def mace_off_finetuned(**kwargs):
        return _FakeCalculator(**kwargs)

    modules = {
        "mace": _fake_module("mace", __version__="0.3.6"),
        "mace.calculators": _fake_module(
            "mace.calculators", mace_off_finetuned=mace_off_finetuned
        ),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)


@pytest.fixture
def fake_orb(monkeypatch):
    loaded = []

    def orb_v2_finetuned(weights_path):
        loaded.append(weights_path)
        return f"orb-v2 model from {weights_path}"

    modules = {
        "orb_models": _fake_module("orb_models", __version__="0.4.0"),
        "orb_models.forcefield": _fake_module("orb_models.forcefield"),
        "orb_models.forcefield.pretrained": _fake_module(
            "orb_models.forcefield.pretrained", orb_v2_finetuned=orb_v2_finetuned
        ),
        "orb_models.forcefield.calculator": _fake_module(
            "orb_models.forcefield.calculator", ORBCalculator=_FakeCalculator
        ),
    }
    modules["orb_models.forcefield"].pretrained = modules[
        "orb_models.forcefield.pretrained"
    ]
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    return loaded


@pytest.mark.usefixtures("fake_newtonnet")
def test_pick_calculator_newtonnet():
    calc = pick_calculator(
        "newtonnet",
        model_path="best_model.pt",
        properties=("energy", "forces"),
        device="cpu",
    )

    assert isinstance(calc, _FakeCalculator)
    assert calc.args == ()
    assert calc.kwargs == {
        "model_path": "best_model.pt",
        "properties": ("energy", "forces"),
        "device": "cpu",
    }
    assert calc.parameters["version"] == "2.0.1"


@pytest.mark.usefixtures("fake_newtonnet")
def test_pick_calculator_newtonnet_case_insensitive_and_cached():
    calc = pick_calculator("NewtonNet", model_path="best_model.pt")

    assert isinstance(calc, _FakeCalculator)
    assert pick_calculator("NewtonNet", model_path="best_model.pt") is calc


@pytest.mark.usefixtures("fake_torchani")
def test_pick_calculator_torchani():
    calc = pick_calculator("torchani", model_path="ani_ts1x.pt", device="cpu")

    assert isinstance(calc, _FakeCalculator)
    assert calc.kwargs == {"model_path": "ani_ts1x.pt", "device": "cpu"}
    assert calc.parameters["version"] == "2.2.4"


@pytest.mark.usefixtures("fake_leftnet")
def test_pick_calculator_leftnet():
    calc = pick_calculator("leftnet", weight_path="leftnet_ts1x.ckpt", device="cpu")

    assert isinstance(calc, _FakeCalculator)
    assert calc.kwargs == {"weight_path": "leftnet_ts1x.ckpt", "device": "cpu"}
    assert calc.parameters["version"] == "0.1.0"


@pytest.mark.usefixtures("fake_mace")
def test_pick_calculator_mace_off_finetuned():
    calc = pick_calculator("mace-off-finetuned", model="mace_ts1x.model", device="cpu")

    assert isinstance(calc, _FakeCalculator)
    assert calc.kwargs == {"model": "mace_ts1x.model", "device": "cpu"}
    assert calc.parameters["version"] == "0.3.6"


def test_pick_calculator_orb_v2_finetuned(fake_orb):
    calc_kwargs = {"weights_path": "orb_ts1x.ckpt", "device": "cpu"}
    calc = pick_calculator("orb-v2-finetuned", **calc_kwargs)

    assert fake_orb == ["orb_ts1x.ckpt"]
    assert isinstance(calc, _FakeCalculator)
    assert calc.args == ("orb-v2 model from orb_ts1x.ckpt",)
    assert calc.kwargs == {"device": "cpu"}
    assert calc.parameters["version"] == "0.4.0"
    assert calc_kwargs == {"weights_path": "orb_ts1x.ckpt", "device": "cpu"}


def test_pick_calculator_orb_v2_finetuned_default_weights(fake_orb):
    calc = pick_calculator("orb-v2-finetuned")

    assert fake_orb == [None]
    assert calc.kwargs == {}


@pytest.mark.parametrize(
    ("library", "module"),
    [
        ("newtonnet", "newtonnet"),
        ("torchani", "torchani"),
        ("leftnet", "oa_reactdiff"),
        ("mace-off-finetuned", "mace"),
        ("orb-v2-finetuned", "orb_models"),
    ],
)
def test_pick_calculator_fork_library_missing(monkeypatch, library, module):
    monkeypatch.setitem(sys.modules, module, None)

    with pytest.raises(ImportError):
        pick_calculator(library)
