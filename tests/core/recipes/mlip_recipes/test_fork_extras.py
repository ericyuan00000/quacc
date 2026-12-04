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


def test_pick_calculator_newtonnet_missing(monkeypatch):
    monkeypatch.setitem(sys.modules, "newtonnet", None)

    with pytest.raises(ImportError):
        pick_calculator("newtonnet", model_path="best_model.pt")
