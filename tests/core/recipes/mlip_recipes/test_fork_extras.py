"""Tests for the fork-only MLIP libraries and interpolation recipes."""

from __future__ import annotations

import sys
import types
from importlib.util import find_spec

import numpy as np
import pytest
from ase.atoms import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import read, write

from quacc.recipes.mlip._base import pick_calculator
from quacc.recipes.mlip.interpolate import find_highest_job, interpolate_job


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


# ---------------------------------------------------------------------------
# interpolate_job and find_highest_job
# ---------------------------------------------------------------------------

has_geodesic_interpolate = bool(find_spec("geodesic_interpolate"))
has_matcalc = bool(find_spec("matcalc") and find_spec("matgl"))


@pytest.fixture
def endpoints():
    reactant = Atoms(
        symbols="CCHHCHH",
        positions=[
            [1.4835950817281542, -1.0145410211301968, -0.13209027203235943],
            [0.8409564131524673, 0.018549610257914483, -0.07338809662321308],
            [-0.6399757891931867, 0.01763740851518944, 0.0581573443268891],
            [-1.0005576455546672, 1.0430257532387608, 0.22197240310602892],
            [1.402180736662139, 0.944112416574632, -0.12179540364365492],
            [-1.1216961389434357, -0.3883639833876232, -0.8769102842015071],
            [-0.9645026578514683, -0.6204201840686793, 0.9240543090678239],
        ],
        info={"charge": -1, "spin": 2},
    )
    product = Atoms(
        symbols="CCHHCHH",
        positions=[
            [1.348003553501624, 0.4819311116778978, 0.2752537177143993],
            [0.2386618286631742, -0.3433222966734429, 0.37705518940917926],
            [-0.9741307940518336, 0.07686022294949588, 0.08710778043683955],
            [-1.8314843503320921, -0.5547344604780035, 0.1639037492534953],
            [0.3801391040059668, -1.3793340533058087, 0.71035902765307],
            [1.9296265384257907, 0.622088341468767, 1.0901733942191298],
            [-1.090815880212625, 1.0965111343610956, -0.23791518420660265],
        ],
        info={"charge": -1, "spin": 2},
    )
    return reactant, product


def test_interpolate_job_linear(endpoints):
    reactant, product = endpoints
    reactant_ref, product_ref = reactant.copy(), product.copy()

    output = interpolate_job(reactant, product, method="linear", n_images=5)

    images = output["initial_images"]
    assert len(images) == 5
    assert output["method"] == "linear"
    assert output["parameters_interpolate"] == {"n_images": 5}
    assert images[0].positions == pytest.approx(reactant.positions)
    assert images[-1].positions == pytest.approx(product.positions)
    assert images[2].positions == pytest.approx(
        (reactant.positions + product.positions) / 2
    )
    for image in images:
        assert image.info == {"charge": -1, "spin": 2}
        assert image.info is not reactant.info
    assert reactant == reactant_ref
    assert reactant.info == reactant_ref.info
    assert product == product_ref


def test_interpolate_job_idpp(endpoints):
    reactant, product = endpoints

    output = interpolate_job(
        reactant, product, method="idpp", interpolate_kwargs={"mic": False}
    )

    images = output["initial_images"]
    assert len(images) == 10
    assert output["method"] == "idpp"
    assert output["parameters_interpolate"] == {"n_images": 10, "mic": False}
    assert images[0].positions == pytest.approx(reactant.positions)
    assert images[-1].positions == pytest.approx(product.positions)
    assert images[5].positions != pytest.approx(
        reactant.positions + 5 / 9 * (product.positions - reactant.positions)
    )
    assert all(image.calc is None for image in images)
    assert all(image.info == {"charge": -1, "spin": 2} for image in images)


@pytest.mark.skipif(
    not has_geodesic_interpolate, reason="geodesic-interpolate is not installed"
)
def test_interpolate_job_geodesic(endpoints):
    reactant, product = endpoints
    product.info = {}

    output = interpolate_job(
        reactant, product, n_images=6, interpolate_kwargs={"perform_sweep": False}
    )

    images = output["initial_images"]
    assert len(images) == 6
    assert output["method"] == "geodesic"
    assert output["parameters_interpolate"] == {"n_images": 6, "perform_sweep": False}
    assert all(image.info == {"charge": -1, "spin": 2} for image in images)
    assert product.info == {}


def test_interpolate_job_errors(endpoints):
    reactant, product = endpoints

    with pytest.raises(ValueError, match="n_images must be at least 3"):
        interpolate_job(reactant, product, method="linear", n_images=2)
    with pytest.raises(ValueError, match="Unrecognized interpolation method"):
        interpolate_job(reactant, product, method="spline")


class _TabulatedCalculator(Calculator):
    """Energy looked up from the x coordinate of the first atom."""

    implemented_properties = ("energy", "forces")

    def __init__(self, energies):
        super().__init__()
        self.energies = energies

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        index = round(self.atoms.positions[0, 0])
        forces = np.full((len(self.atoms), 3), float(index))
        self.results = {
            "energy": self.energies[index],
            "forces": forces,
            "hessian": np.zeros((3 * len(self.atoms), 3 * len(self.atoms))),
        }


@pytest.fixture
def tabulated_path():
    images = []
    for x in range(5):
        image = Atoms("H2", positions=[[x, 0, 0], [x, 0, 0.74]])
        image.info = {"charge": 0, "spin": 1}
        images.append(image)
    return images


@pytest.mark.skipif(not has_matcalc, reason="matcalc and matgl are not installed")
def test_find_highest_job_interior(tmp_path, monkeypatch, tabulated_path):
    monkeypatch.chdir(tmp_path)
    images = tabulated_path
    images[3].calc = SinglePointCalculator(images[3], energy=99.0)
    calc = _TabulatedCalculator(energies=(5.0, 1.0, 3.0, 2.0, 0.0))

    output = find_highest_job(images, "matcalc", name=calc)

    # The reactant endpoint is highest overall, but the TS guess is interior.
    assert output["atoms"].positions[0, 0] == pytest.approx(2.0)
    assert output["results"]["energy"] == pytest.approx(3.0)
    assert [r["energy"] for r in output["trajectory_results"]] == pytest.approx(
        [5.0, 1.0, 3.0, 2.0, 0.0]
    )
    assert "hessian" not in output["results"]
    assert output["atoms"].info == {"charge": 0, "spin": 1}

    # Each image owns its frozen results.
    calcs = [atoms.calc for atoms in output["trajectory"]]
    assert all(isinstance(c, SinglePointCalculator) for c in calcs)
    assert len({id(c) for c in calcs}) == 5
    assert output["atoms"] is output["trajectory"][2]
    write("path.xyz", output["trajectory"])
    assert [a.get_potential_energy() for a in read("path.xyz", ":")] == (
        pytest.approx([5.0, 1.0, 3.0, 2.0, 0.0])
    )
    assert read("path.xyz", "2").get_forces() == pytest.approx(np.full((2, 3), 2.0))

    # The input images are left untouched.
    assert images[0].calc is None
    assert images[3].calc.results == {"energy": 99.0}


def test_find_highest_job_too_few_images(tabulated_path):
    calc = _TabulatedCalculator(energies=(5.0, 1.0))

    with pytest.raises(ValueError, match="at least 3 images"):
        find_highest_job(tabulated_path[:2], "matcalc", name=calc)


@pytest.mark.skipif(not has_matcalc, reason="matcalc and matgl are not installed")
@pytest.mark.skipif(
    not has_geodesic_interpolate, reason="geodesic-interpolate is not installed"
)
def test_interpolate_then_find_highest_tensornet(tmp_path, monkeypatch, endpoints):
    monkeypatch.chdir(tmp_path)
    reactant, product = endpoints

    path = interpolate_job(reactant, product, n_images=7)["initial_images"]
    output = find_highest_job(path, "matcalc", name="TensorNet-PES-MatPES-PBE-2025.2")

    energies = [r["energy"] for r in output["trajectory_results"]]
    assert len(set(energies)) == 7
    assert output["results"]["energy"] == max(energies[1:-1])
    assert output["atoms"] is output["trajectory"][energies.index(max(energies[1:-1]))]
    assert np.shape(output["results"]["forces"]) == (7, 3)
    assert output["atoms"].info == {"charge": -1, "spin": 2}
    assert all(image.calc is None for image in path)


class _OnDemandHessianCalculator(Calculator):
    """Mimics the NewtonNet and Transition1x calculators' `get_hessian`."""

    implemented_properties = ["energy", "forces"]  # noqa: RUF012

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.hessian_calls = 0

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        self.results = {"energy": 0.0, "forces": np.zeros((len(self.atoms), 3))}

    def get_hessian(self, atoms):
        self.hessian_calls += 1
        n = 3 * len(atoms)
        return np.arange(n * n, dtype=np.float32).reshape(len(atoms), 3, len(atoms), 3)


def test_hessian_function_prefers_get_hessian():
    from quacc.recipes.mlip.ts import _get_hessian_function

    calc = _OnDemandHessianCalculator()
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]])

    hessian = _get_hessian_function("newtonnet", calc)(atoms)

    assert calc.hessian_calls == 1
    assert hessian.shape == (6, 6)
    assert hessian.dtype == np.float64
    assert hessian == pytest.approx(hessian.T)
    raw = np.arange(36, dtype=np.float64).reshape(6, 6)
    assert hessian == pytest.approx(0.5 * (raw + raw.T))
