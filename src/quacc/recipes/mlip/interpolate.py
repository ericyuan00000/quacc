"""Path interpolation and highest-image recipes for reaction-path searches."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from ase.calculators.calculator import all_properties
from ase.calculators.singlepoint import SinglePointCalculator
from ase.mep import NEB

from quacc import job
from quacc.atoms.ts import geodesic_interpolate_wrapper
from quacc.recipes.mlip._base import pick_calculator

if TYPE_CHECKING:
    from typing import Any, Literal

    from ase.atoms import Atoms

    from quacc.types import FindHighestSchema, InterpolateSchema


@job
def interpolate_job(
    reactant_atoms: Atoms,
    product_atoms: Atoms,
    method: Literal["geodesic", "linear", "idpp"] = "geodesic",
    n_images: int = 10,
    interpolate_kwargs: dict[str, Any] | None = None,
) -> InterpolateSchema:
    """
    Interpolate an initial reaction path between a reactant and a product.

    Every interior image carries a copy of the reactant's `info` dictionary
    (e.g. charge and spin), which MLIPs such as UMA's omol task read. The
    input Atoms objects are not modified.

    Parameters
    ----------
    reactant_atoms
        Reactant Atoms object.
    product_atoms
        Product Atoms object, with the same atom ordering as the reactant.
    method
        Interpolation method:
        - `geodesic` calls [quacc.atoms.ts.geodesic_interpolate_wrapper][],
          which requires `geodesic-interpolate`. Every image, including both
          endpoints, carries the reactant's `info`.
        - `linear` and `idpp` call `ase.mep.NEB.interpolate()`. The endpoints
          are copies of the reactant and product.
    n_images
        Total number of images in the path, including the two endpoints.
    interpolate_kwargs
        Keyword arguments for the interpolation method: those of
        [quacc.atoms.ts.geodesic_interpolate_wrapper][] for `geodesic`
        (e.g. `perform_sweep`), or `mic` and `apply_constraint` of
        `ase.mep.NEB.interpolate()` for `linear` and `idpp`.

    Returns
    -------
    InterpolateSchema
        Dictionary of the interpolated images, the method, and the
        interpolation parameters. See the type-hint for the data structure.

    Raises
    ------
    ValueError
        If `n_images` leaves no image between the endpoints, or if `method`
        is not recognized.

    Examples
    --------
    >>> interpolate_job(reactant, product, method="geodesic", n_images=20)
    >>> interpolate_job(
    ...     reactant, product, method="idpp", interpolate_kwargs={"mic": True}
    ... )
    """
    if n_images < 3:
        msg = f"n_images must be at least 3 to include an image between the endpoints, not {n_images}."
        raise ValueError(msg)

    interpolate_kwargs = interpolate_kwargs or {}

    if method == "geodesic":
        images = geodesic_interpolate_wrapper(
            reactant_atoms, product_atoms, n_images=n_images, **interpolate_kwargs
        )
    elif method in ("linear", "idpp"):
        images = [reactant_atoms.copy() for _ in range(n_images - 1)]
        images.append(product_atoms.copy())
        NEB(images).interpolate(method=method, **interpolate_kwargs)
    else:
        msg = f"Unrecognized interpolation method {method}."
        raise ValueError(msg)

    return {
        "initial_images": images,
        "method": method,
        "parameters_interpolate": {"n_images": n_images} | interpolate_kwargs,
    }


@job
def find_highest_job(
    images: list[Atoms],
    library: Literal[
        "fairchem",
        "matcalc",
        "rootstock",
        "newtonnet",
        "torchani",
        "leftnet",
        "mace-off-finetuned",
        "orb-v2-finetuned",
    ],
    **calc_kwargs: Any,
) -> FindHighestSchema:
    """
    Find the highest-energy interior image of a reaction path.

    Every image is evaluated with one calculator from
    [quacc.recipes.mlip._base.pick_calculator][], and its energy, forces, and
    any other standard ASE property the calculator returned are frozen into
    its own `SinglePointCalculator` (non-standard results such as a Hessian
    are dropped). Per-image calculators matter because frames that share one
    calculator all report the last frame's results, e.g. in a multi-frame
    `ase.io.write()`. The input images are not modified.

    Parameters
    ----------
    images
        Images of the reaction path, including both endpoints.
    library
        MLIP library to use. See [quacc.recipes.mlip._base.pick_calculator][].
    **calc_kwargs
        Custom kwargs for the underlying MLIP library, all passed by keyword.
        See [quacc.recipes.mlip._base.pick_calculator][] for details.

    Returns
    -------
    FindHighestSchema
        Dictionary of the highest-energy interior image and its results, plus
        every image and its results. See the type-hint for the data
        structure.

    Raises
    ------
    ValueError
        If the path has no image between the endpoints.

    Examples
    --------
    >>> find_highest_job(images, "fairchem", name_or_path="uma-s-1p1", task_name="omol")
    """
    if len(images) < 3:
        msg = f"The path needs at least 3 images to have an interior image, not {len(images)}."
        raise ValueError(msg)

    calc = pick_calculator(library, **calc_kwargs)

    trajectory = []
    for image in images:
        atoms = image.copy()
        atoms.calc = calc
        atoms.get_potential_energy()
        atoms.get_forces()
        results = {
            key: value for key, value in calc.results.items() if key in all_properties
        }
        atoms.calc = SinglePointCalculator(atoms, **results)
        trajectory.append(atoms)

    trajectory_results = [atoms.calc.results for atoms in trajectory]
    energies = [results["energy"] for results in trajectory_results]
    highest_index = int(np.argmax(energies[1:-1])) + 1

    return {
        "atoms": trajectory[highest_index],
        "results": trajectory_results[highest_index],
        "trajectory": trajectory,
        "trajectory_results": trajectory_results,
    }
