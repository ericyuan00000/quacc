"""Common utility functions for universal machine-learned interatomic potentials."""

from __future__ import annotations

from functools import lru_cache, wraps
from importlib.util import find_spec
from logging import getLogger
from typing import TYPE_CHECKING, cast

from monty.dev import requires

has_frozen = bool(find_spec("frozendict"))
has_torch = bool(find_spec("torch"))

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Any, Literal

    from ase.calculators.calculator import BaseCalculator
    from fairchem.core.units.mlip_unit.predict import MLIPPredictUnit


LOGGER = getLogger(__name__)


@requires(has_frozen, "frozendict must be installed. Run pip install frozendict.")
def freezeargs(func: Callable) -> Callable:
    """
    Convert a mutable dictionary into immutable.
    Useful to make sure dictionary args are compatible with cache
    From https://stackoverflow.com/a/53394430

    Parameters
    ----------
    func
        Function to be wrapped.

    Returns
    -------
    Callable
        Wrapped function with frozen dictionary arguments.
    """
    from frozendict import frozendict

    @wraps(func)
    def wrapped(*args: Any, **kwargs: Any) -> Any:
        args = tuple(frozendict(arg) if isinstance(arg, dict) else arg for arg in args)
        kwargs = {
            k: frozendict(v) if isinstance(v, dict) else v for k, v in kwargs.items()
        }
        return func(*args, **kwargs)

    return wrapped


@freezeargs
@lru_cache
def pick_calculator(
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
) -> BaseCalculator:
    """
    Instantiate an ASE calculator from one of the supported MLIP libraries.

    !!! Warning "Calculators are cached and shared within a process"

        Calculators are cached so that each model is only loaded once per
        Python process. Every MLIP job in the same process that requests the
        same library and kwargs therefore uses the *same* calculator object,
        including its `results` and `directory`. ASE calculators are not
        thread-safe, so do not run these MLIP jobs concurrently in multiple
        threads of one process (e.g. a Dask worker with several threads, or
        Parsl's `ThreadPoolExecutor` with more than one worker). Use one
        thread per worker process instead.

    Parameters
    ----------
    library
        MLIP library to use:
        - `fairchem` passes `**calc_kwargs` to `FAIRChemCalculator.from_model_checkpoint()`
        - `matcalc` passes `**calc_kwargs` to `matcalc.load_fp()`
        - `rootstock` passes `**calc_kwargs` to `rootstock.RootstockCalculator()`
        - `newtonnet` passes `**calc_kwargs` to
          `newtonnet.utils.ase_interface.MLAseCalculator()` (NewtonNet 2.x)
        - `torchani` passes `**calc_kwargs` to
          `torchani.calculator.ANICalculator()`
        - `leftnet` passes `**calc_kwargs` to
          `oa_reactdiff.trainer.calculator.LeftNetCalculator()`
        - `mace-off-finetuned` passes `**calc_kwargs` to
          `mace.calculators.mace_off_finetuned()`
        - `orb-v2-finetuned` passes `weights_path` to
          `orb_models.forcefield.pretrained.orb_v2_finetuned()` and the
          remaining `**calc_kwargs` to
          `orb_models.forcefield.calculator.ORBCalculator()`

        The `torchani`, `leftnet`, `mace-off-finetuned`, and
        `orb-v2-finetuned` libraries load the Transition1x fine-tuned models
        of Zhao et al., Adv. Sci. 2025 (YARP x MLIP). Their loaders
        (`ANICalculator`, `LeftNetCalculator`, `mace_off_finetuned`, and
        `orb_v2_finetuned`) exist only in the locally patched forks of
        TorchANI, OA-ReactDiff, MACE, and Orb that ship with that work, not
        in the released packages.
    **calc_kwargs
        Keyword arguments forwarded to the loader function listed above for
        the given `library`. Every argument must be passed by keyword, even
        ones that are positional in the underlying function. Because the
        calculator is cached, every value must be hashable: pass sequences as
        tuples, not lists (dictionaries are frozen automatically). Per
        library:

        - `fairchem`:
            - `name_or_path` (required): a model name from
              `fairchem.core.pretrained_mlip.available_models` or a path to a
              checkpoint file, e.g. `name_or_path="uma-s-1p1"`.
            - `task_name` (required for UMA checkpoints): one of `"omol"`,
              `"omat"`, `"oc20"`, `"oc22"`, `"oc25"`, `"odac"`, or `"omc"`.
            - Optional: `inference_settings`, `overrides`, `device`, and
              `workers`; see `FAIRChemCalculator.from_model_checkpoint` for
              details.
            - Downloading gated checkpoints requires Hugging Face
              authentication.
        - `matcalc`:
            - `name` (required): the name of the foundation potential, e.g.
              `name="TensorNet-MatPES-PBE-2025.2"`. The supported names are
              the entries of `matcalc.UNIVERSAL_CALCULATOR_NAMES`
              (case-insensitive; common aliases are also accepted).
        - `rootstock`:
            - `checkpoint` (required): the checkpoint identifier, e.g.
              `checkpoint="mace-mp-0-medium"`. The corresponding environment
              must be pre-built via `rootstock install`.
        - `newtonnet`:
            - `model_path` (required): path to a trained NewtonNet model,
              e.g. `model_path="training_1/models/best_model.pt"`.
            - Optional: `properties` (as a tuple, e.g.
              `("energy", "forces")`), `device`, and the other
              `MLAseCalculator` arguments.
        - `torchani`, `leftnet`, `mace-off-finetuned`:
            - Forwarded unchanged to the patched loader, e.g. the path to
              the fine-tuned weights and the `device`.
        - `orb-v2-finetuned`:
            - `weights_path`: path to the fine-tuned Orb v2 weights, passed
              positionally to `orb_v2_finetuned()`.
            - The remaining keywords (e.g. `device`) go to `ORBCalculator`.

    Returns
    -------
    BaseCalculator
        The instantiated calculator
    """

    from quacc import get_settings

    if has_torch:
        import torch

        cuda_is_available = torch.cuda.is_available()
    else:
        cuda_is_available = False

    settings = get_settings()
    library = cast(
        "Literal['fairchem', 'matcalc', 'rootstock', 'newtonnet', 'torchani', 'leftnet', 'mace-off-finetuned', 'orb-v2-finetuned']",
        library.lower(),
    )

    # Skip CUDA warning for rayserve batching mode (inference happens on remote GPU)
    use_ray_serve = library == "fairchem" and settings.FAIRCHEM_RAY_SERVE_BATCHING

    # Also skip for rootstock. Inference happens in a worker subprocess
    # with its own environment, so PyTorch in this process is not informative
    use_rootstock = library == "rootstock"

    if not use_ray_serve and not use_rootstock and not cuda_is_available:
        LOGGER.warning("CUDA is not available to PyTorch. Calculations will be slow.")

    if library == "matcalc":
        from matcalc import __version__, load_fp

        calc = load_fp(**calc_kwargs)

    elif library == "rootstock":
        from rootstock import RootstockCalculator, __version__

        calc = RootstockCalculator(**calc_kwargs)
        # Enter the context manager to spawn the worker subprocess and load the
        # model. The lru_cache ensures __enter__ is called exactly once per
        # unique set of kwargs, keeping the worker warm across multiple calls.
        calc.__enter__()

    elif library == "fairchem":
        from fairchem.core import FAIRChemCalculator, __version__

        # Check if Ray Serve batching is enabled AND Ray is actually available
        if use_ray_serve:
            try:
                import ray

                if not ray.is_initialized():
                    LOGGER.warning(
                        "FAIRCHEM_RAY_SERVE_BATCHING is enabled but Ray is not initialized. "
                        "Falling back to local inference. To use Ray Serve batching, ensure "
                        "your flow is running with a Ray cluster (e.g., SlurmRayTaskRunner with "
                        "start_inference_server=True)."
                    )
                    use_ray_serve = False
            except ImportError:
                LOGGER.warning(
                    "FAIRCHEM_RAY_SERVE_BATCHING is enabled but Ray is not installed. "
                    "Falling back to local inference."
                )
                use_ray_serve = False

        if use_ray_serve:
            # Use Ray Serve multiplexed deployment for inference. The deployment
            # is expected to already be running on the cluster (typically started
            # by get_local_inference_raycluster / get_slurm_inference_raycluster with
            # setup_multiplexed_batch_predict_server).
            from fairchem.core.units.mlip_unit.api.model_spec import ModelSpec
            from fairchem.core.units.mlip_unit.predict import BatchServerPredictUnit

            calc_kwargs = calc_kwargs.copy()  # Don't modify the original kwargs

            # Determine model identifier: prefer name_or_path (local checkpoint)
            # over model_id/checkpoint
            name_or_path = calc_kwargs.pop("name_or_path", None)
            if name_or_path is not None:
                checkpoint_id = str(name_or_path)
            else:
                checkpoint_id = calc_kwargs.pop("model_id", None) or calc_kwargs.pop(
                    "checkpoint", "uma-s-1p1"
                )

            inference_settings = calc_kwargs.pop("inference_settings", "default")
            task_name = calc_kwargs.pop("task_name")

            device = calc_kwargs.pop("device", None)
            overrides = calc_kwargs.pop("overrides", None)
            calc_kwargs.pop("seed", None)

            model_spec = ModelSpec(
                checkpoint=str(checkpoint_id),
                inference_settings=inference_settings,
                device=device,
                overrides=dict(overrides) if overrides is not None else None,
            )

            mlip_unit = BatchServerPredictUnit.from_deployment_connection_info(
                deployment_name="multiplexed-predict-server", model_spec=model_spec
            )

            # FairChem also accepts its batch-server adapter, although its
            # calculator annotation currently names only the local predict unit.
            calc = FAIRChemCalculator(
                predict_unit=cast("MLIPPredictUnit", mlip_unit), task_name=task_name
            )
        else:
            # Use local inference
            calc = FAIRChemCalculator.from_model_checkpoint(**calc_kwargs)

    elif library == "newtonnet":
        from newtonnet import __version__  # type: ignore[no-redef]
        from newtonnet.utils.ase_interface import MLAseCalculator

        calc = MLAseCalculator(**calc_kwargs)

    elif library == "torchani":
        from torchani import __version__  # type: ignore[no-redef]
        from torchani.calculator import ANICalculator

        calc = ANICalculator(**calc_kwargs)

    elif library == "leftnet":
        from oa_reactdiff import __version__  # type: ignore[no-redef]
        from oa_reactdiff.trainer.calculator import LeftNetCalculator

        calc = LeftNetCalculator(**calc_kwargs)

    elif library == "mace-off-finetuned":
        from mace import __version__  # type: ignore[no-redef]
        from mace.calculators import mace_off_finetuned

        calc = mace_off_finetuned(**calc_kwargs)

    elif library == "orb-v2-finetuned":
        from orb_models import __version__  # type: ignore[no-redef]
        from orb_models.forcefield import pretrained
        from orb_models.forcefield.calculator import ORBCalculator

        weights_path = calc_kwargs.pop("weights_path", None)
        model = pretrained.orb_v2_finetuned(weights_path)
        calc = ORBCalculator(model, **calc_kwargs)

    else:
        raise ValueError(f"Unrecognized MLIP library {library}.")

    calc.parameters["version"] = __version__

    return calc
