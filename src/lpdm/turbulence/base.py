"""Abstract base class and registry for turbulence parameterization schemes.

Schemes implement met-driven turbulent dispersion: per-particle sigma^2 and Lagrangian
timescale T_L from the local meteorology, the OU update of perturbation velocities,
the geometric application of those perturbations, and any boundary conditions tied
to vertical turbulence (e.g. surface reflection).

The runtime loop owns mean-wind advection; the scheme runs on each step after
advection. See `docs/turbulence.md` for the architecture rationale and per-scheme
math.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime, timedelta
from typing import ClassVar, TypeAlias

import torch

from lpdm.gpu_engine import GPUEngine
from lpdm.met_reader import HourlyMetTensors

TurbulenceState: TypeAlias = dict[str, torch.Tensor]

# The order of the mean-wind advection and the turbulence step within one outer step
# (`simulation.step_splitting`, task SPLITORDER; proposed decision 0044, docs/physics.md
# §6). "advect_first" (default, GLIDE's behaviour): advect with the wind at the height
# the particle starts the step at, then the turbulence step. "turbulence_first": the
# turbulence step, then advect with the wind at the height it ends at (the exact time
# reverse of "advect_first"). "symmetric": half the advection, the turbulence step, the
# other half (Strang splitting; its own time reverse).
STEP_SPLITTINGS = ("advect_first", "turbulence_first", "symmetric")
STEP_SPLITTING_DEFAULT = "advect_first"


def advection_legs(
    step_splitting: str, t_cursor: datetime, delta_s: float
) -> tuple[tuple[tuple[datetime, float], ...], tuple[tuple[datetime, float], ...]]:
    """The advection legs of one backward step ``(t_cursor - delta_s, t_cursor]``, as
    ``(before, after)``: the legs run before and after the turbulence step, each
    ``(upper time, seconds)`` for ``main._advect_active_particles``, whose RK2 takes
    the wind at the leg's own midpoint time. "symmetric" gives two half legs
    (midpoints ``t_cursor - delta_s/4`` and ``t_cursor - 3 delta_s/4``); the others
    one whole leg (midpoint ``t_cursor - delta_s/2``)."""

    if step_splitting == "advect_first":
        return ((t_cursor, delta_s),), ()
    if step_splitting == "turbulence_first":
        return (), ((t_cursor, delta_s),)
    if step_splitting == "symmetric":
        half = 0.5 * delta_s
        return ((t_cursor, half),), ((t_cursor - timedelta(seconds=half), half),)
    raise ValueError(f"step_splitting must be one of {STEP_SPLITTINGS}, got {step_splitting!r}")


class TurbulenceScheme(ABC):
    """Abstract interface for turbulence parameterizations."""

    name: ClassVar[str]

    @abstractmethod
    def required_met_keys(self) -> tuple[str, ...]:
        """Logical met-variable keys this scheme reads from `HourlyMetTensors`.

        Names must match keys in `ArcoEra5ZarrReader.DEFAULT_VARIABLE_MAP`. The runtime
        cross-checks these at startup so missing fields fail loud rather than silently
        defaulting.
        """

    @abstractmethod
    def initialize_state(
        self,
        n_particles: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> TurbulenceState:
        """Allocate per-particle state tensors for this scheme."""

    @abstractmethod
    def step(
        self,
        particles: torch.Tensor,
        state: TurbulenceState,
        met_window: HourlyMetTensors,
        t_alpha: float,
        dt_seconds: float,
        active_mask: torch.Tensor,
        engine: GPUEngine,
    ) -> tuple[torch.Tensor, TurbulenceState]:
        """Apply one turbulence step to the particle cloud.

        Args:
                particles: (N, 4) tensor [x, y, alt, weight] for the entire ensemble.
                        x, y are the horizontal position in ``engine.frame``
                        (`lpdm.local_frame`: metres from the met domain's centre in
                        the runtime, lon/lat degrees in the degrees frame); convert
                        with ``engine.frame`` where degrees are needed (e.g.
                        ``lat_from_y`` for the Coriolis parameter) and sample met
                        fields with grid bounds in the frame
                        (``gpu_engine.frame_grid_bounds``). alt is metres above ground.
                state: per-particle turbulence state (e.g. perturbation velocities).
                met_window: bracketing hourly met fields for temporal interpolation.
                t_alpha: temporal interpolation weight in [0, 1] for met blending.
                dt_seconds: integration timestep length.
                active_mask: (N,) bool. Inactive particles must be left unmodified.
                engine: `GPUEngine` instance for primitives (OU update, displacement,
                        surface reflection).

        Returns:
                (updated_particles, updated_state). Implementations may mutate inputs in
                place; callers must treat the return values as authoritative.
        """

    def bind_met_interval(self, met_interval_seconds: float) -> None:
        """Receive the spacing of the meteorology's time coordinate, in seconds.

        The runtime calls this once, after the reader has measured the store and
        before the first step. A scheme with a setting that follows the met interval
        (``HannaScheme``'s meander timescale) fixes it here, so the value is a
        constant of the run. Default: nothing to do.
        """

        del met_interval_seconds

    def take_substep_exceedance(self, window_start: object) -> dict[str, float] | None:
        """Read and reset the sub-step exceedance counts accumulated since the last call.

        The runtime calls this once per met window and at the end of each batch
        (``window_start`` names the window just left). A scheme with sub-steps returns,
        for the boundary layer (``_bl``) and the free troposphere (``_ft``), the
        active particle-sub-steps (``substeps_*``), how many were longer than the
        scheme's reporting threshold times T_Lw (``exceeded_*``) and longer than T_Lw
        (``over_T_L_*``), and the largest sub_dt / T_Lw (``worst_*``). Default:
        ``None``, nothing to report.
        """

        del window_start
        return None

    def step_includes_advection(self, engine: GPUEngine) -> bool:
        """Whether ``step`` also performs the RK2 mean-wind advection (so the runtime
        must NOT advect separately).

        Default ``False``: the runtime advects, then calls ``step`` for turbulence only.
        A scheme may fold advection into ``step`` for a specific path (e.g. ``HannaScheme``
        on the static/CUDA path folds it into one captured graph) and return ``True`` there
        — the runtime then skips its own advection. ``engine`` is provided so the answer
        can be path/device-dependent.
        """

        del engine
        return False

    def ground_after_advection(
        self,
        particles: torch.Tensor,
        state: TurbulenceState,
        active_mask: torch.Tensor,
        engine: GPUEngine,
    ) -> tuple[torch.Tensor, TurbulenceState]:
        """The ground treatment of an advection leg that runs after the turbulence step
        (``simulation.step_splitting`` "turbulence_first" and the second half leg of
        "symmetric"; task SPLITORDER).

        Under "advect_first" a resolved-w displacement through the ground is handled by
        the turbulence step that follows: its sub-step loop applies the smooth-wall
        reflection, the joint map ``(z, w') -> (-z, -w')``, to every particle below
        the ground at the end of its first sub-step, so no step ends below the ground.
        A leg that ends the step has no turbulence step after it, so the same joint
        reflection is applied here, right after the leg, to the active particles the
        leg took below the ground. Every arrangement then hands the node deposit, the
        convection and the escape check a particle at or above the ground, and treats
        a resolved-w crossing of the ground with the same map. ``state["w_prime"]`` is
        flipped with ``z`` where present (both shipped schemes carry it)."""

        w_prime = state.get("w_prime")
        if w_prime is None:
            w_prime = torch.zeros(
                particles.shape[0], device=particles.device, dtype=particles.dtype
            )
        reflected, w_reflected = engine.reflect_surface(particles, w_prime, z_surface=0.0)
        particles = torch.where(active_mask.unsqueeze(1), reflected, particles)
        if "w_prime" in state:
            state["w_prime"] = torch.where(active_mask, w_reflected, state["w_prime"])
        return particles, state


_REGISTRY: dict[str, type[TurbulenceScheme]] = {}


def register_scheme(cls: type[TurbulenceScheme]) -> type[TurbulenceScheme]:
    """Decorator: register a `TurbulenceScheme` subclass by its `name` class attribute."""

    if not getattr(cls, "name", ""):
        raise TypeError(f"{cls.__name__} must define a non-empty class-level `name` attribute")
    existing = _REGISTRY.get(cls.name)
    if existing is not None and existing is not cls:
        raise ValueError(
            f"Turbulence scheme name {cls.name!r} already registered to {existing.__name__}"
        )
    _REGISTRY[cls.name] = cls
    return cls


def get_scheme(name: str, **kwargs: object) -> TurbulenceScheme:
    """Construct a registered scheme by name. `kwargs` are forwarded to the constructor."""

    if name not in _REGISTRY:
        available = ", ".join(sorted(_REGISTRY)) or "<none>"
        raise KeyError(f"Unknown turbulence scheme {name!r}. Registered schemes: {available}")
    return _REGISTRY[name](**kwargs)


def list_schemes() -> tuple[str, ...]:
    """Return the names of all registered schemes, sorted."""

    return tuple(sorted(_REGISTRY))
