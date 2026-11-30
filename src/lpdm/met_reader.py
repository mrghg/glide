"""Meteorology readers for LPDM.

This module defines a stable interface for meteorological data access so additional
reanalysis or forecast products can be added later without changing downstream
GPU physics code.

Design goals:
- Read only the particle-cloud bounding box for each model hour.
- Materialize that subset in CPU memory (xarray + dask compute boundary).
- Convert CPU arrays into torch tensors with consistent shape semantics.
- Return hour-start and hour-end fields separately for temporal interpolation.
"""

from __future__ import annotations

import glob
import logging
import math
import os
import threading
import weakref
from abc import ABC, abstractmethod
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import numpy as np
import torch
import xarray as xr

from lpdm.runtime import DEVICE
from lpdm.vertical_grid import (
    apply_agl_regrid,
    compute_agl_regrid_weights,
    default_agl_levels,
    model_level_pressure_pa,
    slope_correct_w,
    terrain_gradient,
)

LOGGER = logging.getLogger(__name__)

GRAVITY_M_S2 = 9.80665
R_DRY_AIR_J_KG_K = 287.05

# Plausibility ceiling for surface sensible heat flux (W/m^2) AFTER de-accumulation
# and the sign flip. Real values peak near 600-800 W/m^2 over hot dry land, so this
# leaves wide physical headroom; an hourly-accumulated field that was never divided
# arrives near 3.6e5, three orders of magnitude clear of it. This catches a missing
# or order-of-magnitude-wrong divisor. It CANNOT catch a small wrong factor (reading
# hourly-accumulated data as 3-hourly puts midday flux at 300 W/m^2 instead of 100 —
# both plausible); that is what the mandatory store attr is for.
SHF_PLAUSIBLE_MAX_W_M2 = 2000.0


@dataclass(frozen=True)
class SpatialBounds:
    """3D spatial bounds used to subset meteorology.

    Attributes:
        lon_min: Minimum longitude in degrees east.
        lon_max: Maximum longitude in degrees east.
        lat_min: Minimum latitude in degrees north.
        lat_max: Maximum latitude in degrees north.
        z_min: Minimum altitude (meters above ground level or sea level, depending
            on the configured vertical coordinate convention).
        z_max: Maximum altitude in meters.
    """

    lon_min: float
    lon_max: float
    lat_min: float
    lat_max: float
    z_min: float
    z_max: float


@dataclass(frozen=True)
class TimeBounds:
    """Time interval used for one met fetch window.

    For hourly fields used with sub-hour integration, this will typically cover
    exactly one hour, e.g. [12:00, 13:00].
    """

    start: datetime
    end: datetime


@dataclass(frozen=True)
class BoundingBoxRequest:
    """Unified request object passed in from the main orchestrator."""

    spatial: SpatialBounds
    time: TimeBounds


@dataclass(frozen=True)
class MetFieldMetadata:
    """Metadata needed by GPU interpolation and coordinate normalization.

    Arrays correspond to the dimensions used in the returned tensors.
    """

    lon: np.ndarray
    lat: np.ndarray
    level: np.ndarray
    pressure_level_hpa: np.ndarray
    time_start: datetime
    time_end: datetime
    variable_units: Mapping[str, str]


@dataclass(frozen=True)
class HourlyMetTensors:
    """Hour bracketing tensors for fine-step temporal interpolation.

    Shape convention for each tensor:
        [channels, z, y, x]

    `channel_names[i]` identifies the logical variable at axis 0 index `i` (for
    example `("u", "v", "w", "blh", "sp")`). Use `channel(name)` or
    `channels(*names)` to slice by name rather than position.

    `height_agl_m` is the full 3D geopotential-derived height above ground level
    in metres, shape `[z, y, x]` (per-window average of the hour-start/end
    geopotential, which changes negligibly within an hour). It gives true
    per-column layer heights for vertical-gradient schemes (e.g. the Hanna
    free-troposphere N²/Richardson branch), as opposed to the bbox-averaged
    `metadata.level`. May be `None` for synthetic readers that don't model
    geopotential; schemes that need it must check and raise a clear error.
    """

    hour_start: torch.Tensor
    hour_end: torch.Tensor
    metadata: MetFieldMetadata
    channel_names: tuple[str, ...]
    height_agl_m: torch.Tensor | None = None
    # Channels whose stored value is a mean or accumulation over the source time
    # step ending at its timestamp (met format 2.0, decision 0020). Their
    # hour_end value is the mean over exactly this window, so it is held
    # constant through the window instead of interpolated (see `time_weight`).
    period_channels: frozenset[str] = frozenset()
    # Per-column pressure on the window's levels, hPa: `(hour_start, hour_end)`,
    # each `[z, y, x]` (shared with the reader's hour cache, like the channel
    # tensors). `metadata.pressure_level_hpa` is its horizontal mean. Deep
    # convection lifts each column's parcel on these (task A02). `None` for
    # synthetic readers and for the pressure-level path without terrain
    # following, where every column has the level pressures.
    pressure_hpa: tuple[torch.Tensor, torch.Tensor] | None = None

    def column_pressure_hpa(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(hour_start, hour_end)` per-column pressure, hPa, `[z, y, x]`.

        Falls back to `metadata.pressure_level_hpa` broadcast over the
        horizontal when the reader did not supply per-column pressure.
        """

        if self.pressure_hpa is not None:
            return self.pressure_hpa[0], self.pressure_hpa[1]
        shape = self.hour_start.shape[1:]
        p = torch.as_tensor(
            np.array(self.metadata.pressure_level_hpa, dtype=np.float64),
            dtype=self.hour_start.dtype,
            device=self.hour_start.device,
        )
        p3 = p.view(-1, 1, 1).expand(shape)
        return p3, p3

    def time_weight(self, name: str, alpha: float) -> float:
        """Weight of ``hour_end`` when interpolating channel ``name`` at
        fraction ``alpha`` of the window: ``alpha`` for a snapshot, 1.0 for a
        period channel (held at its window-end value, the window mean)."""

        return 1.0 if name in self.period_channels else alpha

    def _channel_index(self, name: str) -> int:
        try:
            return self.channel_names.index(name)
        except ValueError as exc:
            available = ", ".join(self.channel_names) or "<none>"
            raise KeyError(
                f"Channel {name!r} not present in met window. Available: {available}"
            ) from exc

    def channel(self, name: str) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(hour_start_slice, hour_end_slice)` for one named channel.

        Each slice has shape `[z, y, x]`.
        """

        idx = self._channel_index(name)
        return self.hour_start[idx], self.hour_end[idx]

    def channels(self, *names: str) -> tuple[torch.Tensor, torch.Tensor]:
        """Return stacked hour-start and hour-end slices for the named channels.

        Each returned tensor has shape `[len(names), z, y, x]`. Channel order in
        the result matches the order of `names` rather than the underlying tensor.
        """

        indices = [self._channel_index(name) for name in names]
        return self.hour_start[indices], self.hour_end[indices]


class MetWindowRef:
    """Which met window a per-window cache entry was built from.

    Schemes cache fields derived from a window for all the steps in it. The
    window's start time alone does not identify it: two met sources (or two
    synthetic windows) can share their times and differ in data, and a cache keyed
    by time then returns the first source's fields for the second. This holds a
    weak reference to the window object, so it matches only that object and keeps
    nothing alive; a window that has been freed never matches a later one, even
    if Python reuses its ``id``. The window's tensors are treated as read-only:
    changing them in place is not detected.
    """

    __slots__ = ("_ref", "_strong")

    def __init__(self, window: object) -> None:
        try:
            self._ref = weakref.ref(window)
            self._strong = None
        except TypeError:  # an object without weakref support: hold it
            self._ref = None
            self._strong = window

    def matches(self, window: object) -> bool:
        """True if ``window`` is the object this reference was made from."""

        held = self._strong if self._ref is None else self._ref()
        # A dead weak reference gives None, which must not match a None window.
        return held is not None and held is window


#: Tolerance (degrees) for deciding that a grid point lies on a domain bound.
_EDGE_TOL_DEG = 1e-6


def _pad_lower(values: np.ndarray, bound: float) -> float:
    """``bound``, or the nearest grid value below it when no grid value lies on
    or within ``_EDGE_TOL_DEG`` of it and the selection would otherwise start
    inside the bound (decision 0019, the edge strip)."""

    v = np.asarray(values, dtype=np.float64)
    if np.any(np.abs(v - bound) <= _EDGE_TOL_DEG):
        return bound
    below = v[v < bound]
    return float(below.max()) if below.size else bound


def _pad_upper(values: np.ndarray, bound: float) -> float:
    """Mirror of `_pad_lower` for an upper bound."""

    v = np.asarray(values, dtype=np.float64)
    if np.any(np.abs(v - bound) <= _EDGE_TOL_DEG):
        return bound
    above = v[v > bound]
    return float(above.min()) if above.size else bound


class MetReader(ABC):
    """Abstract meteorology reader interface.

    Any concrete reader must provide a method that returns the two snapshots
    bracketing a met window, already loaded in memory and converted to torch
    tensors. The window is one source timestep wide -- an hour for ERA5, but the
    runtime reads that width from the reader rather than assuming it.
    """

    @abstractmethod
    def fetch_hourly_window(self, request: BoundingBoxRequest) -> HourlyMetTensors:
        """Fetch and convert meteorology for a single met bracket.

        Args:
            request: Bounding-box and time-window request generated from current
                particle cloud extent.

        Returns:
            HourlyMetTensors containing start/end snapshots and metadata.
        """

    @abstractmethod
    def get_time_coverage(self) -> tuple[datetime, datetime]:
        """Return the dataset time coverage as UTC datetimes."""

    def get_lon_lat_coverage(self) -> tuple[float, float, float, float] | None:
        """(lon_min, lon_max, lat_min, lat_max) of the grid as the runtime sees
        it, or None if the reader cannot say. Used by the preflight to refuse a
        met domain outside the grid (or in another longitude convention)."""

        return None

    @property
    def met_interval_seconds(self) -> int:
        """Spacing of the source's time coordinate, in seconds.

        One met window spans exactly this. The base class answers 3600 s because
        the synthetic readers used in tests are hourly; a reader backed by a real
        store should override it with the cadence it actually found.
        """

        return 3600

    def floor_to_window_start(self, when: datetime) -> datetime:
        """Snap `when` back to the start of the met window containing it.

        The runtime uses this as the met-cache key and as the identity of the
        current bracket, so it must land exactly on a source timestamp. The base
        class anchors the grid at midnight UTC; a reader that knows the store's own
        first timestamp should anchor there instead, since a store whose samples sit
        at :30 past has windows at :30, not on the hour.
        """

        return self._floor_to_grid(when, self.met_interval_seconds, self._window_origin(when))

    def _window_origin(self, when: datetime) -> datetime:
        """Anchor timestamp the window grid is aligned to. Midnight UTC by default."""

        return when.astimezone(UTC).replace(hour=0, minute=0, second=0, microsecond=0)

    @staticmethod
    def _floor_to_grid(when: datetime, interval_seconds: int, origin: datetime) -> datetime:
        """Largest `origin + n*interval` (integer n, possibly negative) that is <= `when`."""

        when_utc = when.astimezone(UTC)
        elapsed = (when_utc - origin).total_seconds()
        n = math.floor(elapsed / float(interval_seconds))
        return origin + timedelta(seconds=n * interval_seconds)


class ArcoEra5ZarrReader(MetReader):
    """Reader for ARCO ERA5 Zarr stores hosted on Google Cloud Storage.

    Notes:
    - This class is written as a production-ready skeleton; exact variable names
      and coordinate names may differ across ARCO catalog variants.
    - The variable mapping in `DEFAULT_VARIABLE_MAP` should be adapted to the
      specific dataset schema you target.
    """

    # Logical names used by the LPDM engine mapped to dataset variable names.
    DEFAULT_VARIABLE_MAP: Mapping[str, str] = {
        "u": "u_component_of_wind",
        "v": "v_component_of_wind",
        "w": "vertical_velocity",
        "blh": "boundary_layer_height",
        "sp": "surface_pressure",
        "t": "temperature",
        "z": "geopotential",
        "z_sfc": "geopotential_at_surface",
        # Single-level fields used by turbulence schemes (e.g. Hanna). Override
        # to "instantaneous_surface_sensible_heat_flux" if the dataset provides it.
        "ustar": "friction_velocity",
        "shf": "surface_sensible_heat_flux",
        # 3D moisture field used by the deep-convection scheme
        # (EmanuelReducedConvection). Added when the convection scheme requests
        # "q" via required_met_keys().
        "q": "specific_humidity",
    }

    # Default channel order packed into the [C, Z, Y, X] tensors returned by
    # fetch_hourly_window. Override per-instance via the `channel_names` argument
    # to add scheme-specific extras (for example ustar, shf for Hanna).
    DEFAULT_CHANNEL_NAMES: tuple[str, ...] = ("u", "v", "w", "blh", "sp")

    # Logical keys always required for derivations, regardless of channel_names:
    #   t       -> omega -> w conversion
    #   z, z_sfc -> geopotential -> AGL conversion
    _DERIVATION_KEYS: tuple[str, ...] = ("t", "z", "z_sfc")

    # Per-hour processed cache size. Windows walk the hours monotonically, so a
    # handful of entries bridges adjacent windows; the runtime's window-level
    # LRU (memory.met_cache_max_hours) remains the big cache.
    _HOUR_CACHE_MAX: int = 6

    def __init__(
        self,
        zarr_store: str | Sequence[str],
        *,
        variable_map: Mapping[str, str] | None = None,
        channel_names: Sequence[str] | None = None,
        lon_name: str = "longitude",
        lat_name: str = "latitude",
        level_name: str = "level",
        time_name: str = "time",
        vertical_coordinate: str | None = None,
        chunk_overrides: Mapping[str, int] | None = None,
        accumulation_seconds: int | None = None,
        met_interval_seconds: int | None = None,
        terrain_following: bool = True,
        agl_levels_m: Sequence[float] | None = None,
        device: torch.device | str = DEVICE,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        """Initialize reader configuration.

        Args:
            zarr_store: One of:
                * A single store URI (`gs://bucket/path.zarr` or a local path).
                * A local glob pattern (e.g. `data/era5/EUROPE_*.zarr`) that
                  expands to one or more local Zarr directories. Glob expansion is
                  local-filesystem only; remote URIs are passed through verbatim.
                * A sequence of store URIs to stitch along the time dimension. All
                  stores must share identical lat/lon/level coordinates.
            variable_map: Optional override for logical-to-dataset variable names.
            channel_names: Optional override for the channels packed into the [C, Z,
                Y, X] hourly tensors. Defaults to `DEFAULT_CHANNEL_NAMES`. Add
                scheme-specific keys (e.g. "ustar", "shf") to make the new fields
                available via `HourlyMetTensors.channel(name)`.
            lon_name: Longitude coordinate name in source dataset.
            lat_name: Latitude coordinate name in source dataset.
            level_name: Vertical coordinate name in source dataset. Auto-corrected
                on first open if absent (e.g. to "hybrid" for model-level stores).
            time_name: Time coordinate name in source dataset.
            vertical_coordinate: "pressure" or "model". If None (default), inferred
                from the store's `glide_vertical_coordinate` attr (written by
                `download_sample_cube.py`), falling back to "pressure". On model
                (hybrid) levels the level coordinate is an index, not a pressure, so
                per-level pressure is reconstructed hydrostatically from geopotential
                (see `model_level_pressure_pa`). Model levels require
                `terrain_following=True`.
            chunk_overrides: Optional xarray/dask chunk override dict.
            accumulation_seconds: Period over which accumulated surface fluxes (e.g.
                surface_sensible_heat_flux as J/m^2) are aggregated, used to convert
                them back to mean W/m^2. If None (default), read from the store's
                `glide_flux_accumulation_seconds` attr (written by
                `download_sample_cube.py`). There is deliberately NO fallback
                default: the period is not recoverable from the data or its units,
                and a wrong one silently rescales the surface heat flux (and with it
                the Obukhov length and the whole stable/convective regime choice).
                A store whose flux fields are already instantaneous (W/m^2) never
                needs it. An explicit value here overrides the store attr.
            met_interval_seconds: Spacing of the store's time coordinate, in seconds
                (3600 for hourly ERA5). If None (default), measured from the time
                coordinate itself, which must be uniformly spaced. Unlike the flux
                accumulation period this IS recoverable from the data, so the
                argument is only an escape hatch for a store whose coordinate is
                irregular for reasons you understand.
            terrain_following: If True (default), resample the pressure-level met onto
                a fixed terrain-following AGL grid once per window and slope-correct
                the vertical velocity (Finding 7 fix). If False, ship fields on the
                pressure grid with the legacy bbox-mean level array.
            agl_levels_m: Optional explicit ascending AGL height grid (m) for the
                terrain-following resample. Defaults to `default_agl_levels(z_max)`.
            device: Torch target device for returned tensors.
            dtype: Torch dtype for returned tensors.
        """

        self.zarr_stores: tuple[str, ...] = self._resolve_stores(zarr_store)
        # Back-compat single-store attribute for callers that inspect this directly.
        self.zarr_store = (
            self.zarr_stores[0] if len(self.zarr_stores) == 1 else list(self.zarr_stores)
        )
        self.variable_map = dict(variable_map or self.DEFAULT_VARIABLE_MAP)
        self.channel_names: tuple[str, ...] = (
            tuple(channel_names) if channel_names is not None else self.DEFAULT_CHANNEL_NAMES
        )
        self.lon_name = lon_name
        self.lat_name = lat_name
        self.level_name = level_name
        self.time_name = time_name
        # Vertical-coordinate mode. Resolved lazily on first open (from the arg or
        # the store's `glide_vertical_coordinate` attr); until then assume pressure.
        self._vertical_coordinate_arg = vertical_coordinate
        self._is_model_level = str(vertical_coordinate or "").lower() in (
            "model",
            "model_level",
            "hybrid",
        )
        self._vertical_resolved = False
        self.chunk_overrides = dict(chunk_overrides or {})
        # Accumulation period for accumulated surface fluxes. Resolved lazily on first
        # open (from the arg or the store's `glide_flux_accumulation_seconds` attr) and
        # stays None if neither supplies it — `_convert_shf_to_w_per_m2` then refuses to
        # guess rather than de-accumulating with an invented divisor.
        self._accumulation_seconds_arg = (
            int(accumulation_seconds) if accumulation_seconds is not None else None
        )
        self.accumulation_seconds: int | None = self._accumulation_seconds_arg
        self._flux_accumulation_resolved = False
        # Met cadence: one window spans one source timestep. Measured from the time
        # coordinate on first open (or taken from the arg), together with the origin
        # the window grid aligns to -- the store's own first timestamp, so a store
        # sampled at :30 past brackets on :30 rather than on the hour.
        self._met_interval_seconds_arg = (
            int(met_interval_seconds) if met_interval_seconds is not None else None
        )
        self._met_interval_seconds: int | None = self._met_interval_seconds_arg
        self._window_origin_ts: datetime | None = None
        self._cadence_resolved = False
        # One-shot magnitude guard on the converted flux (see SHF_PLAUSIBLE_MAX_W_M2).
        self._shf_magnitude_checked = False
        # Channels that are means/accumulations over the time step ending at their
        # timestamp (met format 2.0, decision 0020), resolved on first open from the
        # per-variable `cell_methods` / `glide_period_seconds` attrs, or for a
        # format 1.0 store from the store-level heat-flux attrs.
        self.period_channels: frozenset[str] = frozenset()
        self.period_details: dict[str, dict[str, object]] = {}
        self._periods_resolved = False
        # Terrain-following (hybrid) vertical coordinate: resample pressure levels
        # onto a fixed AGL grid once per window (Finding 7). Off => legacy path that
        # ships fields on the pressure grid with a bbox-mean level array (biased over
        # terrain; kept for A/B and for synthetic stores without geopotential).
        self.terrain_following = bool(terrain_following)
        self.agl_levels_m = (
            np.asarray(agl_levels_m, dtype="float64") if agl_levels_m is not None else None
        )
        # Per-hour processed-tensor cache (perf review 2026-07-16 #4), terrain
        # path only. Consecutive met windows share a physical hour (window k's
        # hour_end == window k+1's hour_start); caching the PROCESSED hour lets
        # adjacent windows share one tensor — the duplicate zarr read, omega->w,
        # and AGL regrid disappear, and downstream window caches hold shared
        # storage instead of two copies. Legacy pressure-grid windows are not
        # hour-cacheable (their level subset is window-dependent, so the same
        # hour can have different shapes in adjacent windows).
        self._hour_cache: OrderedDict[tuple, dict] = OrderedDict()
        self._hour_cache_lock = threading.Lock()
        self.hour_cache_hits = 0
        # Memoized lazy handle on the Zarr store(s). Opening is not free — for a
        # consolidated local store it costs ~0.3-0.4 s (metadata parse, coordinate
        # materialization, and for multi-store runs a concat + duplicate-time scan),
        # which profiling showed to be ~10-13% of a window fetch when repeated on
        # every call. The handle is lazy (dask-backed), so holding it costs metadata
        # only; the store is assumed immutable for the reader's lifetime. Call
        # `close()` to release it.
        self._dataset_cache: xr.Dataset | None = None
        self._dataset_lock = threading.Lock()
        self.device = torch.device(device)
        self.dtype = dtype

        unknown = [k for k in self.channel_names if k not in self.variable_map]
        if unknown:
            raise KeyError(
                f"channel_names contains keys with no entry in variable_map: {unknown}. "
                f"Add them to variable_map or remove from channel_names."
            )
        if self._accumulation_seconds_arg is not None and self._accumulation_seconds_arg <= 0:
            raise ValueError("accumulation_seconds must be > 0")
        if self._met_interval_seconds_arg is not None and self._met_interval_seconds_arg <= 0:
            raise ValueError("met_interval_seconds must be > 0")

    @property
    def required_variable_keys(self) -> tuple[str, ...]:
        """Logical variable keys required for LPDM stepping.

        Union of `channel_names` (what gets packed into the channel tensor) with
        `_DERIVATION_KEYS` (always-needed for omega->w and AGL conversion). On model
        levels, per-level pressure is reconstructed hydrostatically, which also
        needs surface pressure and humidity.
        """

        extra = ("sp", "q") if self._is_model_level else ()
        return tuple(dict.fromkeys((*self.channel_names, *self._DERIVATION_KEYS, *extra)))

    def _model_level_evidence(self, ds: xr.Dataset) -> str | None:
        """Return why the vertical coordinate looks like MODEL levels, else None.

        Used to catch a store whose `glide_vertical_coordinate` attr is missing or
        wrong. Model levels are indices, so reading them as pressures is silent
        corruption (see `_resolve_vertical_mode`).
        """

        if self.level_name in ("hybrid", "model_level"):
            return f"its vertical coordinate is named {self.level_name!r}"
        if self.level_name not in ds.variables and self.level_name not in ds.coords:
            return None
        std_name = str(ds[self.level_name].attrs.get("standard_name", "")).lower()
        if "hybrid_sigma_pressure" in std_name:
            return f"its vertical coordinate declares standard_name={std_name!r}"
        # Consecutive integers (1, 2, ... N) are level indices, never a pressure
        # ladder: real pressure-level sets are unevenly spaced (1, 2, 3, 5, 7, 10 ...).
        values = np.asarray(ds[self.level_name].values, dtype="float64")
        if (
            values.size >= 3
            and np.all(np.isfinite(values))
            and np.all(values == np.round(values))
            and np.all(np.abs(np.diff(values)) == 1.0)
        ):
            return (
                f"its vertical coordinate is {values.size} consecutive integers "
                f"({values[0]:.0f}..{values[-1]:.0f}) — level indices, not pressures"
            )
        return None

    def _resolve_time_cadence(self, ds: xr.Dataset) -> None:
        """Measure the store's time-coordinate spacing and window-grid origin, once.

        The cadence is a property of the data, not a declaration, so it is measured
        rather than tagged: `np.diff` over the (small, 1-D) time coordinate. Uniform
        spacing is required -- every met window is one spacing wide and the physics
        interpolates linearly across it, so a ragged coordinate would silently give
        some windows the wrong duration and mis-weight the interpolation inside them.
        """

        if self._cadence_resolved:
            return

        values = np.asarray(ds[self.time_name].values)
        if values.size == 0:
            raise ValueError(f"Dataset time coordinate {self.time_name!r} is empty")

        origin = self._time_value_to_utc_datetime(values[0])

        if values.size == 1:
            # A single-timestamp store cannot be bracketed at all; fetches will fail
            # on the missing end snapshot with a clearer message than we could give
            # here. Fall back to the arg (or hourly) so preflight can get that far.
            interval = self._met_interval_seconds_arg or 3600
        else:
            stamps = np.array(
                [self._time_value_to_utc_datetime(v).timestamp() for v in values],
                dtype="float64",
            )
            deltas = np.diff(stamps)
            interval = int(round(float(deltas[0])))
            if interval <= 0:
                raise ValueError(
                    f"Dataset time coordinate {self.time_name!r} is not increasing "
                    f"(first spacing {interval} s)."
                )
            # Tolerate sub-second float noise, nothing more.
            ragged = np.abs(deltas - deltas[0]) > 1.0
            if bool(ragged.any()):
                i = int(np.argmax(ragged))
                raise ValueError(
                    f"Meteorology time coordinate {self.time_name!r} is not uniformly "
                    f"spaced: {deltas[0]:.0f} s between the first two samples but "
                    f"{deltas[i]:.0f} s between "
                    f"{self._time_value_to_utc_datetime(values[i]).isoformat()} and "
                    f"{self._time_value_to_utc_datetime(values[i + 1]).isoformat()}. "
                    "GLIDE brackets on one source timestep and interpolates linearly "
                    "across it, so a ragged coordinate would give some windows the "
                    "wrong duration. Fill the gap, split the run, or pass "
                    "met_interval_seconds explicitly if the spacing is deliberate."
                )

        if self._met_interval_seconds_arg is not None:
            if values.size > 1 and interval != self._met_interval_seconds_arg:
                LOGGER.warning(
                    "met_interval_seconds=%d passed to the reader overrides the %d s "
                    "spacing measured from the store's own time coordinate.",
                    self._met_interval_seconds_arg,
                    interval,
                )
            self._met_interval_seconds = self._met_interval_seconds_arg
        else:
            self._met_interval_seconds = interval

        self._window_origin_ts = origin
        self._cadence_resolved = True

    @property
    def met_interval_seconds(self) -> int:
        """Measured spacing of the store's time coordinate, in seconds."""

        if not self._cadence_resolved:
            self._resolve_time_cadence(self._open_dataset())
        assert self._met_interval_seconds is not None
        return self._met_interval_seconds

    def _window_origin(self, when: datetime) -> datetime:
        """Anchor the window grid on the store's first timestamp, not on midnight."""

        if not self._cadence_resolved:
            self._resolve_time_cadence(self._open_dataset())
        assert self._window_origin_ts is not None
        return self._window_origin_ts

    def _resolve_flux_accumulation(self, ds: xr.Dataset) -> None:
        """Resolve the accumulated-flux period once, from the arg or the store attr.

        Leaves `accumulation_seconds` as None when neither supplies it; the error is
        raised later, in `_convert_shf_to_w_per_m2`, and only if a flux variable is
        actually in accumulated units. A store carrying instantaneous W/m^2 fluxes
        has no accumulation period, so demanding the attr unconditionally would just
        train people to write a meaningless number into it.
        """

        if self._flux_accumulation_resolved:
            return

        raw = ds.attrs.get("glide_flux_accumulation_seconds")
        store_value: int | None = None
        if raw is not None and str(raw).strip() != "":
            try:
                store_value = int(round(float(raw)))
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Store attr glide_flux_accumulation_seconds={raw!r} is not a number. "
                    "It must be the period in seconds over which the source accumulates "
                    "surface fluxes (3600 for ERA5). See docs/met_schema.md."
                ) from exc
            if store_value <= 0:
                raise ValueError(f"Store attr glide_flux_accumulation_seconds={raw!r} must be > 0.")

        if self._accumulation_seconds_arg is not None:
            if store_value is not None and store_value != self._accumulation_seconds_arg:
                LOGGER.warning(
                    "accumulation_seconds=%d passed to the reader overrides the store's "
                    "glide_flux_accumulation_seconds=%d. The store attr is written from the "
                    "source's own accumulation period, so prefer it unless you know it is wrong.",
                    self._accumulation_seconds_arg,
                    store_value,
                )
            self.accumulation_seconds = self._accumulation_seconds_arg
        else:
            self.accumulation_seconds = store_value

        self._flux_accumulation_resolved = True

    _PERIOD_METHODS = ("time: mean", "time: sum")

    def _resolve_period_channels(self, ds: xr.Dataset) -> None:
        """Find the channels that are means or accumulations, once (decision 0020).

        Format 2.0: a variable carrying ``cell_methods`` ("time: mean" or
        "time: sum") and ``glide_period_seconds``. Format 1.0 (no such attrs on
        any variable): the heat flux, when the store has
        ``glide_flux_accumulation_seconds`` or a non-zero
        ``glide_flux_averaging_seconds``. A period must equal the store's time
        step: the window-end value is then the mean over exactly that window,
        which is what GLIDE holds through the window. Any other period is
        refused rather than guessed at.
        """

        if self._periods_resolved:
            return
        interval = self.met_interval_seconds
        details: dict[str, dict[str, object]] = {}
        labelled_any = False
        for key in self.channel_names:
            var = self.variable_map.get(key)
            if var is None or var not in ds.variables:
                continue
            attrs = ds[var].attrs
            has_cm = "cell_methods" in attrs
            has_p = "glide_period_seconds" in attrs
            if not (has_cm or has_p):
                continue
            labelled_any = True
            if has_cm != has_p:
                raise ValueError(
                    f"Variable {var!r} has only one of cell_methods and "
                    "glide_period_seconds; a mean or accumulation needs both "
                    "(docs/met_schema.md, 'What a timestamp means')."
                )
            method = str(attrs["cell_methods"]).strip()
            if method not in self._PERIOD_METHODS:
                raise ValueError(
                    f"Variable {var!r} has cell_methods={method!r}; GLIDE understands "
                    f"{list(self._PERIOD_METHODS)}."
                )
            try:
                period = int(attrs["glide_period_seconds"])
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Variable {var!r} has glide_period_seconds="
                    f"{attrs['glide_period_seconds']!r}, not a whole number of seconds."
                ) from exc
            details[key] = {"variable": var, "cell_methods": method, "period_seconds": period}

        if not labelled_any:
            # Format 1.0: only the heat flux can be a mean, flagged at store level.
            var = self.variable_map.get("shf")
            if "shf" in self.channel_names and var is not None and var in ds.variables:
                period = None
                if self.accumulation_seconds is not None:
                    period, method = int(self.accumulation_seconds), "time: sum"
                else:
                    raw = ds.attrs.get("glide_flux_averaging_seconds")
                    if raw is not None and str(raw).strip() not in ("", "0"):
                        period, method = int(round(float(raw))), "time: mean"
                if period is not None:
                    details["shf"] = {
                        "variable": var,
                        "cell_methods": method,
                        "period_seconds": period,
                        "from": "store-level heat-flux attrs (format 1.0)",
                    }

        for d in details.values():
            if d["period_seconds"] != interval:
                raise ValueError(
                    f"Variable {d['variable']!r} is a {d['cell_methods']} over "
                    f"{d['period_seconds']} s, but the store's time step is {interval} s. "
                    "GLIDE holds a mean through the window it averages, which needs the "
                    "period to equal the time step; it will not guess otherwise "
                    "(decision 0020). Use the store at its native time step."
                )
        self.period_details = details
        self.period_channels = frozenset(details)
        if details:
            LOGGER.info(
                "met: held through each window (means/accumulations ending at the timestamp): %s",
                ", ".join(
                    f"{k} ({d['cell_methods']}, {d['period_seconds']} s)"
                    for k, d in sorted(details.items())
                ),
            )
        self._periods_resolved = True

    def _resolve_vertical_mode(self, ds: xr.Dataset) -> None:
        """Resolve pressure- vs model-level mode and the vertical coord name once.

        Uses the explicit `vertical_coordinate` arg if given, else the store's
        `glide_vertical_coordinate` attr (falling back to pressure). Also corrects
        `level_name` if the configured name is absent but a known vertical coord
        (e.g. "hybrid") is present.

        Guards the silent-corruption case: on model levels the coordinate holds
        level INDICES, so treating them as pressures (the pressure-mode default)
        would feed garbage to the omega->w conversion, air density, and convection
        without raising. If we are about to do that but the coordinate doesn't look
        like pressures, fail loudly instead.
        """

        if self._vertical_resolved:
            return
        if self._vertical_coordinate_arg is None:
            attr = str(ds.attrs.get("glide_vertical_coordinate", "")).lower()
            self._is_model_level = attr == "model_level"
        # Correct the vertical coordinate name if needed.
        if self.level_name not in ds.dims:
            for cand in ("hybrid", "level", "model_level"):
                if cand in ds.dims:
                    self.level_name = cand
                    break
        if not self._is_model_level:
            evidence = self._model_level_evidence(ds)
            if evidence is not None:
                raise ValueError(
                    f"Refusing to read this store as PRESSURE levels: {evidence}. "
                    "Its level values would be interpreted as pressures, silently "
                    "corrupting the omega->w conversion, air density, and convection. "
                    "If it is model-level met, tag the store with the attr "
                    "glide_vertical_coordinate='model_level' (scripts/"
                    "download_sample_cube.py --levels model does this) or construct "
                    "the reader with vertical_coordinate='model'. See "
                    "docs/met_schema.md."
                )
        if self._is_model_level and not self.terrain_following:
            raise ValueError(
                "Model-level met requires terrain_following=True (the hybrid levels "
                "are resampled onto the AGL grid). Set terrain_following=True."
            )
        self._vertical_resolved = True

    def fetch_hourly_window(self, request: BoundingBoxRequest) -> HourlyMetTensors:
        """Read, slice, materialize, and convert one hourly met window.

        High-level flow:
        1. Open remote Zarr lazily.
        2. Select required variables and bounding box.
        3. Materialize the tiny subset into CPU memory with `.compute()`.
        4. Split into hour-start and hour-end snapshots.
        5. Convert both snapshots to consistent torch tensors.
        """

        t0, t1 = self._canonicalize_hour_bounds(request.time)
        request_hour = BoundingBoxRequest(
            spatial=request.spatial,
            time=TimeBounds(start=t0, end=t1),
        )

        ds = self._open_dataset()
        # Resolve pressure vs model-level mode (and the vertical coord name) before
        # selecting variables, so model mode can pull in the extra fields (sp, q)
        # it needs for the hydrostatic pressure reconstruction.
        self._resolve_vertical_mode(ds)
        self._resolve_flux_accumulation(ds)
        self._resolve_time_cadence(ds)
        self._resolve_period_channels(ds)
        ds = self._select_variables(ds)

        # `ds` is the reader's memoized shared handle — do not close it here.
        if self.terrain_following:
            # Per-hour processing via the hour cache (perf #4): the shared
            # hour of adjacent windows is fetched/regridded once and its
            # tensor SHARED between the two windows.
            bundle_start = self._processed_hour(ds, t0, request.spatial)
            bundle_end = self._processed_hour(ds, t1, request.spatial)
        else:
            start_request = BoundingBoxRequest(
                spatial=request_hour.spatial,
                time=TimeBounds(start=t0, end=t0),
            )
            end_request = BoundingBoxRequest(
                spatial=request_hour.spatial,
                time=TimeBounds(start=t1, end=t1),
            )

            ds_start_lazy = self._slice_spatial_temporal(ds, start_request)
            ds_end_lazy = self._slice_spatial_temporal(ds, end_request)

            # Ensure time subsets only have 1 step before accessing values
            t0_sel, _ = self._coerce_time_bounds_for_dataset(ds_start_lazy, t0, t0)
            _, t1_sel = self._coerce_time_bounds_for_dataset(ds_end_lazy, t1, t1)
            ds_start_lazy = ds_start_lazy.sel({self.time_name: t0_sel})
            ds_end_lazy = ds_end_lazy.sel({self.time_name: t1_sel})

            # Subset vertical levels using lazy Dask arrays (only reads Z/Z_SFC
            # into memory to evaluate the bound)
            ds_start_sub, ds_end_sub, level_agl_m, height_agl_3d = (
                self._subset_vertical_levels_by_agl(
                    ds_start=ds_start_lazy,
                    ds_end=ds_end_lazy,
                    spatial=request.spatial,
                )
            )

            # Materialize only the fully sliced bounding boxes
            ds_start = ds_start_sub.compute()
            ds_end = ds_end_sub.compute()

        if self.terrain_following:
            agl = bundle_start["level"]
            metadata = MetFieldMetadata(
                lon=bundle_start["lon"],
                lat=bundle_start["lat"],
                level=agl,
                pressure_level_hpa=bundle_start["pressure_level_hpa"],
                time_start=t0,
                time_end=t1,
                variable_units=bundle_start["units"],
            )
            height_broadcast = np.broadcast_to(
                agl[:, None, None],
                (agl.size, bundle_start["lat"].size, bundle_start["lon"].size),
            ).copy()
            return HourlyMetTensors(
                hour_start=bundle_start["tensor"],
                hour_end=bundle_end["tensor"],
                metadata=metadata,
                channel_names=self.channel_names,
                height_agl_m=torch.as_tensor(
                    height_broadcast, dtype=self.dtype, device=self.device
                ),
                period_channels=self.period_channels,
                pressure_hpa=(bundle_start["pressure_hpa"], bundle_end["pressure_hpa"]),
            )

        hour_start = self._dataset_to_channel_tensor(ds_start)
        hour_end = self._dataset_to_channel_tensor(ds_end)

        metadata = MetFieldMetadata(
            lon=np.asarray(ds_start[self.lon_name].values),
            lat=np.asarray(ds_start[self.lat_name].values),
            level=level_agl_m,
            pressure_level_hpa=np.asarray(ds_start[self.level_name].values),
            time_start=t0,
            time_end=t1,
            variable_units=self._read_variable_units(ds_start),
        )

        height_agl_m = torch.as_tensor(height_agl_3d, dtype=self.dtype, device=self.device)

        return HourlyMetTensors(
            hour_start=hour_start,
            hour_end=hour_end,
            metadata=metadata,
            channel_names=self.channel_names,
            height_agl_m=height_agl_m,
            period_channels=self.period_channels,
        )

    def _processed_hour(self, ds: xr.Dataset, when: datetime, spatial: SpatialBounds) -> dict:
        """Fetch + fully process ONE met hour onto the terrain-following AGL grid,
        through the per-hour cache (perf review 2026-07-16 #4).

        Returns a bundle dict: ``tensor`` ([C, Za, Y, X], on the reader's
        device/dtype), ``lon``/``lat``/``level``/``pressure_level_hpa``/``units``.
        Cache hits return the SAME bundle object, so adjacent windows share the
        common hour's tensor — treat bundle tensors as read-only downstream.
        """
        key = (
            when,
            round(spatial.lon_min, 6),
            round(spatial.lon_max, 6),
            round(spatial.lat_min, 6),
            round(spatial.lat_max, 6),
            round(spatial.z_min, 3),
            round(spatial.z_max, 3),
        )
        with self._hour_cache_lock:
            bundle = self._hour_cache.get(key)
            if bundle is not None:
                self._hour_cache.move_to_end(key)
                self.hour_cache_hits += 1
                return bundle

        hour_request = BoundingBoxRequest(spatial=spatial, time=TimeBounds(start=when, end=when))
        ds_hour_lazy = self._slice_spatial_temporal(ds, hour_request)
        t_sel, _ = self._coerce_time_bounds_for_dataset(ds_hour_lazy, when, when)
        ds_hour_lazy = ds_hour_lazy.sel({self.time_name: t_sel})

        ds_hour_sub, height_agl_p = self._subset_vertical_levels_single_hour(ds_hour_lazy, spatial)
        ds_hour = ds_hour_sub.compute()

        tensor_p = self._dataset_to_channel_tensor(ds_hour)
        lon_arr = np.asarray(ds_hour[self.lon_name].values)
        lat_arr = np.asarray(ds_hour[self.lat_name].values)
        tensor_agl, level_out, pressure_level_hpa, pressure_hpa = self._resample_hour_to_agl(
            tensor_p, height_agl_p, ds_hour, lat_arr, lon_arr, spatial.z_max
        )
        bundle = dict(
            tensor=tensor_agl,
            lon=lon_arr,
            lat=lat_arr,
            level=level_out,
            pressure_level_hpa=pressure_level_hpa,
            pressure_hpa=pressure_hpa,
            units=self._read_variable_units(ds_hour),
        )
        with self._hour_cache_lock:
            self._hour_cache[key] = bundle
            while len(self._hour_cache) > self._HOUR_CACHE_MAX:
                self._hour_cache.popitem(last=False)
        return bundle

    def _subset_vertical_levels_single_hour(
        self, ds_hour: xr.Dataset, spatial: SpatialBounds
    ) -> tuple[xr.Dataset, np.ndarray]:
        """Single-hour analogue of `_subset_vertical_levels_by_agl` (terrain path).

        Subsets pressure levels by THIS hour's own AGL bounds and returns the
        per-column AGL heights — not window-averaged. Geopotential drift within a
        window is negligible (the same approximation the window-average made), and
        per-hour heights make an hour's processed tensor identical in both
        adjacent windows, which is what makes it cacheable.
        """
        if (
            int(ds_hour.sizes.get(self.lon_name, 0)) == 0
            or int(ds_hour.sizes.get(self.lat_name, 0)) == 0
        ):
            raise ValueError("Cannot subset vertical levels: empty spatial selection for met hour.")
        level_agl = self._compute_level_agl_m(ds_hour)
        if level_agl.size == 0:
            raise ValueError("Computed empty AGL arrays for met hour.")
        if not np.isfinite(level_agl).all():
            raise ValueError(
                "Geopotential-derived AGL heights contain non-finite values in the "
                "requested region/time window. The meteorology store is incomplete or "
                "corrupted, or the source dataset is missing required geopotential "
                "coverage for this slice."
            )
        level_values = np.asarray(ds_hour[self.level_name].values)
        level_mask = (np.nanmax(level_agl, axis=(1, 2)) >= spatial.z_min) & (
            np.nanmin(level_agl, axis=(1, 2)) <= spatial.z_max
        )
        if not np.any(level_mask):
            raise ValueError(
                "No vertical levels intersect requested AGL bounds "
                f"[{spatial.z_min}, {spatial.z_max}] m"
            )
        ds_sub = ds_hour.sel({self.level_name: level_values[level_mask]})
        return ds_sub, self._compute_level_agl_m(ds_sub)

    def _resample_hour_to_agl(
        self,
        tensor_p: torch.Tensor,
        height_agl_p: np.ndarray,
        ds_hour: xr.Dataset,
        lat_arr: np.ndarray,
        lon_arr: np.ndarray,
        z_max_m: float,
    ) -> tuple[torch.Tensor, np.ndarray, np.ndarray, torch.Tensor]:
        """Resample ONE hour's pressure-level channels onto the fixed AGL grid.

        Returns the channel tensor, the AGL levels, the bbox-mean pressure per
        level (hPa) and the per-column pressure on the AGL grid (hPa, tensor).

        FLEXPART-style hybrid coordinate (Finding 7): per-column regrid excluding
        sub-surface levels, then slope-correct `w` into the AGL frame. Runs on the
        met prefetch thread, once per hour (perf #3/#4) — never in the per-step
        hot path.
        """
        agl_levels = (
            self.agl_levels_m if self.agl_levels_m is not None else default_agl_levels(z_max_m)
        )
        weights = compute_agl_regrid_weights(height_agl_p, agl_levels)
        arr_agl = apply_agl_regrid(tensor_p.detach().cpu().numpy(), weights)

        # Slope-correct w into the terrain-following frame (needs u, v, w present).
        if all(k in self.channel_names for k in ("u", "v", "w")):
            z_sfc = np.asarray(ds_hour[self.variable_map["z_sfc"]].values)
            if z_sfc.ndim == 3:
                z_sfc = z_sfc[0]
            terrain_m = z_sfc / GRAVITY_M_S2
            dhdx, dhdy = terrain_gradient(terrain_m, lat_arr, lon_arr)
            ui = self.channel_names.index("u")
            vi = self.channel_names.index("v")
            wi = self.channel_names.index("w")
            arr_agl[wi] = slope_correct_w(
                arr_agl[wi],
                arr_agl[ui],
                arr_agl[vi],
                dhdx,
                dhdy,
                agl_levels,
                float(agl_levels[-1]),
            )

        # Per-column pressure on the AGL grid (hPa) and its bbox mean per level. On
        # model levels the 3-D pressure is the hydrostatic reconstruction; on
        # pressure levels it is the level coordinate broadcast, so after the AGL
        # regrid each column has its own pressure at each AGL height. Hanna's
        # density and θ (decision 0025) and Emanuel convection (A02) use the
        # per-column field; the mean is metadata only.
        pressure_p_hpa = np.ascontiguousarray(self._column_pressure_pa(ds_hour) / 100.0)
        pressure_agl = apply_agl_regrid(pressure_p_hpa[None], weights)[0]
        pressure_level_hpa = pressure_agl.mean(axis=(1, 2))  # already hPa

        tensor_agl = torch.as_tensor(arr_agl, dtype=self.dtype, device=self.device)
        pressure_hpa = torch.as_tensor(pressure_agl, dtype=self.dtype, device=self.device)
        return (
            tensor_agl,
            np.asarray(agl_levels, dtype="float64"),
            pressure_level_hpa,
            pressure_hpa,
        )

    #: Store attributes copied into run_metadata.json (met format 2.0,
    #: "Provenance attributes"; task B1). Absent ones are left out.
    PROVENANCE_ATTRS = (
        "glide_format",
        "glide_format_version",
        "glide_format_definition",
        "glide_vertical_coordinate",
        "glide_flux_accumulation_seconds",
        "glide_flux_averaging_seconds",
        "glide_filled_values",
        "source_dataset",
        "source_access",
        "producer",
        "producer_version",
        "producer_commit",
        "processing",
        "compression",
        "domain",
        "recipe",
        "recipe_text",
    )

    def store_provenance(self) -> list[dict[str, object]]:
        """Provenance attributes of each store this reader reads, in order.

        Reads store-level metadata only (consolidated), never data. A store
        whose metadata cannot be read is listed with the error, so a run's
        record says so rather than failing.
        """

        out: list[dict[str, object]] = []
        for store in self.zarr_stores:
            entry: dict[str, object] = {"store": str(store)}
            try:
                opts = {"token": "anon"} if str(store).startswith("gs://") else None
                attrs = xr.open_zarr(
                    store, consolidated=True, chunks=None, storage_options=opts
                ).attrs
                entry.update({k: attrs[k] for k in self.PROVENANCE_ATTRS if k in attrs})
            except Exception as exc:  # noqa: BLE001 - recorded, not raised
                entry["error"] = f"{type(exc).__name__}: {exc}"
            out.append(entry)
        return out

    def get_lon_lat_coverage(self) -> tuple[float, float, float, float]:
        """Grid extent after longitude normalisation (`_ensure_monotonic_longitude`)."""

        ds = self._open_dataset()
        lon = np.asarray(ds[self.lon_name].values, dtype=np.float64)
        lat = np.asarray(ds[self.lat_name].values, dtype=np.float64)
        return float(lon.min()), float(lon.max()), float(lat.min()), float(lat.max())

    def get_time_coverage(self) -> tuple[datetime, datetime]:
        """Return the first and last timestamps available in the dataset."""

        # Shared memoized handle — do not close it here.
        ds = self._open_dataset()
        time_coord = ds[self.time_name]
        if int(time_coord.size) == 0:
            raise ValueError(f"Dataset time coordinate {self.time_name!r} is empty")

        values = np.asarray(time_coord.values)
        start = self._time_value_to_utc_datetime(values[0])
        end = self._time_value_to_utc_datetime(values[-1])
        return start, end

    @staticmethod
    def _resolve_stores(zarr_store: str | Sequence[str]) -> tuple[str, ...]:
        """Normalize the user-supplied store argument into a tuple of URIs.

        Local glob patterns are expanded; remote URIs (e.g. `gs://...`) are passed
        through unchanged. The returned tuple is non-empty and deduplicated while
        preserving order.
        """

        if isinstance(zarr_store, str):
            candidates: list[str] = [zarr_store]
        else:
            candidates = list(zarr_store)
            if not candidates:
                raise ValueError("zarr_store list cannot be empty")
            if not all(isinstance(s, str) and s for s in candidates):
                raise ValueError("zarr_store list entries must all be non-empty strings")

        resolved: list[str] = []
        for candidate in candidates:
            expanded = os.path.expandvars(os.path.expanduser(candidate))
            is_remote = "://" in expanded
            has_glob = any(c in expanded for c in "*?[")
            if has_glob and not is_remote:
                matches = sorted(glob.glob(expanded))
                if not matches:
                    raise FileNotFoundError(f"Glob pattern {candidate!r} matched no Zarr stores")
                resolved.extend(matches)
            else:
                resolved.append(expanded)

        # Dedupe while preserving order.
        seen: set[str] = set()
        unique: list[str] = []
        for store in resolved:
            if store not in seen:
                seen.add(store)
                unique.append(store)

        return tuple(unique)

    def _ensure_monotonic_longitude(self, ds: xr.Dataset) -> xr.Dataset:
        """Guarantee a strictly ascending longitude coordinate.

        ARCO ERA5 uses 0..360 longitude. Regional subsets that cross Greenwich
        (e.g. our EUROPE domain) are stored as the concatenation of two halves
        — [262..359.75] then [0..39.5] — which leaves a non-monotonic 1D index
        on disk. Any pandas-style `.sel(slice(...))` against that coord raises
        KeyError, and downstream xarray/dask graph optimisations that prune
        chunks by coordinate range silently break, causing the runtime to
        materialise the full domain on every fetch.

        Mapping values >= 180 to (value - 360) restores monotonicity in the
        common case (data laid out as `[180..360, 0..180)` storage order with
        a single wrap) via a lazy `assign_coords` that does not touch chunk
        data. If a single convention swap is insufficient (data scrambled or
        descending), an explicit `isel` re-sort runs as a fallback. The
        downstream slice path assumes ascending order, so descending-monotonic
        layouts are normalised too.
        """

        lon = np.asarray(ds[self.lon_name].values, dtype=np.float64)
        if lon.size <= 1:
            return ds

        new_lon = np.where(lon >= 180.0, lon - 360.0, lon)
        if np.all(np.diff(lon) > 0):
            # Already ascending. GLIDE's configurations give longitudes in
            # -180..180, so an ascending 0..360 store that stays ascending in
            # -180..180 (a box west of Greenwich, e.g. met-bazarr's NAM stores,
            # 240..305) is relabelled to match. Without this the particles, at
            # -120..-55, fell outside the met grid's 240..305 and were silently
            # held at its western edge (task B12, 24 Nov 2026). A box straddling
            # 180 E would not stay ascending and keeps 0..360.
            if float(lon.max()) > 180.0 and np.all(np.diff(new_lon) > 0):
                return ds.assign_coords({self.lon_name: new_lon})
            return ds
        if np.all(np.diff(new_lon) > 0):
            return ds.assign_coords({self.lon_name: new_lon})

        order = np.argsort(new_lon)
        return ds.assign_coords({self.lon_name: new_lon}).isel({self.lon_name: order})

    def _open_dataset(self) -> xr.Dataset:
        """Return the memoized lazy handle on the configured Zarr store(s).

        Opens on first use and reuses the handle thereafter. Callers must NOT
        close the returned dataset — it is shared. Use `close()` to release it.
        """

        cached = self._dataset_cache
        if cached is not None:
            return cached

        with self._dataset_lock:
            if self._dataset_cache is None:
                self._dataset_cache = self._open_dataset_uncached()
            return self._dataset_cache

    def close(self) -> None:
        """Release the memoized store handle (and any file descriptors behind it).

        Safe to call more than once; the next `_open_dataset` reopens.
        """

        with self._dataset_lock:
            ds, self._dataset_cache = self._dataset_cache, None
        if ds is not None:
            close_fn = getattr(ds, "close", None)
            if callable(close_fn):
                close_fn()

    def _open_dataset_uncached(self) -> xr.Dataset:
        """Open the configured Zarr store(s) lazily.

        For a single store this is a straight `xr.open_zarr` call. For multiple
        stores, each is opened independently, sorted by first timestamp, validated
        for matching spatial/level coordinates, and concatenated along the time
        dimension. Any duplicate timestamps (e.g. from month-boundary overlap)
        are collapsed by keeping the first occurrence. The returned dataset always
        has a strictly monotonic longitude coordinate.
        """

        if len(self.zarr_stores) == 1:
            ds = xr.open_zarr(
                self.zarr_stores[0],
                consolidated=True,
                chunks=self.chunk_overrides or "auto",
            )
            return self._ensure_monotonic_longitude(ds)

        datasets = [
            self._ensure_monotonic_longitude(
                xr.open_zarr(store, consolidated=True, chunks=self.chunk_overrides or "auto")
            )
            for store in self.zarr_stores
        ]

        order = sorted(
            range(len(datasets)),
            key=lambda i: np.asarray(datasets[i][self.time_name].values).min(),
        )
        datasets = [datasets[i] for i in order]
        ordered_stores = [self.zarr_stores[i] for i in order]

        ref = datasets[0]
        # Resolve the vertical coordinate name from the store itself: model-level
        # cubes use "hybrid", not the "level" default. (fetch_hourly_window resolves
        # this too, but the multi-store coord-match check below runs first.)
        level_coord = self.level_name
        if level_coord not in ref.dims:
            level_coord = next(
                (c for c in ("hybrid", "level", "model_level") if c in ref.dims), level_coord
            )
        for i, ds in enumerate(datasets[1:], 1):
            for coord in (self.lat_name, self.lon_name, level_coord):
                if coord not in ds.coords and coord not in ds.variables:
                    raise ValueError(
                        f"Zarr store {ordered_stores[i]!r} is missing coordinate {coord!r}"
                    )
                if not np.array_equal(np.asarray(ref[coord].values), np.asarray(ds[coord].values)):
                    raise ValueError(
                        f"Zarr store {ordered_stores[i]!r} has {coord!r} coordinate "
                        f"that does not match {ordered_stores[0]!r}; cannot stitch "
                        "stores along time."
                    )

        combined = xr.concat(
            datasets,
            dim=self.time_name,
            coords="minimal",
            compat="override",
            join="exact",
        )

        times = np.asarray(combined[self.time_name].values)
        _, first_idx = np.unique(times, return_index=True)
        if first_idx.size != times.size:
            combined = combined.isel({self.time_name: np.sort(first_idx)})

        return combined

    def _select_variables(self, ds: xr.Dataset) -> xr.Dataset:
        """Select only required meteorological fields."""

        dataset_vars: Sequence[str] = tuple(
            self.variable_map[k] for k in self.required_variable_keys
        )
        missing = [name for name in dataset_vars if name not in ds.variables]
        if missing:
            raise KeyError(f"Required variables missing from dataset: {missing}")
        return ds[list(dataset_vars)]

    def _read_variable_units(self, ds: xr.Dataset) -> dict[str, str]:
        """Read units attrs for all configured logical variables."""

        units: dict[str, str] = {}
        for key in self.required_variable_keys:
            var_name = self.variable_map[key]
            unit = str(ds[var_name].attrs.get("units", "")).strip()
            if not unit:
                raise ValueError(
                    f"Variable {var_name!r} is missing units metadata; cannot safely normalize fields"
                )
            units[key] = unit
        return units

    def _slice_spatial_temporal(self, ds: xr.Dataset, request: BoundingBoxRequest) -> xr.Dataset:
        """Apply bounding-box slicing in physical coordinates.

        Important details to finalize during implementation:
        - Longitude wrap handling around 180/-180.
        - Coordinate ordering (ERA5 latitude often descending).
        - Vertical coordinate transform if data are pressure levels while the
          particle state uses geometric altitude.
        """

        spatial = request.spatial
        time = request.time
        time_start, time_end = self._coerce_time_bounds_for_dataset(ds, time.start, time.end)

        lon_values = np.asarray(ds[self.lon_name].values, dtype=np.float64)
        lon_is_360 = float(np.nanmin(lon_values)) >= 0.0 and float(np.nanmax(lon_values)) > 180.0
        if lon_is_360:
            lon_min = spatial.lon_min % 360.0
            lon_max = spatial.lon_max % 360.0
        else:
            lon_min = ((spatial.lon_min + 180.0) % 360.0) - 180.0
            lon_max = ((spatial.lon_max + 180.0) % 360.0) - 180.0

        # Slice temporal and latitude bounds first to dramatically reduce
        # the dask graph size and memory footprint before any longitude operations.
        ds = ds.sel(
            {
                self.time_name: slice(time_start, time_end),
            }
        )

        lat_values = ds[self.lat_name].values
        lat_descending = lat_values[0] > lat_values[-1]
        # Edge strip (decision 0019): where no grid point lies on a bound, take the
        # first point beyond it as well, so particles between the outermost
        # interior point and the bound interpolate instead of clamping. A grid
        # whose points fall on the bounds (ERA5 on the EUR/NAM boxes) is unchanged.
        lat_lo = _pad_lower(lat_values, spatial.lat_min)
        lat_hi = _pad_upper(lat_values, spatial.lat_max)
        lat_slice = slice(lat_hi, lat_lo) if lat_descending else slice(lat_lo, lat_hi)
        ds = ds.sel({self.lat_name: lat_slice})

        if int(ds.sizes.get(self.lat_name, 0)) == 0:
            raise ValueError(
                "Latitude subset is empty after slicing. "
                f"Requested [{spatial.lat_min}, {spatial.lat_max}] deg."
            )

        # Slice longitude safely without .where(drop=True) over massive datasets
        lon_min = _pad_lower(lon_values, lon_min)
        lon_max = _pad_upper(lon_values, lon_max)
        if lon_min <= lon_max:
            ds = ds.sel({self.lon_name: slice(lon_min, lon_max)})
        else:
            ds1 = ds.sel({self.lon_name: slice(lon_min, None)})
            ds2 = ds.sel({self.lon_name: slice(None, lon_max)})
            ds = xr.concat([ds1, ds2], dim=self.lon_name)

        if int(ds.sizes.get(self.lon_name, 0)) == 0:
            lon_convention = "0..360" if lon_is_360 else "-180..180"
            raise ValueError(
                "Longitude subset is empty after slicing. "
                f"Requested [{spatial.lon_min}, {spatial.lon_max}] deg; "
                f"interpreted as [{lon_min}, {lon_max}] in {lon_convention} coordinates."
            )

        return ds

    def _subset_vertical_levels_by_agl(
        self,
        ds_start: xr.Dataset,
        ds_end: xr.Dataset,
        spatial: SpatialBounds,
    ) -> tuple[xr.Dataset, xr.Dataset, np.ndarray, np.ndarray]:
        """Subset pressure levels using geopotential-derived geometric AGL bounds.

        Returns ``(ds_start_sub, ds_end_sub, level_agl_mean, height_agl_3d)`` where
        ``level_agl_mean`` is the per-level spatial-mean AGL (1D, for metadata) and
        ``height_agl_3d`` is the full ``[Z, Y, X]`` AGL height (per-window average
        of start/end), for per-column vertical-gradient schemes.
        """

        if (
            int(ds_start.sizes.get(self.lon_name, 0)) == 0
            or int(ds_start.sizes.get(self.lat_name, 0)) == 0
        ):
            raise ValueError(
                "Cannot subset vertical levels: empty spatial selection in ds_start "
                f"(lat={int(ds_start.sizes.get(self.lat_name, 0))}, lon={int(ds_start.sizes.get(self.lon_name, 0))})."
            )
        if (
            int(ds_end.sizes.get(self.lon_name, 0)) == 0
            or int(ds_end.sizes.get(self.lat_name, 0)) == 0
        ):
            raise ValueError(
                "Cannot subset vertical levels: empty spatial selection in ds_end "
                f"(lat={int(ds_end.sizes.get(self.lat_name, 0))}, lon={int(ds_end.sizes.get(self.lon_name, 0))})."
            )

        level_agl_start = self._compute_level_agl_m(ds_start)
        level_agl_end = self._compute_level_agl_m(ds_end)

        if level_agl_start.size == 0 or level_agl_end.size == 0:
            raise ValueError(
                "Computed empty AGL arrays. This usually means the spatial subset is empty or the source "
                "geopotential fields are missing the expected [level, lat, lon] coverage."
            )

        if not np.isfinite(level_agl_start).all() or not np.isfinite(level_agl_end).all():
            raise ValueError(
                "Geopotential-derived AGL heights contain non-finite values in the requested region/time window. "
                "The meteorology store is incomplete or corrupted, or the source dataset is missing required "
                "geopotential coverage for this slice."
            )

        level_values = np.asarray(ds_start[self.level_name].values)

        level_agl_min = np.fmin(
            np.nanmin(level_agl_start, axis=(1, 2)),
            np.nanmin(level_agl_end, axis=(1, 2)),
        )
        level_agl_max = np.fmax(
            np.nanmax(level_agl_start, axis=(1, 2)),
            np.nanmax(level_agl_end, axis=(1, 2)),
        )
        level_mask = (level_agl_max >= spatial.z_min) & (level_agl_min <= spatial.z_max)

        if not np.any(level_mask):
            raise ValueError(
                "No vertical levels intersect requested AGL bounds "
                f"[{spatial.z_min}, {spatial.z_max}] m"
            )

        selected_levels = level_values[level_mask]
        ds_start_sub = ds_start.sel({self.level_name: selected_levels})
        ds_end_sub = ds_end.sel({self.level_name: selected_levels})

        level_agl_start_sub = self._compute_level_agl_m(ds_start_sub)
        level_agl_end_sub = self._compute_level_agl_m(ds_end_sub)
        # Per-window average 3D height [Z, Y, X]; geopotential barely shifts within
        # an hour so a single averaged field is sufficient for gradient schemes.
        height_agl_3d = 0.5 * (level_agl_start_sub + level_agl_end_sub)
        level_agl_m = 0.5 * (
            np.mean(level_agl_start_sub, axis=(1, 2)) + np.mean(level_agl_end_sub, axis=(1, 2))
        )

        return ds_start_sub, ds_end_sub, level_agl_m, height_agl_3d

    def _compute_level_agl_m(self, ds_time_slice: xr.Dataset) -> np.ndarray:
        """Compute geometric height above ground level in meters for each level."""

        z_name = self.variable_map["z"]
        z_sfc_name = self.variable_map["z_sfc"]
        z_level = np.asarray(ds_time_slice[z_name].values)
        z_sfc = np.asarray(ds_time_slice[z_sfc_name].values)

        self._validate_units("z", str(ds_time_slice[z_name].attrs.get("units", "")))
        self._validate_units("z_sfc", str(ds_time_slice[z_sfc_name].attrs.get("units", "")))

        if z_level.ndim != 3:
            raise ValueError("geopotential must be a 3D field [z, y, x]")
        if z_sfc.ndim == 2:
            z_sfc_3d = z_sfc[None, :, :]
        elif z_sfc.ndim == 3:
            z_sfc_3d = z_sfc
        else:
            raise ValueError("geopotential_at_surface must be a 2D or 3D field")

        # NOT clamped at 0: pressure levels below ground legitimately have negative
        # AGL, and clamping them collapsed every sub-surface level onto z=0. That
        # gave zero-thickness layers, which `_vertical_gradient` then divided by
        # (guarded only by its 1e-6 floor) -> |dtheta/dz| up to 5e6 K/m over the
        # Alps vs a true max of 0.1. Consumers that need a positive height clamp
        # locally (e.g. `free_trop_diffusivity(height.clamp(min=Z_MIN_M), ...)`).
        return (z_level - z_sfc_3d) / GRAVITY_M_S2

    def _pressure_levels_to_pa(self, ds_time_slice: xr.Dataset) -> np.ndarray:
        """Convert vertical coordinate values to pressure in Pascals."""

        level_vals = np.asarray(ds_time_slice[self.level_name].values, dtype=np.float64)
        level_units = self._normalize_units(
            str(ds_time_slice[self.level_name].attrs.get("units", ""))
        )

        if level_units in {"pa", "pascal", "pascals"}:
            return level_vals
        if level_units in {"hpa", "hectopascal", "hectopascals", "mbar", "mb", "millibar"}:
            return level_vals * 100.0

        return level_vals * 100.0 if float(np.nanmax(level_vals)) <= 2000.0 else level_vals

    def _column_pressure_pa(self, ds_time_slice: xr.Dataset) -> np.ndarray:
        """Per-level pressure ``[Z, Y, X]`` in Pa for one (time-squeezed) slice.

        Pressure levels: the 1-D level coordinate broadcast over the horizontal.
        Model levels: reconstructed hydrostatically from geopotential + surface
        pressure + virtual temperature, since the hybrid coordinate is not a
        pressure (see `model_level_pressure_pa`).
        """

        if not self._is_model_level:
            p_1d = self._pressure_levels_to_pa(ds_time_slice)  # [Z] Pa
            shape = (
                int(ds_time_slice[self.level_name].size),
                int(ds_time_slice[self.lat_name].size),
                int(ds_time_slice[self.lon_name].size),
            )
            return np.ascontiguousarray(np.broadcast_to(p_1d[:, None, None], shape))

        vm = self.variable_map
        q_name = vm.get("q")
        q = (
            np.asarray(ds_time_slice[q_name].values)
            if q_name is not None and q_name in ds_time_slice
            else None
        )
        return model_level_pressure_pa(
            geopotential_m2s2=np.asarray(ds_time_slice[vm["z"]].values),
            surface_geopotential_m2s2=np.asarray(ds_time_slice[vm["z_sfc"]].values),
            surface_pressure_pa=np.asarray(ds_time_slice[vm["sp"]].values),
            temperature_k=np.asarray(ds_time_slice[vm["t"]].values),
            specific_humidity=q,
        )

    def _coerce_time_bounds_for_dataset(
        self,
        ds: xr.Dataset,
        start: datetime,
        end: datetime,
    ) -> tuple[datetime | np.datetime64, datetime | np.datetime64]:
        """Match request datetime objects to dataset time coordinate representation."""

        time_coord = ds[self.time_name]
        if np.issubdtype(time_coord.dtype, np.datetime64):
            start_utc = start.astimezone(UTC).replace(tzinfo=None)
            end_utc = end.astimezone(UTC).replace(tzinfo=None)
            return np.datetime64(start_utc), np.datetime64(end_utc)
        return start, end

    def _time_value_to_utc_datetime(self, value: object) -> datetime:
        """Normalize a dataset time coordinate value to UTC datetime."""

        value_array = np.asarray(value)
        if np.issubdtype(value_array.dtype, np.datetime64):
            iso_value = np.datetime_as_string(value_array.astype("datetime64[s]"), timezone="UTC")
            return datetime.fromisoformat(iso_value.replace("Z", "+00:00"))

        if isinstance(value, datetime):
            if value.tzinfo is None:
                return value.replace(tzinfo=UTC)
            return value.astimezone(UTC)

        raise TypeError(f"Unsupported time coordinate value type: {type(value)!r}")

    def _canonicalize_hour_bounds(self, bounds: TimeBounds) -> tuple[datetime, datetime]:
        """Return the exact met-window start/end timestamps used for interpolation.

        One window is one source timestep wide, snapped onto the store's own sample
        grid, so both ends land on real timestamps and `.sel` finds them exactly.
        """

        t0 = self.floor_to_window_start(bounds.start)
        t1 = t0 + timedelta(seconds=self.met_interval_seconds)
        return t0, t1

    def _dataset_to_channel_tensor(self, ds_time_slice: xr.Dataset) -> torch.Tensor:
        """Convert one xarray time-slice into [channels, z, y, x] torch tensor."""

        channels: list[np.ndarray] = []
        logical_keys = self.channel_names
        units_by_key = self._read_variable_units(ds_time_slice)

        temperature = np.asarray(ds_time_slice[self.variable_map["t"]].values)
        if temperature.ndim != 3:
            raise ValueError("temperature must be a 3D field [z, y, x] for omega->w conversion")
        self._validate_units("t", units_by_key["t"])

        # 3-D pressure for the omega->w conversion: the level coordinate on pressure
        # levels, or the hydrostatic reconstruction on model levels. Computed once.
        pressure_pa_3d = self._column_pressure_pa(ds_time_slice) if "w" in logical_keys else None

        for key in logical_keys:
            var_name = self.variable_map[key]
            arr = np.asarray(ds_time_slice[var_name].values)
            self._validate_units(key, units_by_key[key])

            # Ensure shape is [z, y, x]. For 2D fields (e.g. BLH), broadcast over z.
            if arr.ndim == 2:
                z_size = int(ds_time_slice[self.level_name].size)
                arr = np.broadcast_to(arr[None, :, :], (z_size, *arr.shape))
            elif arr.ndim != 3:
                raise ValueError(
                    f"Unsupported variable rank for {var_name}: expected 2D or 3D, got {arr.ndim}D"
                )

            if key == "w":
                arr = self._convert_vertical_velocity_to_m_s(
                    omega_or_w=arr,
                    units=units_by_key[key],
                    pressure_pa=pressure_pa_3d,
                    temperature_k=temperature,
                )
            elif key == "shf":
                arr = self._convert_shf_to_w_per_m2(arr, units_by_key[key])

            channels.append(arr)

        stacked = np.stack(channels, axis=0)  # [channels, z, y, x]
        tensor = torch.as_tensor(stacked, dtype=self.dtype, device=self.device)
        return tensor

    def _validate_units(self, logical_key: str, units: str) -> None:
        """Validate units for each logical meteorological variable."""

        norm = self._normalize_units(units)

        if logical_key in ("u", "v", "w"):
            if self._is_velocity_units(norm):
                return
            if logical_key == "w" and self._is_pressure_tendency_units(norm):
                return
            raise ValueError(f"Unsupported units {units!r} for variable {logical_key!r}")

        if logical_key in ("blh",):
            if norm in {"m", "meter", "metre", "meters", "metres"}:
                return
            raise ValueError(f"Unsupported units {units!r} for variable {logical_key!r}")

        if logical_key in ("sp",):
            if norm in {"pa", "pascal", "pascals"}:
                return
            raise ValueError(f"Unsupported units {units!r} for variable {logical_key!r}")

        if logical_key in ("t",):
            if norm in {"k", "kelvin"}:
                return
            raise ValueError(f"Unsupported units {units!r} for variable {logical_key!r}")

        if logical_key in ("z", "z_sfc"):
            if norm in {
                "m**2s**-2",
                "m2/s2",
                "m^2s^-2",
                "m2s-2",
                "m2s**-2",
                "m^2/s^2",
                "m2/s^2",
            }:
                return
            raise ValueError(f"Unsupported units {units!r} for variable {logical_key!r}")

        if logical_key in ("ustar",):
            if self._is_velocity_units(norm):
                return
            raise ValueError(f"Unsupported units {units!r} for variable {logical_key!r}")

        if logical_key in ("shf",):
            if self._is_flux_density_units(norm) or self._is_flux_accumulated_units(norm):
                return
            raise ValueError(f"Unsupported units {units!r} for variable {logical_key!r}")

        if logical_key in ("q",):
            # Specific humidity is dimensionless (kg/kg). ARCO ERA5 publishes
            # it with units "kg kg**-1" or sometimes empty. Accept both.
            if norm in {"kg/kg", "kgkg-1", "kgkg**-1", "kg*kg-1", "kg*kg**-1", "1", ""}:
                return
            raise ValueError(f"Unsupported units {units!r} for variable {logical_key!r}")

    def _convert_vertical_velocity_to_m_s(
        self,
        omega_or_w: np.ndarray,
        units: str,
        pressure_pa: np.ndarray,
        temperature_k: np.ndarray,
    ) -> np.ndarray:
        """Convert vertical velocity to geometric m/s when needed.

        ERA5 vertical velocity is often provided as omega = dp/dt with units Pa/s
        (on both pressure levels and model levels). The LPDM particle state uses
        geometric altitude z (m), so advection requires dz/dt in m/s:

            w = dz/dt = -(R_d * T / (g * p)) * omega

        `pressure_pa` is the full 3-D pressure field ``[Z, Y, X]`` — the level
        coordinate broadcast on pressure levels, or the hydrostatically
        reconstructed field on model levels.
        """

        norm = self._normalize_units(units)
        if self._is_velocity_units(norm):
            return omega_or_w
        if not self._is_pressure_tendency_units(norm):
            raise ValueError(f"Unsupported units {units!r} for vertical velocity")

        p_3d = np.asarray(pressure_pa, dtype=np.float64)
        if p_3d.ndim != 3:
            raise ValueError("pressure field for omega->w must be 3D [Z, Y, X]")
        omega = np.asarray(omega_or_w, dtype=np.float64)
        temp = np.asarray(temperature_k, dtype=np.float64)
        w_m_s = -(R_DRY_AIR_J_KG_K * temp / (GRAVITY_M_S2 * p_3d)) * omega
        return w_m_s

    @staticmethod
    def _normalize_units(units: str) -> str:
        """Normalize unit strings for robust comparisons."""

        return units.strip().lower().replace(" ", "")

    @staticmethod
    def _is_velocity_units(norm_units: str) -> bool:
        return norm_units in {"m/s", "m.s-1", "ms-1", "ms**-1", "m*s^-1", "m*s**-1"}

    @staticmethod
    def _is_pressure_tendency_units(norm_units: str) -> bool:
        return norm_units in {
            "pa/s",
            "pas-1",
            "pas**-1",
            "pa*s^-1",
            "pa*s**-1",
            "pa.s-1",
        }

    @staticmethod
    def _is_flux_density_units(norm_units: str) -> bool:
        """Recognize instantaneous heat-flux units (W/m^2)."""

        return norm_units in {
            "w/m**2",
            "wm**-2",
            "wm-2",
            "w/m^2",
            "w/m2",
            "w*m**-2",
            "w*m^-2",
            "w.m-2",
        }

    @staticmethod
    def _is_flux_accumulated_units(norm_units: str) -> bool:
        """Recognize accumulated heat-flux units (J/m^2)."""

        return norm_units in {
            "j/m**2",
            "jm**-2",
            "jm-2",
            "j/m^2",
            "j/m2",
            "j*m**-2",
            "j*m^-2",
            "j.m-2",
        }

    def _convert_shf_to_w_per_m2(self, arr: np.ndarray, units: str) -> np.ndarray:
        """Return sensible heat flux in W/m^2, POSITIVE UPWARD.

        Two conversions happen here:

        1. De-accumulation: ECMWF/ARCO ERA5 stores `surface_sensible_heat_flux`
           accumulated over the hour (J/m^2); dividing by `accumulation_seconds`
           gives the mean W/m^2. Instantaneous W/m^2 fields pass through.
        2. Sign flip: ECMWF uses the convention **positive = downward** for
           surface energy fluxes, so a daytime (upward) sensible heat flux is
           stored NEGATIVE. GLIDE's boundary-layer physics
           (`obukhov_length`, `convective_velocity` in `turbulence/hanna.py`)
           assumes **positive = upward**. We negate here so the whole downstream
           pipeline sees the physics convention.

        NOTE: the ARCO store's CF `standard_name` is
        `surface_upward_sensible_heat_flux`, which is MISLABELLED — the data
        follows the ECMWF downward-positive convention (verified against the
        EUROPE store 2026-07-02: midday-over-land sshf is negative). Trust the
        convention, not the attribute. The de-accumulated
        `instantaneous_surface_sensible_heat_flux` alternative uses the same
        downward-positive convention, so the flip applies to both unit branches.
        """

        norm = self._normalize_units(units)
        if self._is_flux_density_units(norm):
            flux_w_m2 = arr
        elif self._is_flux_accumulated_units(norm):
            if self.accumulation_seconds is None:
                raise ValueError(
                    f"Refusing to de-accumulate surface_sensible_heat_flux: its units "
                    f"({units!r}) say the field is ACCUMULATED, but the store does not say "
                    "over what period. The units carry no period, so it cannot be inferred "
                    "from the data, and a wrong divisor silently rescales the surface heat "
                    "flux -- which sets the Obukhov length and therefore the stable/"
                    "convective regime the turbulence scheme picks. Tag the store with the "
                    "attr glide_flux_accumulation_seconds (3600 for ERA5; "
                    "scripts/download_sample_cube.py does this), or construct the reader "
                    "with accumulation_seconds=<period>. Note this is the SOURCE's "
                    "accumulation period, which does not change if you subsample the store "
                    "in time. See docs/met_schema.md."
                )
            flux_w_m2 = arr / float(self.accumulation_seconds)
        else:
            raise ValueError(f"Unsupported units {units!r} for surface_sensible_heat_flux")
        # ECMWF downward-positive -> GLIDE upward-positive.
        flux_w_m2 = -flux_w_m2
        self._check_shf_magnitude(flux_w_m2, units)
        return flux_w_m2

    def _check_shf_magnitude(self, flux_w_m2: np.ndarray, units: str) -> None:
        """Fail once per reader if the converted heat flux is physically impossible.

        Independent of the units attr and the store tag, so it catches the case where
        both lie: a field left undivided, or divided by something orders of magnitude
        wrong. Runs on the first converted window only -- the field is already in
        memory, so the cost is one reduction per reader, and a later window cannot be
        wrong in a way the first was not.

        Deliberately one-sided. Over-division leaves a small field, and a calm night
        genuinely has |H| of a few W/m^2, so a lower bound would fire on real data.
        """

        if self._shf_magnitude_checked:
            return
        self._shf_magnitude_checked = True

        finite = flux_w_m2[np.isfinite(flux_w_m2)]
        if finite.size == 0:
            return
        peak = float(np.max(np.abs(finite)))
        if peak <= SHF_PLAUSIBLE_MAX_W_M2:
            return

        divisor = (
            "no de-accumulation (units read as instantaneous W/m^2)"
            if self.accumulation_seconds is None
            else f"a divisor of {self.accumulation_seconds} s"
        )
        raise ValueError(
            f"surface_sensible_heat_flux converts to a peak magnitude of {peak:.3g} W/m^2, "
            f"above the physical ceiling of {SHF_PLAUSIBLE_MAX_W_M2:.0f} W/m^2, using {divisor} "
            f"on units {units!r}. Either the units attr misdescribes the field or the "
            "accumulation period is wrong by orders of magnitude; both corrupt the Obukhov "
            "length and the turbulence regime choice. Check the store's units and its "
            "glide_flux_accumulation_seconds attr. See docs/met_schema.md."
        )
