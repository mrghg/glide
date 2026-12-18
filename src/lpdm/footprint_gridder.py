"""GPU-based footprint accumulation module.

Output units convention: each cell of the footprint tensor accumulates
`Σ over active particles in cell of (weight_i × dt_step_seconds)` where `weight_i`
is the per-particle weight set by the release generator (typically `1/n_particles`
for uniform releases). The raw value therefore has dimensionality
`(dimensionless mass fraction) × seconds`, i.e. residence time per unit released
mass. With density weighting `dry_air` (the default, decision 0022) each term is
also divided by the dry-air density at the particle, so the value is in
s m³ kg⁻¹, and M_air / h converts the 0–h m layer to m² s mol⁻¹ directly.

Conversion to a physical sensitivity (e.g. ppm per (μmol/m²/s) emission flux)
requires additional factors not applied here: cell volume, mixed-layer thickness,
air density, and molar-mass conversions. See Lin et al. 2003 (STILT) or
Seibert & Frank 2004 for the standard recipes. Downstream code is responsible
for converting the raw accumulator to whichever physical sensitivity is needed.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Sequence

import numpy as np
import torch

from lpdm.local_frame import HorizontalFrame
from lpdm.runtime import DEVICE


class FootprintGridder:
    """Allocate and own the footprint tensor on the configured device.

    Output dimensions are `(n_releases, time_ago, z_bin, latitude, longitude)`.
    The leading dim was added in M5 stage 4 so a single batch can carry one
    footprint per release; for single-release runs `n_releases=1` and the
    leading axis is trivially size-1 (downstream code can squeeze it). The
    vertical bin layout is controlled by `z_edges_m`, a strictly-ascending
    sequence of bin edges in metres above ground level (so
    `z_edges_m=(0, 40, 1000, 5000)` defines three bins: surface 0-40 m,
    mixed-layer 40-1000 m, free-troposphere 1000-5000 m). The number of
    vertical bins is `len(z_edges_m) - 1`. Every axis is binned half-open,
    [lo, hi): layer k holds `z_edges_m[k] <= z < z_edges_m[k + 1]`, so a particle
    on the ground (z = 0) is in the first layer and one exactly at the top edge is
    outside the grid, as a particle at exactly `lon_max` or `lat_max` is. See the
    module docstring for the units convention used by `accumulate`.
    """

    # Hard cap on the dense in-memory footprint tensor. Stops misconfigured
    # runs (large n_releases × n_time_bins × spatial grid) from hitting a
    # cryptic CPU/CUDA OOM during allocation. Set by env var
    # `LPDM_FOOTPRINT_MAX_GIB` if you genuinely need a bigger allocation;
    # the right long-term fix is streaming per-batch Zarr writes.
    MAX_FOOTPRINT_GIB: float = 32.0

    def __init__(
        self,
        lon_bounds: tuple[float, float],
        lat_bounds: tuple[float, float],
        z_edges_m: Sequence[float],
        n_time_bins: int,
        n_y: int,
        n_x: int,
        *,
        n_releases: int = 1,
        device: torch.device | str = DEVICE,
        dtype: torch.dtype = torch.float32,
        frame: HorizontalFrame,
        n_subsets: int | None = None,
        subset_idx: torch.Tensor | None = None,
    ) -> None:
        """``n_subsets`` and ``subset_idx`` (task A7, both or neither): also sum each
        particle subset's contribution into ``subset_tensor``, shaped
        ``(n_releases, n_subsets, n_time_bins, n_z, n_y, n_x)``; ``subset_idx`` is
        the (N,) int64 subset of each row of the particle buffer that every
        ``accumulate`` call will pass (`lpdm.release_generator.subset_indices`).
        Each contribution goes into ``tensor`` exactly as without subsets and, with
        the same value, into its subset's slice, so the subsets sum to ``tensor``
        up to the order of the additions."""
        z_edges_arr = np.asarray(list(z_edges_m), dtype=float)
        if z_edges_arr.ndim != 1 or z_edges_arr.size < 2:
            raise ValueError("z_edges_m must be a 1D sequence with at least 2 values")
        if not np.all(np.diff(z_edges_arr) > 0):
            raise ValueError("z_edges_m must be strictly ascending")

        n_z_bins = int(z_edges_arr.size - 1)
        if min(n_time_bins, n_y, n_x, n_releases) <= 0 or n_z_bins <= 0:
            raise ValueError("All footprint dimensions must be > 0")

        if (n_subsets is None) != (subset_idx is None):
            raise ValueError("n_subsets and subset_idx must be given together")
        if n_subsets is not None and n_subsets < 1:
            raise ValueError(f"n_subsets must be >= 1, got {n_subsets}")

        self.device = torch.device(device)
        self.dtype = dtype

        # Pre-check tensor size against the cap (overridable via env) so a
        # misconfigured run fails with a clear message instead of OOM.
        bytes_per_element = torch.empty((), dtype=self.dtype).element_size()
        n_elements = int(n_releases) * int(n_time_bins) * n_z_bins * int(n_y) * int(n_x)
        requested_bytes = n_elements * bytes_per_element
        if n_subsets is not None:
            # The subset accumulator (task A7) is K more grids of the same size, and
            # the runtime makes a float32 copy of it on the device for the write
            # (review M4). The footprint's own float32 copy is not counted, as
            # before, so the cap is unchanged without subsets.
            requested_bytes += int(n_subsets) * n_elements * (bytes_per_element + 4)
        env_cap = os.environ.get("LPDM_FOOTPRINT_MAX_GIB")
        cap_gib = float(env_cap) if env_cap else self.MAX_FOOTPRINT_GIB
        cap_bytes = int(cap_gib * (1024**3))
        if requested_bytes > cap_bytes:
            raise MemoryError(
                "Footprint tensor would require "
                f"{requested_bytes / (1024**3):.2f} GiB "
                f"(shape (n_releases={n_releases}, n_time_bins={n_time_bins}, "
                f"n_z={n_z_bins}, n_y={n_y}, n_x={n_x}), {self.dtype}"
                + (
                    f", plus {n_subsets} subset grids of that shape and their float32 copy"
                    if n_subsets is not None
                    else ""
                )
                + "). "
                f"Cap is {cap_gib:.2f} GiB; raise it via LPDM_FOOTPRINT_MAX_GIB or "
                "reduce n_time_bins / spatial resolution / n_releases. Note: the "
                "FLEXPART comparison uses time-integrated footprints, so "
                "n_time_bins=1 is usually the right choice for that workflow. "
                "Streaming per-batch Zarr writes are an open M5 follow-up that "
                "will lift this constraint for multi-batch runs."
            )

        self.tensor = torch.zeros(
            (n_releases, n_time_bins, n_z_bins, n_y, n_x),
            device=self.device,
            dtype=self.dtype,
        )

        self.lon_min, self.lon_max = lon_bounds
        # Horizontal frame of the positions `accumulate` receives (task A4,
        # `lpdm.local_frame`); they are converted to degrees there.
        self.frame = frame
        self.lat_min, self.lat_max = lat_bounds
        # Edge tensor stays on the gridder device so torch.bucketize avoids host syncs.
        self.z_edges = torch.tensor(z_edges_arr, dtype=self.dtype, device=self.device)
        # Convenience scalars for downstream code wanting overall vertical extent.
        self.z_min = float(z_edges_arr[0])
        self.z_max = float(z_edges_arr[-1])
        self.n_releases = int(n_releases)
        self.n_t = n_time_bins
        self.n_z = n_z_bins
        self.n_y = n_y
        self.n_x = n_x

        # Particle-subset accumulator (task A7); None leaves `accumulate_pieces`
        # exactly as it was.
        self.n_subsets = int(n_subsets) if n_subsets is not None else None
        self.subset_tensor: torch.Tensor | None = None
        self.subset_idx: torch.Tensor | None = None
        if n_subsets is not None:
            if subset_idx.ndim != 1:
                raise ValueError("subset_idx must be a 1D tensor")
            self.subset_idx = subset_idx.to(device=self.device, dtype=torch.int64)
            self.subset_tensor = torch.zeros(
                (n_releases, self.n_subsets, n_time_bins, n_z_bins, n_y, n_x),
                device=self.device,
                dtype=self.dtype,
            )

    def accumulate(
        self,
        particles: torch.Tensor,
        active_mask: torch.Tensor,
        weights: torch.Tensor,
        t_idx: torch.Tensor,
        release_idx: torch.Tensor,
        dt_seconds: float | torch.Tensor,
        inv_density: torch.Tensor | None = None,
    ) -> None:
        """Accumulate weighted residence time into the 5D footprint grid.

        Each in-bounds active particle adds `weights[i] * dt_seconds` to the
        cell it currently occupies at its own per-particle time bin `t_idx[i]`
        within its own release slice `release_idx[i]`. Inactive particles are
        skipped; out-of-bounds particles (horizontal, vertical, time, OR
        release) are silently dropped. See module docstring for the units
        convention.

        M5 stage 4 added the per-particle `release_idx` argument and the
        leading `n_releases` dim. Single-release runs pass a release_idx
        tensor of all zeros into a gridder with `n_releases=1`, which is
        bit-equivalent to stage 3's 4D scatter.

        Args:
                particles: float tensor [N, 3] (x, y, alt), the horizontal position
                        in ``self.frame`` (lon, lat in degrees in the degrees frame).
                active_mask: bool tensor [N].
                weights: float tensor [N] of per-particle release weights.
                t_idx: int64 tensor [N] of per-particle time-bin indices in
                        [0, n_time_bins). Out-of-range values are filtered.
                release_idx: int64 tensor [N] of per-particle release indices
                        in [0, n_releases). Out-of-range values are filtered.
                dt_seconds: timestep length over which `weights` apply: one value, or
                        a float tensor [N] of per-particle seconds (the trapezoid's
                        age-bin pieces, `lpdm.main._age_bin_pieces`).
                inv_density: optional float tensor [N], 1 / (dry-air density) at
                        each particle (m3 kg-1), from `lpdm.air_density` (decision
                        0022). When given, each contribution is divided by the
                        density, and the footprint is in s m3 kg-1. None (density
                        weighting `none`) keeps plain residence seconds, with the
                        same arithmetic as before the option existed.
        """
        self.accumulate_pieces(
            particles=particles,
            active_mask=active_mask,
            weights=weights,
            release_idx=release_idx,
            pieces=((t_idx, dt_seconds),),
            inv_density=inv_density,
        )

    def accumulate_pieces(
        self,
        particles: torch.Tensor,
        active_mask: torch.Tensor,
        weights: torch.Tensor,
        release_idx: torch.Tensor,
        pieces: Iterable[tuple[torch.Tensor, float | torch.Tensor]],
        inv_density: torch.Tensor | None = None,
    ) -> None:
        """`accumulate` for several ``(t_idx, dt_seconds)`` pieces at the same positions.

        The spatial cell, the release index and the validity of each particle are
        computed once, and each piece adds only its time-ago index and scatters its
        own seconds: the same arithmetic per piece as `accumulate` called once per
        piece (the trapezoid's age-bin split, `lpdm.main._age_bin_pieces`).
        """
        # Fully vectorised, SYNC-FREE accumulation: operate on the WHOLE particle
        # buffer with no boolean indexing (particles[active_mask]) and no torch.any
        # -- those force device->host syncs that stall the GPU and block kernel
        # queuing (profile 2026-06-26). Invalid/inactive particles get zero weight
        # and a clamped (dummy) cell index, so they scatter 0 and the footprint is
        # identical to the old masked version (adding 0.0 is an exact no-op).
        # The gridder boundary of the position frame: degrees from here on.
        lon = self.frame.lon_from_x(particles[:, 0])
        lat = self.frame.lat_from_y(particles[:, 1])
        z_coord = particles[:, 2].contiguous()

        x_idx = torch.floor(
            (lon - self.lon_min) / max(1e-6, self.lon_max - self.lon_min) * self.n_x
        ).long()
        y_idx = torch.floor(
            (lat - self.lat_min) / max(1e-6, self.lat_max - self.lat_min) * self.n_y
        ).long()
        # Half-open layers [lo, hi), like the floor() above for lon/lat and the
        # time-ago bins: with right=True bucketize returns the smallest i with
        # z < edges[i], so z = edges[0] (the ground) is in layer 0, a height exactly
        # on an interior edge is in the layer above it, and z = edges[-1] is dropped.
        # (right=False gave (lo, hi], which dropped every deposit at z = 0.)
        z_idx = torch.bucketize(z_coord, self.z_edges, right=True) - 1

        valid_space = (
            active_mask
            & (release_idx >= 0)
            & (release_idx < self.n_releases)
            & (x_idx >= 0)
            & (x_idx < self.n_x)
            & (y_idx >= 0)
            & (y_idx < self.n_y)
            & (z_idx >= 0)
            & (z_idx < self.n_z)
        )

        # Clamp every index into range so the flat index is always valid; invalid
        # particles carry zero weight below, so the cell they land in is irrelevant.
        r_c = release_idx.clamp(0, self.n_releases - 1)
        z_c = z_idx.clamp(0, self.n_z - 1)
        y_c = y_idx.clamp(0, self.n_y - 1)
        x_c = x_idx.clamp(0, self.n_x - 1)

        stride_t = self.n_z * self.n_y * self.n_x
        stride_r = self.n_t * stride_t
        stride_z = self.n_y * self.n_x
        # Integer index arithmetic: adding the time stride per piece is exact.
        space_idx = r_c * stride_r + z_c * stride_z + y_c * self.n_x + x_c

        # A float64 grid (output_grid.accumulation_dtype) takes float32 inputs;
        # `.to` is a no-op when the dtypes already match, so a float32 grid is
        # unchanged.
        weights = weights.to(self.dtype)
        if inv_density is not None:
            inv_density = inv_density.to(self.dtype)
        flat_grid = self.tensor.view(-1)
        # Task A7: the same contribution also goes to its subset's slice of
        # `subset_tensor`, (release, subset, t, z, y, x), at the same (t, z, y, x).
        flat_subsets = None
        if self.subset_tensor is not None:
            if self.subset_idx.shape[0] != particles.shape[0]:
                raise ValueError(
                    f"subset_idx has {self.subset_idx.shape[0]} rows, the particles "
                    f"{particles.shape[0]}"
                )
            flat_subsets = self.subset_tensor.view(-1)
            s_c = self.subset_idx.clamp(0, self.n_subsets - 1)
            subset_space_idx = (
                (r_c * self.n_subsets + s_c) * stride_r + z_c * stride_z + y_c * self.n_x + x_c
            )
        for t_idx, dt_seconds in pieces:
            valid = valid_space & (t_idx >= 0) & (t_idx < self.n_t)
            flat_idx = space_idx + t_idx.clamp(0, self.n_t - 1) * stride_t
            if inv_density is None:
                w_eff = weights * valid.to(weights.dtype) * dt_seconds
            else:
                # `where`, not a multiply by `valid`: an inactive particle's density
                # may be meaningless, and 0 * inf would put a NaN in the grid.
                w_eff = torch.where(
                    valid, weights * dt_seconds * inv_density, torch.zeros_like(weights)
                )
            flat_grid.scatter_add_(0, flat_idx, w_eff)
            if flat_subsets is not None:
                flat_subsets.scatter_add_(
                    0, subset_space_idx + t_idx.clamp(0, self.n_t - 1) * stride_t, w_eff
                )
