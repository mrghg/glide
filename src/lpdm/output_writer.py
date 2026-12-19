"""Output serialization utilities for LPDM runs.

Supports both local filesystem paths and cloud paths (for example gs://)
through fsspec.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from io import BytesIO
from pathlib import Path
from typing import Any

import fsspec
import numpy as np
import pandas as pd
import torch
import xarray as xr


def _coord_dims(coord_value: Any) -> tuple[str, ...]:
    if isinstance(coord_value, tuple):
        coord_dims = coord_value[0]
        if isinstance(coord_dims, str):
            return (coord_dims,)
        return tuple(coord_dims)
    return ()


def _is_remote_path(path: str) -> bool:
    return "://" in path


def footprint_encoding(
    keep_mantissa_bits: int | None, zstd_level: int | None
) -> dict[str, dict[str, Any]] | None:
    """Zarr encoding for the footprint variable (task B2), or None for the default.

    Bit-rounding (a lossy filter) keeps ``keep_mantissa_bits`` of float32's 23
    mantissa bits, so trailing bits become zero and compress well; zstd is the
    compressor. Both are recorded in the array's own codec metadata.
    """

    if keep_mantissa_bits is None and zstd_level is None:
        return None
    from zarr.codecs import ZstdCodec

    enc: dict[str, Any] = {}
    if keep_mantissa_bits is not None:
        from zarr.codecs.numcodecs import BitRound

        enc["filters"] = [BitRound(keepbits=int(keep_mantissa_bits))]
    enc["compressors"] = [ZstdCodec(level=int(zstd_level) if zstd_level is not None else 3)]
    return {"footprint": enc}


# Particle-subset footprints (task A7): the subset axis follows the release axis.
FOOTPRINT_SUBSET_DIMS: tuple[str, ...] = (
    "release",
    "subset",
    "time_ago",
    "z_bin",
    "latitude",
    "longitude",
)

# How `footprint_subset` is normalised, recorded on the variable.
FOOTPRINT_SUBSET_NORMALISATION = (
    "footprint_subset[r, k] is the contribution of subset k's particles with their "
    "ordinary weights (1/n_r), so the subsets sum to footprint[r] up to the rounding "
    "of each stored value: float32 (2^-24 relative), or, when the store is "
    "bit-rounded to b mantissa bits (footprint_keep_mantissa_bits), 2^-(b+1) "
    "relative, each subset rounded on its own; subset k alone estimates footprint[r] as "
    "(n_r / subset_n_particles[r, k]) * footprint_subset[r, k]. Particle j of a release "
    "(generation order) is in subset j mod K (task A7; lpdm.subset_noise)."
)


def _ensure_parent_dir(path: str) -> None:
    """Create local parent directories when writing local files."""

    if _is_remote_path(path):
        return
    Path(path).parent.mkdir(parents=True, exist_ok=True)


def _write_bytes(path: str, payload: bytes) -> None:
    """Write bytes to local or remote path."""

    _ensure_parent_dir(path)
    with fsspec.open(path, "wb") as f:
        f.write(payload)


class OutputWriter:
    """Persist LPDM outputs to local or cloud storage."""

    def write_particles_parquet(
        self,
        path: str,
        particles: torch.Tensor,
        *,
        release_idx: torch.Tensor | None = None,
    ) -> None:
        """Write particle tensor shaped (N, 4) to Parquet.

        Expected column order is ``[lon, lat, alt, weight]``. When ``release_idx``
        is provided (M5 stage 5+ multi-release runs), it is added as a fifth
        ``release_idx`` int64 column aligned with the leading dimension; consumers
        group endpoint particles by release via this column. Single-release runs
        omit the argument and the column.
        """

        arr = particles.detach().to(device="cpu").numpy()
        if arr.ndim != 2 or arr.shape[1] != 4:
            raise ValueError("particles must have shape (N, 4)")

        df = pd.DataFrame(arr, columns=["lon", "lat", "alt", "weight"])
        if release_idx is not None:
            ridx = release_idx.detach().to(device="cpu").numpy().astype(np.int64)
            if ridx.shape != (arr.shape[0],):
                raise ValueError(
                    f"release_idx shape {ridx.shape} does not match particles ({arr.shape[0]},)"
                )
            df["release_idx"] = ridx

        buf = BytesIO()
        df.to_parquet(buf, index=False)
        _write_bytes(path, buf.getvalue())

    def write_trajectory_parquet(
        self,
        path: str,
        step_seconds: int,
        rows: list[Mapping[str, Any]],
    ) -> None:
        """Write trajectory diagnostics rows to Parquet."""

        df = pd.DataFrame(rows)
        if "step" in df.columns and "elapsed_seconds" not in df.columns:
            df["elapsed_seconds"] = df["step"].astype(np.int64) * int(step_seconds)

        buf = BytesIO()
        df.to_parquet(buf, index=False)
        _write_bytes(path, buf.getvalue())

    def write_metadata_json(self, path: str, payload: Mapping[str, Any]) -> None:
        """Write run metadata JSON."""

        encoded = json.dumps(payload, indent=2, sort_keys=True).encode("utf-8")
        _write_bytes(path, encoded)

    # Leading axis is `release` (one entry per ConcreteRelease). It carries `release_time`,
    # `release_lon/lat`, `release_height_magl`, and (multi-site) `site` as coordinates — so a
    # single timestamp can appear under several sites (multi-site) or every release can be a
    # distinct location+time (satellite). Recover a site×time cube downstream by
    # `set_index(release=["site","release_time"]).unstack("release")`.
    FOOTPRINT_DIMS: tuple[str, str, str, str, str] = (
        "release",
        "time_ago",
        "z_bin",
        "latitude",
        "longitude",
    )

    @staticmethod
    def _split_footprint_coords(
        coords: Mapping[str, Any] | None,
        dims: tuple[str, ...],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Partition coords into those that live on the footprint dims vs auxiliary
        coords on their own dims (e.g. latitude_edge/longitude_edge)."""

        array_coords: dict[str, Any] = {}
        dataset_coords: dict[str, Any] = {}
        for coord_name, coord_value in (coords or {}).items():
            coord_dims = _coord_dims(coord_value)
            if all(dim in dims for dim in coord_dims):
                array_coords[coord_name] = coord_value
            else:
                dataset_coords[coord_name] = coord_value
        return array_coords, dataset_coords

    def write_footprint_zarr(
        self,
        path: str,
        footprint: torch.Tensor,
        *,
        dims: tuple[str, str, str, str, str] = FOOTPRINT_DIMS,
        coords: Mapping[str, Any] | None = None,
        attrs: Mapping[str, Any] | None = None,
    ) -> None:
        """Write a complete 5D footprint tensor (R, T, Z, Y, X) to a Zarr store.

        Single-shot write: the whole tensor must already be in memory. Multi-release
        runs that don't want to hold the full schedule's footprint in RAM use the
        streaming pair `create_footprint_store` + `write_footprint_region` instead.

        The leading ``release_time`` axis was added in M5 stage 4 so multi-release
        batches can share a single output file. Single-release runs have a size-1
        leading axis; downstream tools squeeze or select it.
        """

        arr = footprint.detach().to(device="cpu").numpy()
        if arr.ndim != 5:
            raise ValueError("footprint must have shape (R, T, Z, Y, X)")

        array_coords, dataset_coords = self._split_footprint_coords(coords, dims)

        da = xr.DataArray(arr, dims=dims, coords=array_coords, name="footprint")
        ds = da.to_dataset()
        if dataset_coords:
            ds = ds.assign_coords(dataset_coords)
        if attrs:
            ds.attrs.update(dict(attrs))

        if not _is_remote_path(path):
            Path(path).mkdir(parents=True, exist_ok=True)

        ds.to_zarr(store=path, mode="w")

    def create_footprint_store(
        self,
        path: str,
        *,
        shape: tuple[int, int, int, int, int],
        dims: tuple[str, str, str, str, str] = FOOTPRINT_DIMS,
        coords: Mapping[str, Any] | None = None,
        attrs: Mapping[str, Any] | None = None,
        keep_mantissa_bits: int | None = None,
        zstd_level: int | None = None,
        subset_n_particles: np.ndarray | None = None,
    ) -> None:
        """Create an empty 5D footprint Zarr store sized for the whole schedule.

        Writes coordinate arrays, attrs, and array metadata, but **not** the
        footprint data: the data variable is a lazy dask array of zeros written
        with ``compute=False``, so the full ``(R, T, Z, Y, X)`` tensor is never
        materialised in memory. Fill it incrementally with
        :meth:`write_footprint_region`. Chunked one release per chunk so each
        region write touches a disjoint set of chunks.

        ``subset_n_particles`` (task A7), an (R, K) int array of the particles in
        each subset of each release, adds the variable ``footprint_subset``
        (``FOOTPRINT_SUBSET_DIMS``, one (release, subset) per chunk, the same
        encoding and attributes as ``footprint``) and the coordinates ``subset``
        and ``subset_n_particles``. None (default) creates the store exactly as
        before.
        """

        import dask.array as da_mod

        if len(shape) != 5:
            raise ValueError("footprint store shape must be (R, T, Z, Y, X)")

        array_coords, dataset_coords = self._split_footprint_coords(coords, dims)
        footprint = da_mod.zeros(shape, chunks=(1,) + tuple(shape[1:]), dtype="float32")
        ds = xr.DataArray(footprint, dims=dims, coords=array_coords, name="footprint").to_dataset()
        if dataset_coords:
            ds = ds.assign_coords(dataset_coords)
        if attrs:
            ds.attrs.update(dict(attrs))
            # Also on the variable, so `ds["footprint"]` (and selections of it)
            # carry the weighting and units (decision 0022).
            ds["footprint"].attrs.update(dict(attrs))

        encoding = footprint_encoding(keep_mantissa_bits, zstd_level)
        if subset_n_particles is not None:
            counts = np.asarray(subset_n_particles, dtype=np.int64)
            if counts.ndim != 2 or counts.shape[0] != shape[0]:
                raise ValueError(
                    f"subset_n_particles must be (R={shape[0]}, K); got {counts.shape}"
                )
            n_subsets = counts.shape[1]
            subset_shape = (shape[0], n_subsets, *shape[1:])
            subset_data = da_mod.zeros(
                subset_shape, chunks=(1, 1) + tuple(shape[1:]), dtype="float32"
            )
            ds["footprint_subset"] = (FOOTPRINT_SUBSET_DIMS, subset_data)
            ds = ds.assign_coords(
                subset=("subset", np.arange(n_subsets, dtype=np.int64)),
                subset_n_particles=(("release", "subset"), counts),
            )
            ds["footprint_subset"].attrs.update(dict(attrs or {}))
            ds["footprint_subset"].attrs["subset_normalisation"] = FOOTPRINT_SUBSET_NORMALISATION
            if encoding is not None:
                encoding["footprint_subset"] = dict(encoding["footprint"])

        if not _is_remote_path(path):
            Path(path).mkdir(parents=True, exist_ok=True)

        ds.to_zarr(
            store=path,
            mode="w",
            compute=False,
            encoding=encoding,
        )

    def write_footprint_region(
        self,
        path: str,
        footprint: torch.Tensor,
        *,
        release_start: int,
        release_stop: int,
        dims: tuple[str, str, str, str, str] = FOOTPRINT_DIMS,
        footprint_subset: torch.Tensor | None = None,
    ) -> None:
        """Write one contiguous block of releases into an existing footprint store.

        ``footprint`` is shaped ``(release_stop - release_start, T, Z, Y, X)`` and
        lands in ``release[release_start:release_stop]`` of the store created
        by :meth:`create_footprint_store`. Only the data variable is written (no
        coords), so the call is a pure region update. ``footprint_subset`` (task
        A7), shaped ``(release_stop - release_start, K, T, Z, Y, X)``, is written
        to the same releases of ``footprint_subset`` in the same call.
        """

        arr = footprint.detach().to(device="cpu").numpy()
        if arr.ndim != 5:
            raise ValueError("footprint must have shape (R, T, Z, Y, X)")
        expected = release_stop - release_start
        if arr.shape[0] != expected:
            raise ValueError(
                f"footprint leading dim {arr.shape[0]} != region size {expected} "
                f"(release_start={release_start}, release_stop={release_stop})"
            )

        ds = xr.Dataset({"footprint": (dims, arr)})
        if footprint_subset is not None:
            sub = footprint_subset.detach().to(device="cpu").numpy()
            if sub.ndim != 6 or sub.shape[0] != expected or sub.shape[2:] != arr.shape[1:]:
                raise ValueError(
                    f"footprint_subset shape {sub.shape} does not match the footprint "
                    f"{arr.shape} as (R, K, T, Z, Y, X)"
                )
            ds["footprint_subset"] = (FOOTPRINT_SUBSET_DIMS, sub)
        ds.to_zarr(store=path, region={dims[0]: slice(release_start, release_stop)})
