# Copyright (C) 2025 ISIS Rutherford Appleton Laboratory UKRI
# SPDX - License - Identifier: GPL-3.0-or-later
"""
The 3D preview asset the IMAT reduction writes for the web viewer.

IMAT{run}_3d.nxs holds two resolutions of the reconstruction, an intensity histogram and the default
display window, so the browser uploads one blob into a GPU texture instead of decoding thousands of TIFFs.
It is quantised from the floats already in memory, so it agrees with the TIFFs the same pass wrote.

IMAT/reduce.py downloads this file at run time, which is why it has to stand alone: stdlib, numpy and h5py
only; no mantidimaging import, the stack being duck-typed on `.data` and `.pixel_size`; no relative imports,
no `__file__`, nothing that assumes this repository is on disk.

There is no isosurface in the format. Older assets on the mount still carry `entry/data/surface`, and
readers walk past it.
"""

from __future__ import annotations

import datetime
import os
from pathlib import Path

import h5py
import numpy as np

# The writer's own version, bumped when its behaviour changes. format_version below is what a reader has to
# match, and one layout can be written by more than one implementation of this file.
WRITER_VERSION = "1.0.0"

# The limits the preview is built under. They belong to the format rather than to a job, which is why they
# are here and not lines in the reduction script that a database rewrites.
MAX_VOXELS = 16_700_000
PREVIEW_MAX_DIM = 128
HISTOGRAM_BINS = 1024

VOLUME_ASSET_FORMAT_VERSION = 1
VOLUME_ASSET_GENERATOR = "autoreduction-scripts/IMAT/volume_asset.py"


def volume_strides(shape, max_voxels):
    """
    Pick the smallest integer per-axis factors that keep the preview under a voxel budget.

    Grows the factor on whichever output axis is currently longest, which keeps the preview
    roughly isotropic without assuming a run has any particular shape: the slice count follows
    the height of the cropped, rotated projections, so it changes between runs.

    :param shape: (nz, ny, nx) of the reconstruction.
    :param max_voxels: voxel budget for the stored preview.
    :return: tuple of per-axis integer factors
    """
    shape = tuple(int(v) for v in shape)
    budget = max(1, int(max_voxels))
    factors = [1, 1, 1]
    out = list(shape)
    while out[0] * out[1] * out[2] > budget:
        axis = out.index(max(out))
        factors[axis] += 1
        out[axis] = int(np.ceil(shape[axis] / factors[axis]))
    return tuple(factors)

def volume_block_mean(data, factors):
    """
    Downsample by integer factors using block averages.

    Block averaging rather than taking every Nth voxel: FBP reconstructions are noise dominated,
    and decimation aliases that noise into the preview instead of smoothing it away.

    :param data: float32 (nz, ny, nx)
    :param factors: per-axis integer factors, 1 keeps that axis as it is
    :return: float32 downsampled array
    """
    nz, ny, nx = (int(v) for v in data.shape)
    fz, fy, fx = (max(1, int(f)) for f in factors)
    tz, ty, tx = (nz // fz) * fz, (ny // fy) * fy, (nx // fx) * fx
    if min(tz, ty, tx) == 0:
        raise ValueError(f"volume {data.shape} is too small to downsample by {(fz, fy, fx)}")
    blocked = data[:tz, :ty, :tx].reshape(tz // fz, fz, ty // fy, fy, tx // fx, fx)
    return blocked.mean(axis=(1, 3, 5), dtype=np.float64).astype(np.float32)

def volume_background(sorted_values, vmin, vmax):
    """
    Find the surrounding medium as a tolerance-based pile-up rather than an exact value.

    Reconstructed slices are floats: the medium is nearly the same value everywhere (a live run
    had over half its voxels within 1% of the median) but never bit-identical, so searching for a
    mode on exact values finds nothing and the volume renders as an opaque block. The tolerance
    is a slice of the intensity range, which keeps this scale-free.

    :param sorted_values: 1D float array, already sorted
    :param vmin: smallest value in the volume
    :param vmax: largest value in the volume
    :return: (median value, fraction of voxels within the tolerance of it)
    """
    n = int(sorted_values.size)
    if n == 0:
        return 0.0, 0.0
    median = float(sorted_values[int(round(0.5 * (n - 1)))])
    tolerance = (vmax - vmin) * 0.01
    start = int(np.searchsorted(sorted_values, median - tolerance, side="left"))
    end = int(np.searchsorted(sorted_values, median + tolerance, side="right"))
    return median, (end - start) / n

def volume_intensity_stats(data, sample_limit=1_500_000):
    """
    Summarise the intensity distribution of a volume.

    Percentiles come from a strided sample (they are stable for a tomogram and this keeps the
    cost off large runs); min and max are exact because numpy can have them cheaply.

    :param data: float32 volume
    :param sample_limit: maximum number of voxels to sort for percentiles
    :return: dict of stats, including the detected background and its fraction
    """
    step = max(1, int(data.size) // int(sample_limit))
    sample = np.sort(np.ravel(data)[::step])
    vmin, vmax = float(data.min()), float(data.max())
    median, fraction = volume_background(sample, vmin, vmax)
    return {
        "min": vmin,
        "max": vmax,
        "p01": float(np.quantile(sample, 0.01)),
        "p50": float(np.quantile(sample, 0.50)),
        "p99": float(np.quantile(sample, 0.99)),
        "sample_count": int(sample.size),
        "background": median,
        "background_fraction": float(fraction),
    }

def volume_auto_window(stats):
    """
    Choose the default display window, inverting the volume when the medium is the bright end.

    Ported from the prototype's autoWindow, which was validated against two live IMAT runs whose
    distributions disagree: one put most voxels in two bins at the top of the range and had to be
    read inverted or it showed as an opaque box, the other is a plain bell curve and must not be
    inverted. All three conditions matter - pile-up height alone would also match a volume that
    is simply bright everywhere, and the tight band is what says it is a repeated medium.

    :param stats: the dict from volume_intensity_stats
    :return: dict with low, high, invert and background (None when no medium was detected)
    """
    vmin, vmax = stats["min"], stats["max"]
    rng = vmax - vmin
    # A share of the data, not a number of units - see the tolerance in `volume_background`. The 1e-6 keeps a
    # zero-spread volume on a window of non-zero width, which the shader divides by.
    floor = max(0.01 * rng, 1e-6)
    # Percentiles, not the range: these volumes have voxels at both dtype extremes (outside the field of
    # view is zero, and a handful of pixels saturate), so a window anchored to min/max spends its
    # contrast on values that are not the sample.
    low = stats["p01"]
    high = max(stats["p99"], low + floor)
    window = {"low": low, "high": max(high, low + floor), "invert": False, "background": None}

    background = stats["background"]
    fraction = stats["background_fraction"]
    crowded_bright_end = (
        rng > 0
        and fraction >= 0.15
        and background >= vmin + 0.6 * rng
        and background > vmin
        and vmax - background <= 0.35 * (background - vmin)
    )
    if crowded_bright_end:
        return {
            "low": max(vmin, min(low, background - floor)),
            "high": background,
            "invert": True,
            "background": background,
        }
    # The window should run from the medium's edge to the far side of the sample, not across the medium.
    # Pile-up height is the only position-free test for that, and deliberately stricter than the bright-end
    # rule: a bell curve puts a few per cent of its mass near its median, so a quarter is a plateau.
    # Anything less peaky keeps the percentile window - cutting a fifth of the sample out of the view is
    # the worse mistake.
    crowded_dark_end = (
        fraction >= 0.25
        and background > stats["p01"]
        and background < high
    )
    if crowded_dark_end:
        window["low"] = background
        window["background"] = background
    return window

def write_volume_asset(stack, out_dir, run_number, recon_params=None, provenance=None, *,
                       max_voxels=MAX_VOXELS, preview_max_dim=PREVIEW_MAX_DIM,
                       histogram_bins=HISTOGRAM_BINS, name=None, software_version=None, writer_ref=None):
    """
    Write the browser-loadable 3D preview for a reconstruction.

    Write IMAT{run}_3d.nxs beside the reconstructed slices.

    The file is NeXus-shaped HDF5 because the plotting service already serves HDF5 and already gates it
    per experiment. Both levels are stored axis order (slice, y, x) with x fastest - the order a 3D
    texture is uploaded in - so the bytes the browser fetches need no rearranging, and slice i matches
    `image_{i:06d}.tif`.

    :param stack: an ImageStack, or the raw float array; only `.data` and `.pixel_size` are read
    :param name: file name override, for tests
    :return: the Path written
    """

    data = np.asarray(getattr(stack, "data", stack))
    if data.ndim != 3:
        raise ValueError(f"expected a 3D reconstruction, got shape {data.shape}")
    nz, ny, nx = (int(v) for v in data.shape)
    if min(nz, ny, nx) < 2:
        raise ValueError(f"volume of shape {data.shape} has no usable third dimension")

    # A copy: ImageStack data is backed by shared memory that is freed with the stack, and the
    # NaN scrub below must not reach into the reduction's own array.
    arr = data.astype(np.float32, copy=True)
    finite = np.isfinite(arr)
    if not finite.all():
        lo = float(arr[finite].min()) if finite.any() else 0.0
        hi = float(arr[finite].max()) if finite.any() else 1.0
        np.nan_to_num(arr, copy=False, nan=lo, posinf=hi, neginf=lo)

    stats = volume_intensity_stats(arr)
    window = volume_auto_window(stats)
    vmin, vmax = stats["min"], stats["max"]
    if not vmax > vmin:
        raise ValueError(f"reconstruction of shape {data.shape} is constant ({vmin}); nothing to preview")

    factors = volume_strides((nz, ny, nx), max_voxels)
    lod1 = volume_block_mean(arr, factors) if any(f > 1 for f in factors) else arr
    preview_factors = tuple(
        max(1, int(np.ceil(dim / (preview_max_dim)))) for dim in lod1.shape
    )
    lod0 = volume_block_mean(lod1, preview_factors) if any(f > 1 for f in preview_factors) else lod1

    # Both levels share one quantisation, and it is the map Mantid Imaging itself uses for int16 slices -
    # `np.interp(data, [nanmin, nanmax], [0, 65535])` in core/io/saver.py - so the asset and the TIFFs
    # describe the same numbers. It differs in one place: astype truncates where np.rint rounds, so a voxel
    # can differ from its own TIFF by a step, which is why the verifier allows 2 stored units rather than 0.
    # MI's image.json slope is not the inverse of this map unless min is near zero, and IMAT recons are
    # transmission-like, so the asset carries its own scale_offset and scale_factor instead of reading it.
    offset = vmin
    scale = (vmax - vmin) / 65535.0

    def quantise(values):
        return np.clip(np.rint((values - offset) / scale), 0, 65535).astype(np.uint16)

    counts, edges = np.histogram(lod1, bins=int(histogram_bins),
                                 range=(vmin, vmax))

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    filename = name or f"IMAT{int(run_number):08d}_3d.nxs"
    final_path = out_dir / filename
    temp_path = out_dir / f"{filename}.tmp"

    with h5py.File(temp_path, "w") as handle:
        handle.attrs["file_name"] = filename
        handle.attrs["format"] = "IMAT-volume-preview"
        handle.attrs["format_version"] = VOLUME_ASSET_FORMAT_VERSION

        entry = handle.create_group("entry")
        entry.attrs["NX_class"] = "NXentry"
        entry.attrs["default"] = "data"
        group = entry.create_group("data")
        group.attrs["NX_class"] = "NXdata"

        def add_volume(dataset_name, values, factors_used, source_shape):
            dataset = group.create_dataset(dataset_name, data=quantise(values),
                                           compression="gzip", compression_opts=4, shuffle=True)
            dataset.attrs["downsample"] = np.array(factors_used, dtype=np.uint32)
            dataset.attrs["source_shape"] = np.array(source_shape, dtype=np.uint32)
            dataset.attrs["scale_offset"] = np.float32(offset)
            dataset.attrs["scale_factor"] = np.float32(scale)
            return dataset

        full = add_volume("tomography", lod1, factors, (nz, ny, nx))
        full.attrs["signal"] = 1
        add_volume("tomography_preview", lod0,
                   tuple(int(a) * int(b) for a, b in zip(factors, preview_factors)), (nz, ny, nx))

        for key, value in (("window_low", window["low"]), ("window_high", window["high"]),
                           ("background", stats["background"]), ("min", vmin), ("max", vmax),
                           ("p01", stats["p01"]), ("p50", stats["p50"]), ("p99", stats["p99"])):
            full.attrs[key] = np.float32(value)
        # int8 rather than a bool: h5py would otherwise write an HDF5 enum for True/False.
        full.attrs["invert_density"] = np.int8(1 if window["invert"] else 0)
        full.attrs["background_fraction"] = np.float32(stats["background_fraction"])
        full.attrs["histogram_bins"] = np.uint32(counts.size)

        pixel_size = float(getattr(stack, "pixel_size", 0.0) or 0.0)
        # The reconstruction is configured with pixel_size 0.0 and Mantid Imaging records no
        # units, so the viewer keeps a Z-scale control instead of trusting a made-up scale.
        full.attrs["voxel_size"] = np.array([pixel_size or 1.0] * 3, dtype=np.float32)
        full.attrs["voxel_size_units"] = "unknown"
        full.attrs["pixel_size"] = np.float32(pixel_size)

        histogram = entry.create_group("histogram")
        histogram.create_dataset("edges", data=np.asarray(edges, dtype=np.float32))
        histogram.create_dataset("counts", data=np.asarray(counts, dtype=np.uint32))
        histogram.attrs["of"] = "/entry/data/tomography"
        histogram.attrs["units"] = "volume units"

        source = entry.create_group("provenance")
        source.attrs["reconstructed"] = np.int8(1)
        source.attrs["instrument"] = "IMAT"
        source.attrs["run_number"] = np.uint32(int(run_number))
        source.attrs["source_slices"] = np.uint32(nz)
        source.attrs["generator"] = VOLUME_ASSET_GENERATOR
        source.attrs["generator_version"] = np.uint32(VOLUME_ASSET_FORMAT_VERSION)
        source.attrs["generated_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
        if software_version:
            source.attrs["software"] = f"Mantid Imaging {software_version}"
        else:
            source.attrs["software"] = "Mantid Imaging (version unavailable)"
        source.attrs["writer_version"] = WRITER_VERSION
        if writer_ref:
            # Which commit of this file produced the asset. The module cannot know its own pin - there
            # is no repository in the pod - so the fetcher, which chose it, says.
            source.attrs["writer_ref"] = str(writer_ref)
        for key in ("algorithm", "filter_name", "cor", "tilt", "pixel_size"):
            if isinstance(recon_params, dict) and key in recon_params:
                try:
                    source.attrs[f"recon_{key}"] = recon_params[key]
                except TypeError:
                    source.attrs[f"recon_{key}"] = str(recon_params[key])
        for key, value in (provenance or {}).items():
            source.attrs[str(key)] = str(value)

        handle.flush()

    # Atomic, so a job killed mid-write cannot leave a half file that the viewer would open.
    os.replace(temp_path, final_path)
    return final_path
