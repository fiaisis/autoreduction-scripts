# Copyright (C) 2025 ISIS Rutherford Appleton Laboratory UKRI
# SPDX - License - Identifier: GPL-3.0-or-later
from __future__ import annotations
from pathlib import Path

# Stop multiprocessing warning from posting prints during tear down.
import os
import sys
import tempfile
os.environ["PYTHONWARNINGS"] = "ignore::UserWarning:multiprocessing.resource_tracker"

# Variables that need setting for nGEM and IMAT Recon
ngem = False
recon = True
output = ""
output_path = "/output"
runno = 112345
dataset_path = Path("/home/ubuntu/large")
ngem_path = "/ngem/nGEM-INES/DATA/IMAT_2026_01/IMAT00039031"

# Write the 3D preview asset for the web viewer, for reconstruction runs.
volume_asset = True

# Ref of IMAT/volume_asset.py to fetch. Update to this commit's SHA in a small PR once this one merges.
volume_asset_ref = "ffc0794d9c050c898d9169355b579f661f8f6a2c"

# The writer is fetched because FIA gives the pod one file of script, so a second file here cannot be
# imported. Every failure below warns and skips the preview; it never fails a reduction.

VOLUME_ASSET_URL = "https://raw.githubusercontent.com/fiaisis/autoreduction-scripts/{ref}/IMAT/volume_asset.py"
VOLUME_ASSET_FETCH_ATTEMPTS = 2
VOLUME_ASSET_FETCH_TIMEOUT_SECONDS = 10

_volume_asset_module = None
_volume_asset_attempted = False


def volume_asset_module_path():
    """
    Scratch path for the fetched writer: /tmp, off the mounts, and the same path every job so a
    traceback from any run points at a file somebody can find.
    """
    return Path(tempfile.gettempdir()) / "imat_volume_asset" / str(volume_asset_ref) / "volume_asset.py"


def _download_volume_asset_source(url):
    """The writer's source, or None once the attempts are used up. Never raises."""
    try:
        import requests
    except Exception as exc:
        print(f"WARNING: 3D preview skipped, no requests to fetch the writer with: {type(exc).__name__}: {exc}")
        return None

    for attempt in range(1, VOLUME_ASSET_FETCH_ATTEMPTS + 1):
        try:
            response = requests.get(url, timeout=VOLUME_ASSET_FETCH_TIMEOUT_SECONDS)
            if not response.ok:
                raise RuntimeError(f"HTTP {response.status_code}")
            return response.text
        except Exception as exc:
            print(
                f"WARNING: 3D preview writer fetch attempt {attempt} of {VOLUME_ASSET_FETCH_ATTEMPTS} failed: "
                f"{url} ({type(exc).__name__}: {exc})"
            )
    return None


def fetch_volume_asset_module():
    """
    Download and load the writer, or return None with the reason printed. Never raises.

    Loaded from its path, not imported by name: a module called `volume_asset` would shadow the
    `volume_asset` flag and switch the preview permanently on.
    """
    global _volume_asset_module, _volume_asset_attempted
    if _volume_asset_attempted:
        return _volume_asset_module
    _volume_asset_attempted = True

    url = VOLUME_ASSET_URL.format(ref=volume_asset_ref)
    source = _download_volume_asset_source(url)
    if source is None:
        return None
    if "def write_volume_asset" not in source:
        print(f"WARNING: 3D preview skipped, {url} does not provide write_volume_asset")
        return None

    target = volume_asset_module_path()
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(source)
        import importlib.util

        spec = importlib.util.spec_from_file_location("imat_volume_asset_writer", target)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    except Exception as exc:
        # This is also where a download cut off mid-statement lands: a truncated body fails to compile here.
        print(f"WARNING: 3D preview skipped, the fetched writer could not be loaded: {type(exc).__name__}: {exc}")
        return None

    _volume_asset_module = module
    print(f"3D preview writer loaded from {url}")
    return module


if ngem:
    #######################################################
    # IMAT nGEM detector processing
    #######################################################
    from mantid.simpleapi import LoadNGEM, Rebin, MoveInstrumentComponent, SaveNexus
    import numpy as np
    import os
    import shutil

    print("Loading folder: %s", ngem_path)

    start_tof = 20000  # start of the ToF range
    end_tof = 85000  # end of the ToF range
    bin_width = 10  # TOF bin width in us
    L = 56.4  # moderator to detector distance

    def get_file_list(folder="", max_files=None):
        tmp_list = list(Path(folder).glob("*/*.edb"))
        if max_files is not None:
            tmp_list = tmp_list[:max_files]
        file_list = ""
        for ii in tmp_list:
            file_list += f"{ii}, "
        return file_list[:-2]

    # auto filename
    filename = Path(ngem_path).name + "_rpt" + ".nxs"
    print("Saving:", filename)

    file_list = get_file_list(ngem_path)
    # Rebin as we load for speed
    ws = LoadNGEM(Filename=file_list, BinWidth=bin_width, MinToF=start_tof, MaxToF=end_tof, PreserveEvents=False)

    pos = ws.getInstrument().getComponentByName('source').getPos()
    MoveInstrumentComponent(ws, 'source', X=0, Y=0, Z=-(pos[2] + L))
    saved_file = os.path.join(output, filename)
    SaveNexus(InputWorkspace="ws", Filename=saved_file)

    # Also copy the saved file to /output so the reduced data is available on the output mount.
    # /output is expected to already exist (mounted by the runner), so this raises if it doesn't.
    copied_file = shutil.copy2(saved_file, os.path.join(output_path, filename))
    print("Copied to:", copied_file)

    output = filename


elif recon:
    #######################################################
    # IMAT Reconstruction
    #######################################################
    import cv2
    import os
    from pathlib import Path
    from typing import Any

    import numpy as np

    from mantidimaging import __version__
    from mantidimaging.core.data import ImageStack
    from mantidimaging.core.data.dataset import Dataset

    from mantidimaging.core.io.loader import loader
    from mantidimaging.core.io.loader.loader import create_loading_parameters_for_file_path, ImageParameters
    from mantidimaging.core.operations.loader import load_filter_packages
    from mantidimaging.core.reconstruct import get_reconstructor_for
    from mantidimaging.core.rotation import CorTiltDataModel
    from mantidimaging.core.utility.data_containers import ReconstructionParameters, ScalarCoR, Degrees, FILE_TYPES
    from mantidimaging.core.io.saver import image_save
    from mantidimaging.core.rotation.polyfit_correlation import find_center

    FILTERS = {f.__name__: f for f in load_filter_packages()}
    RECON_DEFAULT_SETTINGS = {'algorithm': 'FBP_CUDA', 'filter_name': 'ram-lak', 'cor': 1, 'tilt': 0,
                              'max_projection_angle': 360}
    DEBUG = False
    DEBUG_DIR = Path("/output/debug")

    # Set the output dir
    output_dir = Path(f"/output/run-{runno}")
    if not output_dir.exists():
        output_dir.mkdir()


    def version() -> str:
        return __version__


    def load_dataset(file_path: Path) -> Dataset:
        parameters = create_loading_parameters_for_file_path(file_path)

        # Based on MainWindowModel.do_load_dataset()
        def load(im_param: ImageParameters) -> ImageStack:
            return loader.load_stack_from_image_params(im_param, None, dtype=parameters.dtype)

        sample = load(parameters.image_stacks[FILE_TYPES.SAMPLE])
        sample.set_geometry()
        ds = Dataset(sample=sample)
        sample._is_sinograms = parameters.sinograms
        sample.pixel_size = parameters.pixel_size

        for file_type in [
            FILE_TYPES.FLAT_BEFORE,
            FILE_TYPES.FLAT_AFTER,
            FILE_TYPES.DARK_BEFORE,
            FILE_TYPES.DARK_AFTER,
            FILE_TYPES.PROJ_180,
        ]:
            if im_param := parameters.image_stacks.get(file_type):
                image_stack = load(im_param)
                ds.set_stack(file_type, image_stack)

        return ds


    def show_dataset(ds: Dataset):
        print(f"Dataset: {ds}")
        for stack in ds.all:
            print(f"  name: {stack.name} id: {stack.id}: {stack.data.shape}")


    def run_operation(dataset: Dataset, op_name: str, params: dict[str, Any]):
        op_class = FILTERS[op_name]
        op_func = op_class.filter_func
        apply_to_dataset = True

        print(f"Running operation: {op_name} with params: {params}")

        match op_name:
            case 'FlatFieldFilter':
                params = setup_flat_field(dataset, params)
                apply_to_dataset = False

        op_func(dataset.sample, **params)
        if apply_to_dataset:
            for stack in [dataset.flat_before, dataset.flat_after, dataset.dark_before, dataset.dark_after,
                          dataset.proj180deg]:
                if stack:
                    op_func(stack, **params)

        if op_name == 'FlatFieldFilter':
            if dataset.proj180deg:
                print("Applying FlatField to 180 degree projection")
                op_func(dataset.proj180deg, **params)

        if DEBUG:
            # Create debug directory if it doesn't exist
            DEBUG_DIR.mkdir(parents=True, exist_ok=True)

            # Get the first image from the sample stack
            first_img = dataset.sample.data[0]

            # Convert to uint8 for visualization
            img_normalized = ((first_img - first_img.min()) * (255 / (first_img.max() - first_img.min()))).astype(np.uint8)

            # Create RGB visualization
            viz_img = cv2.cvtColor(img_normalized, cv2.COLOR_GRAY2RGB)

            # Add text showing which operation was performed
            cv2.putText(viz_img, f"{op_name}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

            # Add parameters as text
            param_text = str(params)
            # Truncate if too long
            if len(param_text) > 100:
                param_text = param_text[:97] + "..."
            cv2.putText(viz_img, param_text, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)

            # Save visualization
            cv2.imwrite(str(DEBUG_DIR / f"Image_{op_name}.png"), viz_img)


    def setup_flat_field(dataset: Dataset, params: dict[str, Any]) -> dict[str, Any]:
        params = dict(params)
        if dataset.flat_before:
            params['flat_before'] = dataset.flat_before
        if dataset.dark_before:
            params['dark_before'] = dataset.dark_before
        if dataset.flat_after:
            params['flat_after'] = dataset.flat_after
        if dataset.dark_after:
            params['dark_after'] = dataset.dark_after
        return params


    def run_recon(image_stack, settings=None):
        if settings is None:
            settings = {}
        settings = RECON_DEFAULT_SETTINGS | settings

        print(f"Running reconstruction with settings: {settings}")

        do_clip = settings.pop('clip', False)

        reconstructor = get_reconstructor_for(settings['algorithm'])

        settings['cor'] = ScalarCoR(settings['cor'])
        settings['tilt'] = Degrees(settings['tilt'])

        params = ReconstructionParameters(**settings)

        cor_tilt = CorTiltDataModel()
        cor_tilt.set_precalculated(params.cor, params.tilt)

        cor_list = cor_tilt.get_all_cors_from_regression(image_stack.height)

        recon = reconstructor.full(image_stack, cor_list, params, progress=None)

        if do_clip:
            np.clip(recon.data, a_min=0, a_max=None, out=recon.data)

        if DEBUG:
            # Create debug directory if it doesn't exist
            DEBUG_DIR.mkdir(parents=True, exist_ok=True)

            # Get the middle slice of the reconstruction
            middle_slice = recon.data[recon.data.shape[0] // 2]

            # Convert to uint8 for visualization
            img_normalized = (
                        (middle_slice - middle_slice.min()) * (255 / (middle_slice.max() - middle_slice.min()))).astype(
                np.uint8)

            # Create RGB visualization
            viz_img = cv2.cvtColor(img_normalized, cv2.COLOR_GRAY2RGB)

            # Add text showing reconstruction parameters
            cv2.putText(viz_img, f"Algorithm: {settings['algorithm']}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255),
                        2)

            # Add more detailed parameters
            param_lines = [
                f"COR: {settings['cor'].value:.1f}",
                f"Tilt: {settings['tilt'].value:.2f}°",
                f"Filter: {settings['filter_name']}"
            ]

            for i, line in enumerate(param_lines):
                y_pos = 60 + (i * 25)
                cv2.putText(viz_img, line, (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)

            # Save visualization
            cv2.imwrite(str(DEBUG_DIR / f"reconstruction_{settings['algorithm']}.png"), viz_img)

        return recon


    def save_stack(image_stack: ImageStack, out_dir: Path):
        image_save(image_stack, out_dir, overwrite_all=True, pixel_depth="int16")


    def projection_source(dataset):
        """
        Where the projections came from, as Mantid Imaging recorded them. A reconstruction can belong to a
        different run than the job is filed under - a Flat_After re-runs the series it normalises - so the
        asset has to say which projections produced it.
        """
        try:
            images = getattr(dataset, "images", None)
            meta = getattr(images, "meta", None) if images is not None else None
            path = meta.get("data_path") if hasattr(meta, "get") else None
            return str(path) if path else None
        except Exception:
            return None

    def mi_version_for_asset():
        """The Mantid Imaging version to record in the asset, or None when it will not say."""
        try:
            return version()
        except Exception:
            return None

    def save_volume_asset(image_stack: ImageStack, out_dir: Path, run_number: int, recon_params: dict,
                          provenance=None):
        """
        Write the 3D preview without ever failing a reduction; the fetch prints its own reason.

        Keep every message on this path free of braces: the job watcher takes the last line of the pod log
        that parses as JSON as the job's status blob.
        """
        if not volume_asset:
            print("3D preview disabled by volume_asset, skipping")
            return
        writer = fetch_volume_asset_module()
        if writer is None:
            return
        try:
            path = writer.write_volume_asset(
                image_stack,
                out_dir,
                run_number,
                recon_params,
                provenance,
                software_version=mi_version_for_asset(),
                writer_ref=volume_asset_ref,
            )
            print(f"Wrote 3D preview asset: {path}")
        except Exception as exc:  # the reconstruction is the product; a preview must not break it
            print(f"WARNING: 3D preview asset skipped: {type(exc).__name__}: {exc}")


    def apply_cleanup(dataset: Dataset):
        print("Cleaning up Transmission data (clipping > 0)")

        def _cleanup_stack(stack):
            # Handle NaNs and Infs (replace with 1.0 - transparent)
            np.nan_to_num(stack.data, copy=False, nan=1.0, posinf=1.0, neginf=1.0)
            # Clip low values to avoid log(<=0)
            np.clip(stack.data, 1e-9, None, out=stack.data)

        _cleanup_stack(dataset.sample)
        if dataset.proj180deg:
            _cleanup_stack(dataset.proj180deg)


    def get_contour_orientation(image) -> bool:
        """Returns True if object appears vertical, False if horizontal"""
        # Convert to uint8 and normalize to 0-255 range
        img_normalized = ((image - image.min()) * (255 / (image.max() - image.min()))).astype(np.uint8)

        # Invert the image since we're looking for dark objects on light background
        img_normalized = cv2.bitwise_not(img_normalized)

        # Apply threshold to create binary image
        _, binary = cv2.threshold(img_normalized, 127, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Try to find contours
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            return True  # Default to vertical if no contours found

        # Get the largest contour
        largest_contour = max(contours, key=cv2.contourArea)

        # Fit an axis-aligned bounding box
        x, y, width, height = cv2.boundingRect(largest_contour)

        # For vertical objects, height (y-extent) should be greater than width (x-extent)
        is_vertical = height > width

        if DEBUG:
            # Create debug directory if it doesn't exist
            DEBUG_DIR.mkdir(parents=True, exist_ok=True)

            # Create RGB visualization
            viz_img = cv2.cvtColor(img_normalized, cv2.COLOR_GRAY2RGB)

            # Draw the bounding box for visualization
            cv2.rectangle(viz_img, (x, y), (x + width, y + height), (0, 255, 0), 2)  # Green box

            # Add text showing orientation
            text = "VERTICAL" if is_vertical else "HORIZONTAL"
            cv2.putText(viz_img, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

            # Add dimensions for debugging
            dim_text = f"W: {width:.1f}, H: {height:.1f}"
            cv2.putText(viz_img, dim_text, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)

            # Save visualization
            cv2.imwrite(str(DEBUG_DIR / "orientation_detection.png"), viz_img)

        return is_vertical


    def find_border_of_object(dataset: Dataset) -> list[int]:
        def get_largest_contour_bbox(image, index: int = -1) -> tuple[int, int, int, int] | None:
            # Convert to uint8 and normalize to 0-255 range
            img_normalized = ((image - image.min()) * (255 / (image.max() - image.min()))).astype(np.uint8)

            # Invert the image since we're looking for dark objects on light background
            img_normalized = cv2.bitwise_not(img_normalized)

            # Apply threshold to create binary image
            _, binary = cv2.threshold(img_normalized, 127, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

            # Try to find contours
            contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            if not contours:
                return None

            # Get the largest contour by area
            largest_contour = max(contours, key=cv2.contourArea)
            x, y, w, h = cv2.boundingRect(largest_contour)

            # Add margin of 5% of image dimensions
            height, width = image.shape
            margin_x = int(width * 0.05)
            margin_y = int(height * 0.05)
            x = max(0, x - margin_x)
            y = max(0, y - margin_y)
            w = min(width - x, w + 2 * margin_x)
            h = min(height - y, h + 2 * margin_y)

            if DEBUG and index >= 0:
                # Create debug directory if it doesn't exist
                DEBUG_DIR.mkdir(parents=True, exist_ok=True)

                # Create RGB visualization
                viz_img = cv2.cvtColor(img_normalized, cv2.COLOR_GRAY2RGB)

                # Draw the bounding box
                cv2.rectangle(viz_img, (x, y), (x + w, y + h), (0, 255, 0), 2)

                # Add text showing which image this is
                pos_text = f"Image {index}/{len(dataset.sample.data)}"
                cv2.putText(viz_img, pos_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

                # Save visualization
                cv2.imwrite(str(DEBUG_DIR / f"crop_detection_{index}.png"), viz_img)

            return x, y, x + w, y + h

        # Get images at different positions in the stack
        num_images = len(dataset.sample.data)
        indices = [
            0,  # First image
            num_images // 3,  # One-third through
            2 * num_images // 3,  # Two-thirds through
            -1  # Last image
        ]

        # Initialize with maximum possible bounds
        height, width = dataset.sample.data[0].shape
        min_x, min_y = width, height
        max_x, max_y = 0, 0

        found_any_contours = False

        # Process each image
        for i, idx in enumerate(indices):
            bbox = get_largest_contour_bbox(dataset.sample.data[idx], idx)
            if bbox is not None:
                found_any_contours = True
                x1, y1, x2, y2 = bbox
                min_x = min(min_x, x1)
                min_y = min(min_y, y1)
                max_x = max(max_x, x2)
                max_y = max(max_y, y2)

        final_bbox = None
        if found_any_contours:
            final_bbox = [min_x, min_y, max_x, max_y]
        else:
            final_bbox = [0, 0, width - 1, height - 1]

        return final_bbox


    print(f"Mantid Imaging {version()}")
    dataset_path_obj = Path(dataset_path)
    file_count = sum(1 for item in dataset_path_obj.iterdir() if item.is_file())
    siblings = [item.name for item in dataset_path_obj.parent.iterdir() if item != dataset_path_obj]
    size_mb = sum(file.stat().st_size for file in dataset_path_obj.rglob('*') if file.is_file()) / 1024**2
    print(f"Loading {dataset_path_obj.name} ({file_count} files, {size_mb:.2f} MB)...")
    print(f"Alongside path: {', '.join(siblings)}")
    dataset = load_dataset(dataset_path)

    # ROI norm
    roi_settings = {
        "region_of_interest": [0, 0, 64, 64],
        "normalisation_mode": "Stack Average"
    }
    run_operation(dataset, "RoiNormalisationFilter", roi_settings)

    # Flat fielding
    flat_field_settings = {
        "use_dark": False
    }
    if dataset.flat_before is not None and dataset.flat_after is not None:
        # Both
        flat_field_settings["selected_flat_fielding"] = "Both, concatenated"
        if dataset.dark_before is not None and dataset.dark_after is not None:
            flat_field_settings["use_dark"] = True
    elif dataset.flat_before is not None:
        # Just before
        flat_field_settings["selected_flat_fielding"] = "Only Before"
        if dataset.dark_before is not None:
            flat_field_settings["use_dark"] = True
    elif dataset.flat_after is not None:
        # Just after
        flat_field_settings["selected_flat_fielding"] = "Only After"
        if dataset.dark_after is not None:
            flat_field_settings["use_dark"] = True

    if flat_field_settings != {"use_dark": False}:
        run_operation(dataset, "FlatFieldFilter", flat_field_settings)

    # Cleanup
    apply_cleanup(dataset)

    # Check if rotation is needed and rotate if object is horizontal
    # Check orientation in first image of stack
    is_vertical = get_contour_orientation(dataset.sample.data[0])
    if not is_vertical:
        print("Object appears horizontal, rotating 90 degrees clockwise")
        rotation_settings = {
            "angle": 270,
        }
        run_operation(dataset, "RotateFilter", rotation_settings)
    else:
        print("Object appears vertical, no rotation needed")

    # Crop (ML detect)
    border = find_border_of_object(dataset)
    crop_settings = {
        "region_of_interest": border
    }
    run_operation(dataset, "CropCoordinatesFilter", crop_settings)

    # Outlier Removal
    outlier_filter_settings = {
        "diff": 1000.0,
        "radius": 3,
        "mode": "bright"
    }
    run_operation(dataset, "OutliersFilter", outlier_filter_settings)

    # Reconstruction
    if dataset.proj180deg is not None:
        print("Calculating center of rotation and tilt using 180 degree projection")
        cor, tilt = find_center(dataset.sample, None)
        cor = cor.value
        tilt = tilt.value
    else:
        print("Using default center of rotation and tilt, as no 180 degree projection present")
        cor = int(dataset.sample.width / 2)
        tilt = 0.0

    recon_settings = {
        "algorithm": "FBP_CUDA",
        "filter_name": "ram-lak",
        "num_iter": 1,
        "cor": cor,
        "tilt": tilt,
        "pixel_size": 0.0,
        "alpha": 1.0,
        "gamma": 1,
        "stochastic": False,
        "projections_per_subset": 50,
        "regularisation_percent": 30,
        "regulariser": "TV"
    }
    recon = run_recon(dataset.sample, recon_settings)
    dataset.add_recon(recon)

    save_stack(dataset.recons[0], output_dir)
    source_dir = projection_source(dataset)
    save_volume_asset(dataset.recons[0], output_dir, runno, recon_settings,
                      {"projections_source": source_dir} if source_dir else None)
    output = str(output_dir)
