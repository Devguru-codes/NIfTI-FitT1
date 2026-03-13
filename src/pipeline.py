from __future__ import annotations

import argparse
from pathlib import Path

import nibabel as nib
import numpy as np
from joblib import Parallel, delayed

from src.config import ConfigManager
from src.fitters import LeastSquaresFitter
from src.models import InversionRecoveryModel


def run_pipeline(config_path: str | Path) -> tuple[Path, Path]:
    config = ConfigManager(config_path).load()

    nifti_image = nib.load(str(config.input_nifti))
    image_data = nifti_image.get_fdata(dtype=np.float64)
    affine = nifti_image.affine

    if image_data.ndim != 4:
        raise ValueError(
            f"Expected a 4D NIfTI image with shape [X, Y, Z, TI], got shape {image_data.shape}."
        )

    inversion_times = np.asarray(config.inversion_times, dtype=np.float64)
    if image_data.shape[3] != inversion_times.shape[0]:
        raise ValueError(
            "The 4th dimension of the input NIfTI does not match the number of inversion times."
        )

    mean_signal = image_data.mean(axis=3)
    valid_mask = mean_signal >= config.mask_threshold

    spatial_shape = image_data.shape[:3]
    flattened_data = image_data.reshape(-1, image_data.shape[3])
    flat_mask = valid_mask.reshape(-1)
    valid_voxel_series = flattened_data[flat_mask]

    s0_map = np.full(spatial_shape, np.nan, dtype=np.float32)
    t1_map = np.full(spatial_shape, np.nan, dtype=np.float32)

    if valid_voxel_series.size == 0:
        config.output_dir.mkdir(parents=True, exist_ok=True)
        t1_output = config.output_dir / "T1_map.nii.gz"
        s0_output = config.output_dir / "S0_map.nii.gz"
        nib.save(nib.Nifti1Image(t1_map, affine), str(t1_output))
        nib.save(nib.Nifti1Image(s0_map, affine), str(s0_output))
        return t1_output, s0_output

    model = InversionRecoveryModel()
    fitter = LeastSquaresFitter(
        model=model,
        p0=(1000.0, 1000.0),
        bounds=([0.0, 10.0], [10000.0, 5000.0]),
    )

    fit_results = Parallel(n_jobs=-1, prefer="threads")(
        delayed(fitter.fit_voxel)(inversion_times, voxel_signal) for voxel_signal in valid_voxel_series
    )

    fit_results_array = np.asarray(fit_results, dtype=np.float64)
    flat_s0 = np.full(flat_mask.shape[0], np.nan, dtype=np.float32)
    flat_t1 = np.full(flat_mask.shape[0], np.nan, dtype=np.float32)
    flat_s0[flat_mask] = fit_results_array[:, 0].astype(np.float32)
    flat_t1[flat_mask] = fit_results_array[:, 1].astype(np.float32)

    s0_map = flat_s0.reshape(spatial_shape)
    t1_map = flat_t1.reshape(spatial_shape)

    config.output_dir.mkdir(parents=True, exist_ok=True)
    t1_output = config.output_dir / "T1_map.nii.gz"
    s0_output = config.output_dir / "S0_map.nii.gz"

    nib.save(nib.Nifti1Image(t1_map, affine), str(t1_output))
    nib.save(nib.Nifti1Image(s0_map, affine), str(s0_output))

    return t1_output, s0_output


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Voxel-wise T1 fitting pipeline for IR MRI NIfTI data.")
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Path to the YAML configuration file. Defaults to config.yaml in the current directory.",
    )
    return parser


def main() -> None:
    parser = build_argument_parser()
    args = parser.parse_args()
    t1_output, s0_output = run_pipeline(args.config)
    print(f"Saved T1 map to: {t1_output}")
    print(f"Saved S0 map to: {s0_output}")


if __name__ == "__main__":
    main()
