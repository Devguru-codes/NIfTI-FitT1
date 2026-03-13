from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class PipelineConfig:
    input_nifti: Path
    inversion_times: list[float]
    output_dir: Path
    mask_threshold: float


class ConfigManager:
    """Load and validate pipeline configuration from YAML."""

    REQUIRED_KEYS = ("input_nifti", "inversion_times", "output_dir", "mask_threshold")

    def __init__(self, config_path: str | Path) -> None:
        self.config_path = Path(config_path).resolve()

    def load(self) -> PipelineConfig:
        if not self.config_path.exists():
            raise FileNotFoundError(f"Config file not found: {self.config_path}")

        with self.config_path.open("r", encoding="utf-8") as handle:
            config_data = yaml.safe_load(handle)

        if not isinstance(config_data, dict):
            raise ValueError("Config file must contain a YAML mapping.")

        missing_keys = [key for key in self.REQUIRED_KEYS if key not in config_data]
        if missing_keys:
            raise KeyError(f"Missing required config keys: {', '.join(missing_keys)}")

        inversion_times = config_data["inversion_times"]
        if not isinstance(inversion_times, list) or not inversion_times:
            raise ValueError("'inversion_times' must be a non-empty list of floats.")

        try:
            parsed_tis = [float(value) for value in inversion_times]
        except (TypeError, ValueError) as exc:
            raise ValueError("'inversion_times' must contain only numeric values.") from exc

        input_nifti = (self.config_path.parent / str(config_data["input_nifti"])).resolve()
        output_dir = (self.config_path.parent / str(config_data["output_dir"])).resolve()

        try:
            mask_threshold = float(config_data["mask_threshold"])
        except (TypeError, ValueError) as exc:
            raise ValueError("'mask_threshold' must be numeric.") from exc

        return PipelineConfig(
            input_nifti=input_nifti,
            inversion_times=parsed_tis,
            output_dir=output_dir,
            mask_threshold=mask_threshold,
        )
