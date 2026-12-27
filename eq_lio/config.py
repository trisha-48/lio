"""Configuration adapter for the pinned baseline Eq-LIO repository.

This module reads the original Eq-LIO sensor YAML files and transfers their
parameters into the Python Preprocess and LaserMapping classes.

The adapter intentionally does not implement ROS publishers/subscribers,
automatic time-offset estimation, or parameters that the pinned C++ pipeline
reads but does not use in its mapping computation (for example fov_degree).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Type

import numpy as np

try:
    import yaml
except ImportError as exc:  # pragma: no cover - depends on local environment
    yaml = None
    _YAML_IMPORT_ERROR = exc
else:
    _YAML_IMPORT_ERROR = None


_SENSOR_FILES = {
    "avia": "avia.yaml",
    "horizon": "horizon.yaml",
    "ouster64": "ouster64.yaml",
    "rslidar": "rslidar.yaml",
    "velodyne": "velodyne.yaml",
}

# Integer values are from preprocess.h in the pinned C++ revision.
_LIDAR_NAMES = {1: "avia", 2: "velodyne", 3: "ouster64", 4: "rslidar"}
_TIME_UNIT_NAMES = {0: "seconds", 1: "milliseconds", 2: "microseconds", 3: "nanoseconds"}


def _section(data: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    value = data.get(name, {})
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"YAML section '{name}' must be a mapping.")
    return value


def _vector(value: Any, length: int, name: str) -> np.ndarray:
    if value is None:
        raise ValueError(
            f"'{name}' is explicitly null; provide {length} numeric values "
            "or omit the key to use its default."
        )
    arr = np.asarray(value, dtype=float).reshape(-1)
    if arr.size != length:
        raise ValueError(f"'{name}' must contain exactly {length} values; got {arr.size}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"'{name}' must contain only finite values.")
    return arr


@dataclass(frozen=True)
class EqLIOConfig:
    """Parsed configuration plus the effective C++-compatible defaults."""

    raw: Mapping[str, Any]
    sensor_name: str

    @classmethod
    def from_mapping(
        cls, data: Mapping[str, Any], sensor_name: str = "custom"
    ) -> "EqLIOConfig":
        if not isinstance(data, Mapping):
            raise ValueError("The configuration root must be a YAML mapping.")
        return cls(raw=dict(data), sensor_name=sensor_name.lower())

    @classmethod
    def load(cls, path: str | Path) -> "EqLIOConfig":
        if yaml is None:
            raise ImportError(
                "Reading Eq-LIO YAML files requires PyYAML. Install it with 'pip install pyyaml'."
            ) from _YAML_IMPORT_ERROR
        path = Path(path)
        with path.open("r", encoding="utf-8") as stream:
            data = yaml.safe_load(stream) or {}
        return cls.from_mapping(data, path.stem)

    @classmethod
    def load_sensor(
        cls, sensor: str, config_dir: str | Path = "config"
    ) -> "EqLIOConfig":
        key = sensor.strip().lower()
        if key not in _SENSOR_FILES:
            raise ValueError(
                f"Unknown sensor '{sensor}'. Choose one of: {', '.join(_SENSOR_FILES)}."
            )
        return cls.load(Path(config_dir) / _SENSOR_FILES[key])

    @property
    def common(self) -> Mapping[str, Any]:
        return _section(self.raw, "common")

    @property
    def preprocess_params(self) -> Mapping[str, Any]:
        return _section(self.raw, "preprocess")

    @property
    def mapping_params(self) -> Mapping[str, Any]:
        return _section(self.raw, "mapping")

    @property
    def covariance_params(self) -> Mapping[str, Any]:
        return _section(self.raw, "cov")

    @property
    def others(self) -> Mapping[str, Any]:
        return _section(self.raw, "others")

    @property
    def lidar_type(self) -> int:
        value = int(self.preprocess_params.get("lidar_type", 1))
        if value not in _LIDAR_NAMES:
            raise ValueError(f"Unsupported preprocess/lidar_type: {value}.")
        return value

    @property
    def lidar_name(self) -> str:
        return _LIDAR_NAMES[self.lidar_type]

    @property
    def timestamp_unit(self) -> int:
        # laserMapping.cpp fallback is US (2). Avia and RS32 have dedicated
        # timestamp handling, but retain this effective parameter for parity.
        value = int(self.preprocess_params.get("timestamp_unit", 2))
        if value not in _TIME_UNIT_NAMES:
            raise ValueError(f"Unsupported preprocess/timestamp_unit: {value}.")
        return value

    @property
    def timestamp_unit_name(self) -> str:
        return _TIME_UNIT_NAMES[self.timestamp_unit]

    @property
    def point_filter_num(self) -> int:
        # laserMapping.cpp supplies 2 when this parameter is absent from YAML.
        value = int(self.raw.get("point_filter_num", 2))
        if value <= 0:
            raise ValueError("point_filter_num must be positive.")
        return value

    @property
    def feature_extract_enable(self) -> bool:
        return bool(self.raw.get("feature_extract_enable", False))

    @property
    def scan_line(self) -> int:
        value = int(self.preprocess_params.get("scan_line", 16))
        if value <= 0:
            raise ValueError("preprocess/scan_line must be positive.")
        return value

    @property
    def scan_rate(self) -> int:
        value = int(self.preprocess_params.get("scan_rate", 10))
        if value <= 0:
            raise ValueError("preprocess/scan_rate must be positive.")
        return value

    @property
    def blind(self) -> float:
        value = float(self.preprocess_params.get("blind", 0.01))
        if value < 0:
            raise ValueError("preprocess/blind cannot be negative.")
        return value

    @property
    def time_sync_enabled(self) -> bool:
        return bool(self.common.get("time_sync_en", False))

    @property
    def time_offset_lidar_to_imu(self) -> float:
        return float(self.common.get("time_offset_lidar_to_imu", 0.0))

    @property
    def init_P(self) -> np.ndarray:
        # C++ nh.param<vector<double>>("cov/init_P", init_P, vector<double>(8))
        # means eight zeros when the YAML omits cov/init_P.
        values = self.covariance_params.get("init_P", [0.0] * 8)
        arr = _vector(values, 8, "cov/init_P")
        if np.any(arr < 0):
            raise ValueError("cov/init_P entries must be non-negative.")
        return arr

    @property
    def extrinsic_translation(self) -> np.ndarray:
        values = self.mapping_params.get("extrinsic_T", [0.0, 0.0, 0.0])
        return _vector(values, 3, "mapping/extrinsic_T")

    @property
    def extrinsic_rotation(self) -> np.ndarray:
        values = self.mapping_params.get("extrinsic_R", np.eye(3).reshape(-1))
        return _vector(values, 9, "mapping/extrinsic_R").reshape(3, 3)

    def build_preprocessor(self, *, disB: Optional[float] = None):
        """Create and configure the project's Preprocess instance."""
        try:
            from preprocess import Preprocess, LID_TYPE, TIME_UNIT
        except ImportError as exc:
            raise ImportError(
                "Could not import preprocess.py. Keep config.py beside preprocess.py."
            ) from exc

        if self.feature_extract_enable and disB is None:
            raise ValueError(
                "feature_extract_enable is true, but the pinned C++ source does not "
                "initialise disB and none of the supplied YAML files provides it. "
                "Pass disB explicitly only after its intended value is established."
            )

        preprocessor = Preprocess(disB=disB)
        preprocessor.set(
            self.feature_extract_enable,
            LID_TYPE(self.lidar_type),
            self.blind,
            self.point_filter_num,
        )
        preprocessor.N_SCANS = self.scan_line
        preprocessor.SCAN_RATE = self.scan_rate
        preprocessor.set_time_unit(TIME_UNIT(self.timestamp_unit))
        return preprocessor

    def preprocess_points(self, preprocessor: Any, points: Any) -> np.ndarray:
        """Dispatch decoded records to the correct sensor-specific handler."""
        if self.lidar_type == 1:
            return preprocessor.process_avia(points)
        return preprocessor.process_pointcloud2(
            points,
            lidar_type=self.lidar_type,
            time_unit=self.timestamp_unit,
        )

    def build_mapping(
        self,
        *,
        kd_tree: Any = None,
        mapping_class: Optional[Type] = None,
    ):
        """Construct LaserMapping with the effective YAML/C++ parameters."""
        if self.time_sync_enabled:
            raise NotImplementedError(
                "The current offline Python synchronizer supports the fixed "
                "time_offset_lidar_to_imu, but not C++ automatic time_sync_en estimation."
            )

        if mapping_class is None:
            try:
                from laser_mapping import LaserMapping as mapping_class
            except ImportError as exc:
                raise ImportError(
                    "Could not import LaserMapping from laser_mapping.py. "
                    "Keep config.py and laser_mapping.py in the same project "
                    "folder, or pass mapping_class=LaserMapping explicitly."
                ) from exc

        # These parameters belong to the top-level YAML namespace, while
        # sensor-specific mapping parameters are under the "mapping" section.
        mapping = self.mapping_params
        max_iterations = int(self.raw.get("max_iteration", 4))
        if max_iterations < 1:
            raise ValueError("max_iteration must be at least one.")

        kwargs = {
            "lidar_point_cov": float(self.covariance_params.get("lidar_point_cov", 0.001)),
            "max_iterations": max_iterations,
            "filter_size_surf": float(self.raw.get("filter_size_surf", 0.5)),
            "filter_size_map": float(self.raw.get("filter_size_map", 0.5)),
            "cube_side_length": float(self.raw.get("cube_side_length", 200.0)),
            "detection_range": float(mapping.get("det_range", 300.0)),
            "gravity_s2": bool(self.others.get("grav_S2", True)),
            "extrinsic_est": bool(mapping.get("extrinsic_est_en", True)),
            "extrinsic_translation": self.extrinsic_translation,
            "extrinsic_rotation": self.extrinsic_rotation,
            "gyr_cov": float(mapping.get("gyr_cov", 0.1)),
            "acc_cov": float(mapping.get("acc_cov", 0.1)),
            "gyro_bias_cov": float(mapping.get("b_gyr_cov", 0.0001)),
            "accel_bias_cov": float(mapping.get("b_acc_cov", 0.0001)),
            "init_P": self.init_P,
            "time_offset_lidar_to_imu": self.time_offset_lidar_to_imu,
        }
        if kd_tree is not None:
            kwargs["kd_tree"] = kd_tree
        return mapping_class(**kwargs)

    def build_pipeline(
        self,
        *,
        kd_tree: Any = None,
        mapping_class: Optional[Type] = None,
        disB: Optional[float] = None,
    ):
        """Return (preprocessor, mapping) configured from this YAML."""
        preprocessor = self.build_preprocessor(disB=disB)
        mapping = self.build_mapping(kd_tree=kd_tree, mapping_class=mapping_class)
        return preprocessor, mapping


def load_config(path: str | Path) -> EqLIOConfig:
    """Convenience function for loading an arbitrary Eq-LIO YAML file."""
    return EqLIOConfig.load(path)


def load_sensor_config(
    sensor: str, config_dir: str | Path = "config"
) -> EqLIOConfig:
    """Load one of the five sensor YAML files by short name."""
    return EqLIOConfig.load_sensor(sensor, config_dir)
