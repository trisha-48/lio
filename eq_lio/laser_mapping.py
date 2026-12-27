from __future__ import annotations
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Optional
import numpy as np
from filter import ESEKF
from imu_processing import ImuProcess, _stamp_seconds
from state_and_dynamics import process_noise_cov

@dataclass
class MeasureGroup:
    lidar: np.ndarray
    lidar_beg_time: float
    lidar_end_time: float
    imu: list[Any]

@dataclass
class BoxPointType:
    vertex_min: np.ndarray
    vertex_max: np.ndarray
    def __post_init__(self):
        self.vertex_min = np.asarray(self.vertex_min, dtype=float).reshape(3)
        self.vertex_max = np.asarray(self.vertex_max, dtype=float).reshape(3)

@dataclass
class MappingFrame:
    """Useful outputs retained for each processed LiDAR scan."""
    timestamp: float
    position: np.ndarray
    rotation: np.ndarray
    velocity: np.ndarray
    cloud_body: np.ndarray
    cloud_world: np.ndarray
    effective_measurements: Optional[int]
    map_size: int

def _cloud8(cloud: Any) -> np.ndarray:
    if cloud is None: return np.empty((0, 8), dtype=float)
    arr = np.asarray(cloud, dtype=float)
    if arr.size == 0: return np.empty((0, 8), dtype=float)
    if arr.ndim != 2 or arr.shape[1] < 3: raise ValueError("Each LiDAR cloud must have shape (N, >=3).")
    if arr.shape[1] == 8: return arr.copy()
    out = np.zeros((arr.shape[0], 8), dtype=float)
    out[:, :min(arr.shape[1], 8)] = arr[:, :8]
    return out

def _imu_time(sample: Any) -> float: return _stamp_seconds(sample)

def _state_rotation(state: Any) -> np.ndarray:
    rotation = state.rot
    if hasattr(rotation, "matrix"): rotation = rotation.matrix()
    return np.asarray(rotation, dtype=float).reshape(3, 3)

def _state_vec(state: Any, name: str) -> np.ndarray:
    return np.asarray(getattr(state, name), dtype=float).reshape(3)

def _world_from_body(cloud_body: np.ndarray, state: Any) -> np.ndarray:
    cloud = _cloud8(cloud_body)
    if len(cloud) == 0: return cloud
    R_wi = _state_rotation(state)
    R_il = np.asarray(state.offset_R_L_I, dtype=float).reshape(3, 3)
    t_il = _state_vec(state, "offset_T_L_I")
    p_wi = _state_vec(state, "pos")
    cloud[:, :3] = (R_wi @ (R_il @ cloud[:, :3].T + t_il[:, None]) + p_wi[:, None]).T
    return cloud

def _lidar_origin_world(state: Any) -> np.ndarray:
    return _state_vec(state, "pos") + _state_rotation(state) @ _state_vec( state, "offset_T_L_I")

def _voxel_downsample(cloud: np.ndarray, leaf_size: float) -> np.ndarray:
    cloud = _cloud8(cloud)
    if len(cloud) == 0: return cloud
    if leaf_size <= 0:raise ValueError("Voxel leaf size must be positive.")
    keys = np.floor(cloud[:, :3] / leaf_size).astype(np.int64)
    _, inverse = np.unique(keys, axis=0, return_inverse=True)
    counts = np.bincount(inverse)
    result = np.zeros((len(counts), 8), dtype=float)
    for column in range(8): result[:, column] = (np.bincount(inverse, weights=cloud[:, column]) / counts)
    return result

def _rotation_euler_zyx(R: np.ndarray) -> np.ndarray:
    R = np.asarray(R, dtype=float).reshape(3, 3)
    pitch = np.arcsin(np.clip(-R[2, 0], -1.0, 1.0))
    if abs(np.cos(pitch)) > 1e-8:
        roll = np.arctan2(R[2, 1], R[2, 2])
        yaw = np.arctan2(R[1, 0], R[0, 0])
    else:
        roll = np.arctan2(-R[1, 2], R[1, 1])
        yaw = 0.0
    return np.array([roll, pitch, yaw])

class MeasurementSynchronizer:
    def __init__(self, time_offset_lidar_to_imu: float = 0.0):
        self.lidar_buffer: deque[tuple[float, np.ndarray]] = deque()
        self.imu_buffer: deque[Any] = deque()
        self.last_lidar_timestamp = -np.inf
        self.last_imu_timestamp = -np.inf
        self.lidar_mean_scan_time = 0.0
        self.scan_num = 0
        self.time_offset_lidar_to_imu = float(time_offset_lidar_to_imu)
        self._pending_scan: Optional[tuple[float, np.ndarray, float]] = None

    def add_lidar(self, timestamp: float, cloud: Any) -> None:
        timestamp = float(timestamp)
        raw_cloud = np.asarray(cloud, dtype=float)
        if raw_cloud.size == 0: cloud8 = np.empty((0, 8), dtype=float)
        else:
            if raw_cloud.ndim != 2 or raw_cloud.shape[1] < 8:
                raise ValueError(
                    "MeasurementSynchronizer expects preprocessed LiDAR clouds "
                    "with at least 8 columns, including point time in column 7 (ms)."
                )
            cloud8 = _cloud8(raw_cloud)
            if not np.all(np.isfinite(cloud8[:, 7])): raise ValueError("LiDAR point times must be finite milliseconds.")
        if timestamp < self.last_lidar_timestamp:
            self.lidar_buffer.clear()
            self._pending_scan = None
        self.last_lidar_timestamp = timestamp
        self.lidar_buffer.append((timestamp, cloud8))

    def add_imu(self, sample: Any) -> None:
        timestamp = _imu_time(sample) - self.time_offset_lidar_to_imu
        if timestamp < self.last_imu_timestamp: self.imu_buffer.clear()
        self.last_imu_timestamp = timestamp
        if self.time_offset_lidar_to_imu: sample = _TimestampAdjustedIMU(sample, timestamp)
        self.imu_buffer.append(sample)

    def next_measurement(self) -> Optional[MeasureGroup]:
        if self._pending_scan is None:
            if not self.lidar_buffer or not self.imu_buffer: return None
            beg_time, cloud = self.lidar_buffer[0]
            if len(cloud) <= 5: duration = self.lidar_mean_scan_time
            else:
                point_times_ms = cloud[:, 7]
                if not np.all(np.isfinite(point_times_ms)):
                    raise ValueError("LiDAR point-time column must contain only finite values.")
                max_point_time_ms = float(np.max(point_times_ms))
                if max_point_time_ms < 0.0:
                    raise ValueError("LiDAR point times must be non-negative offsets in milliseconds.")
                measured_duration = max_point_time_ms / 1000.0

                if measured_duration < 0.5 * self.lidar_mean_scan_time: duration = self.lidar_mean_scan_time
                else:
                    duration = measured_duration
                    self.scan_num += 1
                    self.lidar_mean_scan_time += ( duration - self.lidar_mean_scan_time) / self.scan_num
            self._pending_scan = (beg_time, cloud, beg_time + duration)

        beg_time, cloud, end_time = self._pending_scan
        if self.last_imu_timestamp < end_time:return None

        imu_batch = []
        imu_time = _imu_time(self.imu_buffer[0])
        while self.imu_buffer and imu_time < end_time:
            imu_time = _imu_time(self.imu_buffer[0])
            if imu_time > end_time: break
            imu_batch.append(self.imu_buffer.popleft())

        self.lidar_buffer.popleft()
        self._pending_scan = None
        return MeasureGroup(cloud, beg_time, end_time, imu_batch)


class _TimestampAdjustedIMU:
    """Proxy that exposes an adjusted timestamp without mutating input data."""
    def __init__(self, original: Any, timestamp: float):
        self._original = original
        self.timestamp = float(timestamp)
        if isinstance(original, dict):
            self._dict = dict(original)
            self._dict.pop("header", None)
            self._dict["timestamp"] = self.timestamp
            self.linear_acceleration = original.get("linear_acceleration")
            self.angular_velocity = original.get("angular_velocity")
        else:
            self._dict = None
            self.linear_acceleration = getattr( original, "linear_acceleration", None)
            self.angular_velocity = getattr(original, "angular_velocity", None)

    def __getattr__(self, name):
        if self._dict is not None and name in self._dict: return self._dict[name]
        if name == "header": return None
        return getattr(self._original, name)

class LaserMapping:
    def __init__(
        self,
        *,
        lidar_point_cov: float = 0.001,
        max_iterations: int = 4,
        filter_size_surf: float = 0.5,
        filter_size_map: float = 0.5,
        cube_side_length: float = 200.0,
        detection_range: float = 300.0,
        gravity_s2: bool = True,
        extrinsic_est: bool = True,
        extrinsic_translation: Optional[np.ndarray] = None,
        extrinsic_rotation: Optional[np.ndarray] = None,
        gyr_cov: float = 0.1,
        acc_cov: float = 0.1,
        gyro_bias_cov: float = 0.0001,
        accel_bias_cov: float = 0.0001,
        init_P: Optional[Iterable[float]] = None,
        time_offset_lidar_to_imu: float = 0.0,
        kd_tree: Any = None,
    ):
        if lidar_point_cov <= 0: raise ValueError("lidar_point_cov must be positive.")
        if max_iterations < 1: raise ValueError("max_iterations must be at least one.")
        if filter_size_surf <= 0 or filter_size_map <= 0: raise ValueError("Voxel sizes must be positive.")
        if cube_side_length <= 0: raise ValueError("cube_side_length must be positive.")

        self.lidar_point_cov = float(lidar_point_cov)
        self.max_iterations = int(max_iterations)
        self.filter_size_surf = float(filter_size_surf)
        self.filter_size_map = float(filter_size_map)
        self.cube_side_length = float(cube_side_length)
        self.detection_range = float(detection_range)
        self.gravity_s2 = bool(gravity_s2)
        self.extrinsic_est = bool(extrinsic_est)

        self.filter = ESEKF(dim=23 if self.gravity_s2 else 24)
        self.imu_processor = ImuProcess(process_noise_cov())
        self.synchronizer = MeasurementSynchronizer( time_offset_lidar_to_imu=time_offset_lidar_to_imu)

        R_il = (np.eye(3) if extrinsic_rotation is None else
                np.asarray(extrinsic_rotation, dtype=float).reshape(3, 3))
        t_il = (np.zeros(3) if extrinsic_translation is None else
                np.asarray(extrinsic_translation, dtype=float).reshape(3))
        self.imu_processor.set_param( t_il, R_il, np.full(3, gyr_cov), np.full(3, acc_cov), np.full(3, gyro_bias_cov), np.full(3, accel_bias_cov),)

        if init_P is None:
            init_P = np.zeros(8, dtype=float)
        init_P = np.asarray(list(init_P), dtype=float).reshape(-1)
        if init_P.size < 8: raise ValueError("init_P must contain at least eight values.")
        self.init_covariance = np.diag( np.repeat(init_P, 3)[:self.filter.dim])

        if kd_tree is None:
            try: from ikd_tree import KDTree
            except ImportError as exc: raise ImportError("Could not import KDTree from ikd_tree.py. Pass kd_tree=...") from exc
            kd_tree = KDTree(box_length=self.filter_size_map)
        self.map = kd_tree
        self.map_initialized = False

        self.local_map_initialized = False
        self.local_map_box: Optional[BoxPointType] = None
        self.local_map_boxes_to_remove: list[BoxPointType] = []

        self.first_scan = True
        self.first_lidar_time: Optional[float] = None
        self.ekf_initialized = False
        self.frames: list[MappingFrame] = []
        self.last_nearest_points: list[np.ndarray] = []
        self.last_effective_measurements: Optional[int] = None

    def add_lidar_scan(self, timestamp: float, cloud: Any) -> None:
        self.synchronizer.add_lidar(timestamp, cloud)

    def add_imu_sample(self, sample: Any) -> None:
        self.synchronizer.add_imu(sample)

    def process_next(self) -> Optional[MappingFrame]:
        measurement = self.synchronizer.next_measurement()
        if measurement is None: return None
        return self.process_measurement(measurement)

    def process_measurement( self, measurement: MeasureGroup ) -> Optional[MappingFrame]:
        if self.first_scan:
            self.first_lidar_time = measurement.lidar_beg_time
            self.imu_processor.first_lidar_time = self.first_lidar_time
            self.first_scan = False
            return None

        undistorted = self.imu_processor.Process( measurement, self.filter, np.empty((0, 8), dtype=float), self.init_covariance, self.extrinsic_est,)
        if undistorted is None: return None
        undistorted = _cloud8(undistorted)
        if len(undistorted) == 0: return None

        elapsed = measurement.lidar_beg_time - float(self.first_lidar_time)
        self.ekf_initialized = elapsed >= 0.1

        self._segment_local_map()

        down_body = _voxel_downsample(undistorted, self.filter_size_surf)
        if len(down_body) < 5: return None

        if not self.map_initialized:
            state = self.filter.get_x()
            down_world = _world_from_body(down_body, state)
            self._map_build(down_world)
            self.map_initialized = True
            frame = self._make_frame( measurement.lidar_beg_time, down_body, down_world, 0)
            self.frames.append(frame)
            return frame

        nearest_points = [ np.empty((0, 3), dtype=float) for _ in range(len(down_body))]
        self.last_nearest_points = nearest_points

        def nearest_search(point_world: np.ndarray, count: int):return self._nearest_search(point_world, count)

        self.filter.update_iterated_dyn_share_modified(self.lidar_point_cov, down_body, nearest_points, self.max_iterations, self.extrinsic_est, nearest_search=nearest_search,)

        state = self.filter.get_x()
        down_world = _world_from_body(down_body, state)
        self.last_nearest_points = nearest_points
        self._incremental_map_update( down_world, nearest_points, self.ekf_initialized)
        effective = self.last_effective_measurements
        frame = self._make_frame(measurement.lidar_beg_time, down_body, down_world, effective)
        self.frames.append(frame)
        return frame

    def _nearest_search(self, point_world: np.ndarray, count: int) -> tuple[np.ndarray, np.ndarray]:
        result = self.map.Nearest_Search(np.asarray(point_world, dtype=float).reshape(3), int(count),)
        if not isinstance(result, tuple) or len(result) < 2:
            raise RuntimeError("KDTree.Nearest_Search must return (points, squared_distances).")
        points = np.asarray(result[0], dtype=float)
        distances = np.asarray(result[1], dtype=float).reshape(-1)
        if points.size == 0: return np.empty((0, 3)), np.empty(0)
        if points.ndim != 2: raise ValueError("KDTree neighbour points must be a 2D array.")
        return points[:, :3], distances

    def _map_build(self, cloud_world: np.ndarray) -> None:
        if hasattr(self.map, "set_downsample_param"): self.map.set_downsample_param(self.filter_size_map)
        self.map.Build(cloud_world)

    def _segment_local_map(self) -> None:
        position = _lidar_origin_world(self.filter.get_x())

        if not self.local_map_initialized:
            half = self.cube_side_length / 2.0
            self.local_map_box = BoxPointType( position - half, position + half)
            self.local_map_initialized = True
            return

        assert self.local_map_box is not None
        lower = self.local_map_box.vertex_min.copy()
        upper = self.local_map_box.vertex_max.copy()
        new_lower = lower.copy()
        new_upper = upper.copy()
        threshold = 1.5 * self.detection_range
        move_distance = max((self.cube_side_length - 2.0 * threshold) * 0.5 * 0.9, self.detection_range * 0.5,)
        boxes = []

        for axis in range(3):
            distance_lower = abs(position[axis] - lower[axis])
            distance_upper = abs(position[axis] - upper[axis])
            if distance_lower <= threshold:
                new_lower[axis] -= move_distance
                new_upper[axis] -= move_distance
                box_min = lower.copy()
                box_max = upper.copy()
                box_min[axis] = upper[axis] - move_distance
                boxes.append(BoxPointType(box_min, box_max))
            elif distance_upper <= threshold:
                new_lower[axis] += move_distance
                new_upper[axis] += move_distance
                box_min = lower.copy()
                box_max = upper.copy()
                box_max[axis] = lower[axis] + move_distance
                boxes.append(BoxPointType(box_min, box_max))

        if boxes:
            self.local_map_box = BoxPointType(new_lower, new_upper)
            self.local_map_boxes_to_remove = boxes
            if hasattr(self.map, "Delete_Point_Boxes"): self.map.Delete_Point_Boxes(boxes)

    def _incremental_map_update(self, cloud_world: np.ndarray, nearest_points: list[np.ndarray], ekf_initialized: bool,) -> None:
        add_downsampled = []
        add_without_downsampling = []

        for index, point in enumerate(cloud_world):
            neighbours = (
                nearest_points[index]
                if index < len(nearest_points) else np.empty((0, 3))
            )
            if len(neighbours) > 0 and ekf_initialized:
                voxel_center = (np.floor(point[:3] / self.filter_size_map) * self.filter_size_map + 0.5 * self.filter_size_map)
                point_to_center = np.linalg.norm(point[:3] - voxel_center)

                nearest = neighbours[0, :3]
                outside_voxel = (
                    abs(nearest[0] - voxel_center[0]) > 0.5 * self.filter_size_map
                    and abs(nearest[1] - voxel_center[1]) > 0.5 * self.filter_size_map
                    and abs(nearest[2] - voxel_center[2]) > 0.5 * self.filter_size_map
                )
                if outside_voxel:
                    add_without_downsampling.append(point)
                    continue

                should_add = True
                if len(neighbours) >= 5:
                    for neighbour in neighbours[:5]:
                        if np.linalg.norm(neighbour[:3] - voxel_center) < point_to_center:
                            should_add = False
                            break
                if should_add:add_downsampled.append(point)
            else: add_downsampled.append(point)

        if add_downsampled: self.map.Add_Points(np.asarray(add_downsampled, dtype=float), True)
        if add_without_downsampling: self.map.Add_Points(np.asarray(add_without_downsampling, dtype=float), False)

    def _make_frame(self, timestamp: float, cloud_body: np.ndarray, cloud_world: np.ndarray, effective: Optional[int],) -> MappingFrame:
        state = self.filter.get_x()
        return MappingFrame(
            timestamp=float(timestamp),
            position=_state_vec(state, "pos").copy(),
            rotation=_state_rotation(state).copy(),
            velocity=_state_vec(state, "vel").copy(),
            cloud_body=_cloud8(cloud_body),
            cloud_world=_cloud8(cloud_world),
            effective_measurements=( None if effective is None else int(effective)),
            map_size=self._map_size(),
        )

    def _map_size(self) -> int:
        if hasattr(self.map, "size"):
            value = self.map.size
            return int(value() if callable(value) else value)
        if hasattr(self.map, "validnum"):
            value = self.map.validnum
            return int(value() if callable(value) else value)
        return -1

    def state_record(self, lidar_timestamp: float) -> dict[str, Any]:
        state = self.filter.get_x()
        R = _state_rotation(state)
        extrinsic_R = np.asarray(state.offset_R_L_I, dtype=float).reshape(3, 3)
        return {
            "lidar_time": float(lidar_timestamp),
            "time": float(lidar_timestamp),
            "rpy_deg": np.degrees(_rotation_euler_zyx(R)),
            "velocity": _state_vec(state, "vel").copy(),
            "position": _state_vec(state, "pos").copy(),
            "extrinsic_rpy_deg": np.degrees(_rotation_euler_zyx(extrinsic_R)),
            "extrinsic_translation": _state_vec(state, "offset_T_L_I").copy(),
            "gyro_bias": _state_vec(state, "bg").copy(),
            "accel_bias": _state_vec(state, "ba").copy(),
            "gravity": _state_vec(state, "grav").copy(),
        }

    def process_stream( self, lidar_scans: Iterable[tuple[float, Any]], imu_samples: Iterable[Any],) -> list[MappingFrame]:
        lidar_iter = iter(lidar_scans)
        imu_iter = iter(imu_samples)
        next_lidar = next(lidar_iter, None)
        next_imu = next(imu_iter, None)

        while next_lidar is not None or next_imu is not None:
            if next_imu is None or (next_lidar is not None and float(next_lidar[0]) <= ( _imu_time(next_imu) - self.synchronizer.time_offset_lidar_to_imu)):
                self.add_lidar_scan(next_lidar[0], next_lidar[1])
                next_lidar = next(lidar_iter, None)
            else:
                self.add_imu_sample(next_imu)
                next_imu = next(imu_iter, None)

            while True:
                frame = self.process_next()
                if frame is None: break

        while True:
            frame = self.process_next()
            if frame is None: break
        return self.frames


__all__ = ["MeasureGroup", "MappingFrame", "MeasurementSynchronizer", "LaserMapping", "BoxPointType",]
