from __future__ import annotations
from collections import deque
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Optional
import numpy as np

MAX_INI_COUNT = 10
G_M_S2 = 9.81

@dataclass
class IMUInput:
    acc: np.ndarray
    gyro: np.ndarray

@dataclass
class IMUPose:
    offset_time: float
    acc: np.ndarray
    gyr: np.ndarray
    vel: np.ndarray
    pos: np.ndarray
    rot: np.ndarray

def _get(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict): return obj.get(name, default)
    return getattr(obj, name, default)

def _vector3(value: Any) -> np.ndarray:
    if isinstance(value, dict): return np.array([value["x"], value["y"], value["z"]], dtype=float)
    if all(hasattr(value, k) for k in ("x", "y", "z")): return np.array([value.x, value.y, value.z], dtype=float)
    arr = np.asarray(value, dtype=float).reshape(-1)
    if arr.size != 3: raise ValueError("Expected a three-dimensional vector.")
    return arr.copy()

def _stamp_seconds(imu: Any) -> float:
    header = _get(imu, "header")
    stamp = _get(header, "stamp") if header is not None else None
    if stamp is None: stamp = _get(imu, "timestamp", _get(imu, "time"))
    if stamp is None: raise ValueError("IMU sample has no timestamp.")
    if hasattr(stamp, "toSec"): return float(stamp.toSec())
    if hasattr(stamp, "to_sec"): return float(stamp.to_sec())
    if isinstance(stamp, dict) and "secs" in stamp: return float(stamp["secs"]) + float(stamp.get("nsecs", 0)) * 1e-9
    return float(stamp)

def _imu_acc(imu: Any) -> np.ndarray: return _vector3(_get(imu, "linear_acceleration"))

def _imu_gyr(imu: Any) -> np.ndarray: return _vector3(_get(imu, "angular_velocity"))

def _hat(v: np.ndarray) -> np.ndarray:
    x, y, z = np.asarray(v, dtype=float)
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])

def _so3_exp(phi: np.ndarray) -> np.ndarray:
    phi = np.asarray(phi, dtype=float).reshape(3)
    theta = float(np.linalg.norm(phi))
    Phi = _hat(phi)
    if theta < 1e-8: return np.eye(3) + Phi + 0.5 * (Phi @ Phi)
    return (np.eye(3) + (np.sin(theta) / theta) * Phi + ((1.0 - np.cos(theta)) / (theta * theta)) * (Phi @ Phi))

def _rotation_matrix(rotation: Any) -> np.ndarray:
    if hasattr(rotation, "matrix"): rotation = rotation.matrix()
    arr = np.asarray(rotation, dtype=float)
    if arr.shape != (3, 3): raise ValueError("State rotation must be convertible to a 3x3 matrix.")
    return arr

def _state_vector(state: Any, name: str) -> np.ndarray: return np.asarray(getattr(state, name), dtype=float).reshape(3).copy()

def _set_state_vector(state: Any, name: str, value: np.ndarray) -> None:
    setattr(state, name, np.asarray(value, dtype=float).reshape(3).copy())

def _set_state_rotation(state: Any, value: np.ndarray) -> None:
    current = getattr(state, "rot", None)
    if hasattr(current, "matrix"):
        try:
            from scipy.spatial.transform import Rotation
            setattr(state, "rot", Rotation.from_matrix(value))
            return
        except Exception: pass
    setattr(state, "rot", np.asarray(value, dtype=float).copy())


def _cloud_array(cloud: Any) -> np.ndarray:
    if cloud is None: return np.empty((0, 8), dtype=float)
    if isinstance(cloud, np.ndarray):
        arr = np.asarray(cloud, dtype=float)
        if arr.size == 0: return np.empty((0, 8), dtype=float)
        if arr.ndim != 2 or arr.shape[1] < 8: raise ValueError("Point cloud must have at least 8 columns.")
        return arr[:, :8].copy()
    points = getattr(cloud, "points", cloud)
    rows = []
    for p in points:
        if isinstance(p, dict):
            rows.append([
                p["x"], p["y"], p["z"], p.get("intensity", 0.0),
                p.get("normal_x", 0.0), p.get("normal_y", 0.0),
                p.get("normal_z", 0.0), p.get("curvature", 0.0)
            ])
        else:
            rows.append([
                p.x, p.y, p.z, getattr(p, "intensity", 0.0),
                getattr(p, "normal_x", 0.0), getattr(p, "normal_y", 0.0),
                getattr(p, "normal_z", 0.0), getattr(p, "curvature", 0.0)
            ])
    return np.asarray(rows, dtype=float).reshape(-1, 8)


class ImuProcess:
    def __init__(self, process_noise_cov: Optional[np.ndarray] = None):
        self.Q = (
            np.asarray(process_noise_cov, dtype=float).copy()
            if process_noise_cov is not None
            else np.zeros((12, 12), dtype=float)
        )
        if self.Q.shape != (12, 12): raise ValueError("Process-noise covariance Q must be 12x12.")

        self.cov_acc = np.full(3, 0.1)
        self.cov_gyr = np.full(3, 0.1)
        self.cov_acc_scale = np.zeros(3)
        self.cov_gyr_scale = np.zeros(3)
        self.cov_bias_gyr = np.full(3, 0.0001)
        self.cov_bias_acc = np.full(3, 0.0001)

        self.first_lidar_time = 0.0
        self.cur_pcl_un_ = np.empty((0, 8), dtype=float)
        self.last_imu_ = None
        self.IMUpose: list[IMUPose] = []

        self.Lidar_R_wrt_IMU = np.eye(3)
        self.Lidar_T_wrt_IMU = np.zeros(3)

        self.mean_acc = np.array([0.0, 0.0, -1.0])
        self.mean_gyr = np.zeros(3)
        self.angvel_last = np.zeros(3)
        self.acc_s_last = np.zeros(3)

        self.start_timestamp_ = -1.0
        self.last_lidar_end_time_ = 0.0
        self.init_iter_num = 1
        self.b_first_frame_ = True
        self.imu_need_init_ = True

    def Reset(self) -> None:
        self.mean_acc = np.array([0.0, 0.0, -1.0])
        self.mean_gyr = np.zeros(3)
        self.angvel_last = np.zeros(3)
        self.imu_need_init_ = True
        self.start_timestamp_ = -1.0
        self.init_iter_num = 1
        self.IMUpose.clear()
        self.last_imu_ = None
        self.cur_pcl_un_ = np.empty((0, 8), dtype=float)

    def set_param(self, transl: np.ndarray, rot: np.ndarray, gyr: np.ndarray, acc: np.ndarray, gyr_bias: np.ndarray, acc_bias: np.ndarray,) -> None:
        self.Lidar_T_wrt_IMU = np.asarray(transl, dtype=float).reshape(3).copy()
        self.Lidar_R_wrt_IMU = np.asarray(rot, dtype=float).reshape(3, 3).copy()
        self.cov_gyr_scale = np.asarray(gyr, dtype=float).reshape(3).copy()
        self.cov_acc_scale = np.asarray(acc, dtype=float).reshape(3).copy()
        self.cov_bias_gyr = np.asarray(gyr_bias, dtype=float).reshape(3).copy()
        self.cov_bias_acc = np.asarray(acc_bias, dtype=float).reshape(3).copy()

    def _set_Q_diagonal_blocks(self) -> None:
        self.Q[0:3, 0:3] = np.diag(self.cov_gyr)
        self.Q[3:6, 3:6] = np.diag(self.cov_acc)
        self.Q[6:9, 6:9] = np.diag(self.cov_bias_gyr)
        self.Q[9:12, 9:12] = np.diag(self.cov_bias_acc)

    def IMU_init(self, meas: Any, kf_state: Any, N: int, init_P: np.ndarray):
        imu_samples = list(meas.imu)
        if not imu_samples: return N

        if self.b_first_frame_:
            self.Reset()
            N = 1
            self.b_first_frame_ = False
            self.mean_acc = _imu_acc(imu_samples[0])
            self.mean_gyr = _imu_gyr(imu_samples[0])
            self.first_lidar_time = float(meas.lidar_beg_time)

        for imu in imu_samples:
            cur_acc = _imu_acc(imu)
            cur_gyr = _imu_gyr(imu)
            self.mean_acc += (cur_acc - self.mean_acc) / N
            self.mean_gyr += (cur_gyr - self.mean_gyr) / N

            variance_weight = (N - 1.0) / (N * N)
            self.cov_acc = ( self.cov_acc * (N - 1.0) / N + (cur_acc - self.mean_acc) ** 2 * variance_weight)
            self.cov_gyr = ( self.cov_gyr * (N - 1.0) / N + (cur_gyr - self.mean_gyr) ** 2 * variance_weight)
            N += 1

        state = deepcopy(kf_state.get_x())
        norm_acc = float(np.linalg.norm(self.mean_acc))
        if norm_acc == 0.0: raise ValueError("Cannot initialise gravity: mean acceleration is zero.")

        _set_state_vector(state, "grav", -self.mean_acc / norm_acc * G_M_S2)
        _set_state_vector(state, "bg", self.mean_gyr)
        _set_state_vector(state, "offset_T_L_I", self.Lidar_T_wrt_IMU)
        setattr(state, "offset_R_L_I", self.Lidar_R_wrt_IMU.copy())

        kf_state.change_x(state)
        kf_state.change_P(np.asarray(init_P, dtype=float))
        self.last_imu_ = imu_samples[-1]
        return N

    def UndistortPcl( self, meas: Any, kf_state: Any, pcl_out: np.ndarray, extrinsic_est: bool) -> np.ndarray:
        imu_samples = list(meas.imu)
        if not imu_samples:return pcl_out.copy()
        if self.last_imu_ is None: raise RuntimeError("last_imu_ is empty; IMU initialisation must run first.")

        v_imu = [self.last_imu_] + imu_samples
        imu_end_time = _stamp_seconds(v_imu[-1])
        pcl_beg_time = float(meas.lidar_beg_time)
        pcl_end_time = float(meas.lidar_end_time)

        pcl = _cloud_array(pcl_out)
        if pcl.shape[0] == 0: return pcl
        pcl = pcl[np.argsort(pcl[:, 7], kind="stable")]

        imu_state = deepcopy(kf_state.get_x())
        self.IMUpose.clear()
        self.IMUpose.append(
            IMUPose( 0.0,self.acc_s_last.copy(), self.angvel_last.copy(), _state_vector(imu_state, "vel"), _state_vector(imu_state, "pos"), _rotation_matrix(imu_state.rot),))

        last_imu_end = self.last_lidar_end_time_
        mean_norm = float(np.linalg.norm(self.mean_acc))
        if mean_norm == 0.0: raise ValueError("mean_acc is zero; cannot scale IMU acceleration.")

        input_data = IMUInput( _imu_acc(imu_samples[-1]) * G_M_S2 / mean_norm, _imu_gyr(imu_samples[-1]),)
        dt = 0.0
        for idx in range(len(v_imu) - 1):
            head, tail = v_imu[idx], v_imu[idx + 1]
            head_t, tail_t = _stamp_seconds(head), _stamp_seconds(tail)

            if tail_t < last_imu_end: continue

            angvel_avr = 0.5 * (_imu_gyr(head) + _imu_gyr(tail))
            acc_avr = 0.5 * (_imu_acc(head) + _imu_acc(tail))

            acc_avr = acc_avr * G_M_S2 / mean_norm

            if head_t < last_imu_end: dt = tail_t - last_imu_end
            else: dt = tail_t - head_t

            input_data.acc = acc_avr.copy()
            input_data.gyro = angvel_avr.copy()
            self._set_Q_diagonal_blocks()

            kf_state.predict(dt, self.Q, input_data, extrinsic_est)
            imu_state = deepcopy(kf_state.get_x())

            self.angvel_last = _imu_gyr(tail) - _state_vector(imu_state, "bg")
            acc_s_last = _imu_acc(tail) * G_M_S2 / mean_norm
            self.acc_s_last = ( _rotation_matrix(imu_state.rot) @ (acc_s_last - _state_vector(imu_state, "ba")) + _state_vector(imu_state, "grav"))

            offset_t = tail_t - pcl_beg_time
            self.IMUpose.append(
                IMUPose(offset_t, self.acc_s_last.copy(), self.angvel_last.copy(), _state_vector(imu_state, "vel"), _state_vector(imu_state, "pos"), _rotation_matrix(imu_state.rot),))

        dt = pcl_end_time - imu_end_time
        if not np.isfinite(dt): raise ValueError("LiDAR end time and final IMU time must be finite.")
        if dt < -1e-9:
            raise ValueError(
                "Final IMU timestamp is later than the LiDAR scan end; "
                "check measurement synchronization."
            )
        dt = max(dt, 0.0)
        self._set_Q_diagonal_blocks()
        kf_state.predict(dt, self.Q, input_data, extrinsic_est)
        imu_state = deepcopy(kf_state.get_x())

        self.last_imu_ = imu_samples[-1]
        self.last_lidar_end_time_ = pcl_end_time

        if len(pcl) == 0 or len(self.IMUpose) < 2: return pcl

        point_index = len(pcl) - 1
        R_end = _rotation_matrix(imu_state.rot)
        p_end = _state_vector(imu_state, "pos")
        R_LI = np.asarray(getattr(imu_state, "offset_R_L_I"), dtype=float)
        if R_LI.shape != (3, 3): R_LI = _rotation_matrix(R_LI)
        t_LI = _state_vector(imu_state, "offset_T_L_I")

        for pose_index in range(len(self.IMUpose) - 1, 0, -1):
            head = self.IMUpose[pose_index - 1]
            tail = self.IMUpose[pose_index]

            R_head = head.rot
            vel_head = head.vel
            pos_head = head.pos
            acc_tail = tail.acc
            gyr_tail = tail.gyr

            while point_index >= 0:
                point_time = pcl[point_index, 7] / 1000.0
                if point_time <= head.offset_time: break

                dt_point = point_time - head.offset_time
                R_point = R_head @ _so3_exp(gyr_tail * dt_point)

                point_lidar = pcl[point_index, :3].copy()
                translation = ( pos_head + vel_head * dt_point + 0.5 * acc_tail * dt_point * dt_point - p_end)
                compensated = R_LI.T @ ( R_end.T @ (R_point @ (R_LI @ point_lidar + t_LI) + translation) - t_LI)
                pcl[point_index, :3] = compensated
                point_index -= 1

        return pcl

    def Process(self, meas: Any, kf_state: Any, cur_pcl_un_: Optional[np.ndarray], init_P: np.ndarray, extrinsic_est: bool,) -> Optional[np.ndarray]:
        if not meas.imu: return cur_pcl_un_
        if getattr(meas, "lidar", None) is None: raise ValueError("MeasureGroup.lidar must not be None.")

        if self.imu_need_init_:
            self.init_iter_num = self.IMU_init(meas, kf_state, self.init_iter_num, init_P)
            self.last_imu_ = list(meas.imu)[-1]

            if self.init_iter_num > MAX_INI_COUNT:
                mean_norm = float(np.linalg.norm(self.mean_acc))
                if mean_norm > 0.0: self.cov_acc *= (G_M_S2 / mean_norm) ** 2
                self.imu_need_init_ = False
                self.cov_acc = self.cov_acc_scale.copy()
                self.cov_gyr = self.cov_gyr_scale.copy()

            return cur_pcl_un_

        lidar_cloud = _cloud_array(meas.lidar)
        undistorted = self.UndistortPcl( meas, kf_state, lidar_cloud, extrinsic_est)
        self.cur_pcl_un_ = undistorted.copy()
        return undistorted
