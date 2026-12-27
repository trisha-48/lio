from __future__ import annotations
import numpy as np
from common_lib import G_M_S2

def hat(v: np.ndarray) -> np.ndarray:
    x, y, z = np.asarray(v, dtype=float).reshape(3)
    return np.array([
        [0.0, -z, y],
        [z, 0.0, -x],
        [-y, x, 0.0],
    ])

class State:
    def __init__(self):
        self.pos = np.zeros(3)
        self.rot = np.eye(3)
        self.offset_R_L_I = np.eye(3)
        self.offset_T_L_I = np.zeros(3)
        self.vel = np.zeros(3)
        self.bg = np.zeros(3)
        self.ba = np.zeros(3)
        self.grav = np.array([0.0, 0.0, -G_M_S2])
        self.bv = np.zeros(3)

    def copy(self) -> "State":
        copied = State()
        for name in ("pos", "rot", "offset_R_L_I", "offset_T_L_I", "vel", "bg", "ba", "grav", "bv",):
            setattr(copied, name, np.asarray(getattr(self, name), dtype=float).copy())
        return copied


class IMUInput:
    def __init__(self, acc, gyro):
        self.acc = np.asarray(acc, dtype=float).reshape(3).copy()
        self.gyro = np.asarray(gyro, dtype=float).reshape(3).copy()

def _check_dim(dim: int) -> None:
    if dim not in (23, 24): raise ValueError("Eq-LIO supports 23D (S2 gravity) or 24D (3D gravity) error states.")

def process_noise_cov() -> np.ndarray:
    Q = np.zeros((12, 12))
    Q[0:3, 0:3] = 1e-4 * np.eye(3)
    Q[3:6, 3:6] = 1e-4 * np.eye(3)
    Q[6:9, 6:9] = 1e-5 * np.eye(3)
    Q[9:12, 9:12] = 1e-5 * np.eye(3)
    return Q


def get_f(state: State, imu: IMUInput, dim: int) -> np.ndarray:
    _check_dim(dim)
    res = np.zeros(dim)
    omega = np.asarray(imu.gyro, dtype=float).reshape(3) - state.bg
    acc_corrected = np.asarray(imu.acc, dtype=float).reshape(3) - state.ba
    R = np.asarray(state.rot, dtype=float).reshape(3, 3)
    res[0:3] = state.vel - R @ state.bv
    res[3:6] = omega
    res[12:15] = R @ acc_corrected + state.grav
    return res


def S2_Bx(vec: np.ndarray) -> np.ndarray:
    vec = np.asarray(vec, dtype=float).reshape(3)
    norm = float(np.linalg.norm(vec))
    if not np.isfinite(norm) or norm < 1e-10: raise ValueError("Gravity vector must be finite and non-zero for S2_Bx().")

    x, y, z = vec / norm
    denominator = 1.0 + z
    if abs(denominator) < 1e-10:
        raise ValueError(
            "The original Eq-LIO S2_Bx formula is singular at the negative-Z pole; "
            "the source manifold convention must be resolved before changing basis."
        )

    return np.array([
        [1.0 - x * x / denominator, -x * y / denominator],
        [-x * y / denominator, 1.0 - y * y / denominator],
        [-x, -y],
    ])


def df_dx(state: State, imu: IMUInput, dim: int, extrinsic_est: bool) -> np.ndarray:
    _check_dim(dim)
    F = np.zeros((dim, dim))
    F[0:3, 12:15] = np.eye(3)
    F[3:6, 15:18] = -np.eye(3)
    R = np.asarray(state.rot, dtype=float).reshape(3, 3)
    Xtmp = R @ (imu.gyro - state.bg)
    X = hat(Xtmp)
    Z = hat(R @ (-state.bv) + hat(state.pos) @ Xtmp + state.vel)

    if extrinsic_est:
        F[6:9, 6:9] = X
        F[9:12, 6:9] = Z
        F[9:12, 9:12] = X

    F[12:15, 3:6] = hat(state.grav)
    F[12:15, 18:21] = -np.eye(3)
    F[15:18, 15:18] = X

    Y = hat(R @ (imu.acc - state.ba) + hat(state.vel) @ Xtmp + state.grav)
    F[18:21, 15:18] = Y
    F[18:21, 18:21] = X

    F[0:3, 15:18] = -hat(state.pos)
    if dim == 23: F[12:15, 21:23] = -hat(state.grav) @ S2_Bx(state.grav)
    else: F[12:15, 21:24] = np.eye(3)   # dim == 24: gravity is represented as an ordinary 3D vector. 

    return F


def df_dw(state: State, imu: IMUInput, dim: int) -> np.ndarray:
    _check_dim(dim)
    G = np.zeros((dim, 12))
    R = np.asarray(state.rot, dtype=float).reshape(3, 3)

    G[0:3, 0:3] = hat(state.pos) @ R
    G[3:6, 0:3] = R
    G[12:15, 0:3] = hat(state.vel) @ R
    G[12:15, 3:6] = R
    G[15:18, 6:9] = -R
    G[18:21, 6:9] = -hat(state.vel) @ R
    G[18:21, 9:12] = -R
    return G
