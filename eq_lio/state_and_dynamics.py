import numpy as np
from common_lib import G_M_S2

SUPPORTED_DIMS = (23, 24, 27)

def _vector3(value, name="vector"):
    result = np.asarray(value, dtype=float).reshape(-1)
    if result.shape != (3,): raise ValueError(f"{name} must contain exactly 3 elements.")
    return result.copy()

def hat(v):
    x, y, z = _vector3(v)
    return np.array([
        [0.0, -z,   y],
        [z,    0.0, -x],
        [-y,   x,   0.0]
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

    def copy(self):
        new_state = State()
        new_state.pos = self.pos.copy()
        new_state.rot = self.rot.copy()
        new_state.offset_R_L_I = self.offset_R_L_I.copy()
        new_state.offset_T_L_I = self.offset_T_L_I.copy()
        new_state.vel = self.vel.copy()
        new_state.bg = self.bg.copy()
        new_state.ba = self.ba.copy()
        new_state.grav = self.grav.copy()
        new_state.bv = self.bv.copy()

        return new_state


class IMUInput:
    def __init__(self, acc, gyro):
        self.acc = _vector3(acc, "acceleration")
        self.gyro = _vector3(gyro, "gyroscope measurement")


def process_noise_cov():
    Q = np.zeros((12, 12))

    Q[0:3, 0:3] = 0.0001 * np.eye(3)
    Q[3:6, 3:6] = 0.0001 * np.eye(3)
    Q[6:9, 6:9] = 0.00001 * np.eye(3)
    Q[9:12, 9:12] = 0.00001 * np.eye(3)

    return Q


def S2_Bx(vec):
    vec = _vector3(vec, "gravity vector")
    norm = np.linalg.norm(vec)
    if norm < 1e-10: raise ValueError("Gravity vector cannot be zero.")
    g = vec / norm
    x, y, z = g

    if 1.0 + z > 1e-8:
        return np.array([
            [1.0 - x*x / (1.0 + z), -x*y / (1.0 + z)],
            [-x*y / (1.0 + z), 1.0 - y*y / (1.0 + z)],
            [-x, -y]
        ])

    reference = np.array([1.0, 0.0, 0.0])
    b1 = np.cross(g, reference)
    b1_norm = np.linalg.norm(b1)

    if b1_norm < 1e-10:
        reference = np.array([0.0, 1.0, 0.0])
        b1 = np.cross(g, reference)
        b1_norm = np.linalg.norm(b1)

    b1 = b1 / b1_norm
    b2 = np.cross(g, b1)

    return np.column_stack((b1, b2))


def get_f(state, imu, dim):
    if dim not in SUPPORTED_DIMS: raise ValueError("Unsupported state dimension.")

    res = np.zeros(dim)
    omega = imu.gyro - state.bg
    acc_corrected = imu.acc - state.ba
    a_inertial = state.rot @ acc_corrected
    a_virtual = state.rot @ state.bv
    res[0:3] = state.vel - a_virtual
    res[3:6] = omega
    res[12:15] = a_inertial + state.grav

    return res


def df_dx(state, imu, dim, extrinsic_est):
    if dim not in SUPPORTED_DIMS: raise ValueError("Unsupported state dimension.")

    F = np.zeros((dim, dim))
    F[0:3, 12:15] = np.eye(3)       
    F[0:3, 15:18] = -hat(state.pos)
   
    F[3:6, 15:18] = -np.eye(3)    
    Xtmp = state.rot @ (imu.gyro - state.bg)
    X = hat(Xtmp)
    Z = hat(state.rot @ (-state.bv) + hat(state.pos) @ Xtmp + state.vel)

    if extrinsic_est:
        F[6:9, 6:9] = X
        F[9:12, 6:9] = Z
        F[9:12, 9:12] = X

    F[12:15, 3:6] = hat(state.grav)      
    F[12:15, 18:21] = -np.eye(3)

    F[15:18, 15:18] = X  
    Y = hat(state.rot @ (imu.acc - state.ba) + hat(state.vel) @ Xtmp + state.grav)   
    F[18:21, 15:18] = Y
    F[18:21, 18:21] = X

    if dim == 23:
        # Gravity represented on the 2D tangent space of S2.
        F[12:15, 21:23] = ( -hat(state.grav) @ S2_Bx(state.grav))

    elif dim == 24:
        # Gravity represented directly as a 3D vector.
        F[12:15, 21:24] = np.eye(3)

    elif dim == 27:
        # 27D state includes the additional bv variable.
        F[12:15, 21:24] = np.eye(3)
        F[0:3, 24:27] = -state.rot

    return F


def df_dw(state, imu, dim):
    if dim not in SUPPORTED_DIMS: raise ValueError("Unsupported state dimension.")

    G = np.zeros((dim, 12))
    R = state.rot

    G[0:3, 0:3] = hat(state.pos) @ R
    G[3:6, 0:3] = R
    G[12:15, 0:3] = hat(state.vel) @ R
    G[12:15, 3:6] = R
    G[15:18, 6:9] = -R
    G[18:21, 6:9] = -hat(state.vel) @ R
    G[18:21, 9:12] = -R

    return G
