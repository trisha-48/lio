import numpy as np

from common_lib import G_M_S2
# convert 3D vector into skew-symmetric matrix 
def hat(v):
   x, y, z = np.asarray(v, dtype=float)

   return np.array([
        [0.0, -z,   y],
        [z,    0.0, -x],
        [-y,   x,   0.0]
    ])

class State:
    def __init__(self):
        self.pos = np.zeros(3)
        self.rot = np.eye(3)

        self.vel = np.zeros(3)

        self.bg = np.zeros(3)
        self.ba = np.zeros(3)

        self.grav = np.array([0.0, 0.0, -G_M_S2])

        self.offset_R_L_I = np.eye(3)
        self.offset_T_L_I = np.zeros(3)

        self.bv = np.zeros(3)

class IMUInput:
    def __init__(self, acc, gyro):
        self.acc = np.asarray(acc, dtype=float)
        self.gyro = np.asarray(gyro, dtype=float)        

def process_noise_cov():

    Q = np.zeros((12, 12))

    Q[0:3, 0:3] = 0.0001 * np.eye(3) # Angular velocity measurement noise
    Q[3:6, 3:6] = 0.0001 * np.eye(3) # Linear acceleration measurement noise

    Q[6:9, 6:9] = 0.00001 * np.eye(3) # Gyroscope bias noise
    Q[9:12, 9:12] = 0.00001 * np.eye(3) # Accelerometer bias noise

    return Q

def get_f(state, imu, dim):
    res = np.zeros(dim)
    omega = imu.gyro - state.bg
    acc_corrected = imu.acc - state.ba
    a_inertial = state.rot @ acc_corrected
    a_virtual = state.rot @ state.bv

    res[0:3] = state.vel - a_virtual   
    res[3:6] = omega
    res[12:15] = a_inertial + state.grav

    return res

def S2_Bx(vec):
    vec = np.asarray(vec, dtype=float)
    norm = np.linalg.norm(vec)

    if norm < 1e-10:
        raise ValueError("Gravity vector cannot be zero")

    vec_norm = vec / norm    
    x, y, z = vec_norm
    denominator = 1.0 + z
    if abs(denominator) < 1e-10:
        raise ValueError(
            "Original S2_Bx formula is singular at the negative z pole. "
            "This needs a consistent alternative tangent basis."
        )
    
    Bx = np.array([
        [1 - x*x / (1 + z), -x*y / (1 + z)],
        [-x*y / (1 + z), 1 - y*y / (1 + z)],
        [-x, -y]
    ])
    return Bx 

def df_dx(state, imu, dim, extrinsic_est):
    F = np.zeros((dim, dim))
    F[0:3, 12:15] = np.eye(3) # Position - velocity
    F[3:6, 15:18] = -np.eye(3) # Orientation - gyroscope bias

    Xtmp = state.rot @ (imu.gyro - state.bg)
    X = hat(Xtmp)
    Z = hat( state.rot @ (-state.bv) + hat(state.pos)@Xtmp + state.vel) 

    if extrinsic_est:
        F[6:9, 6:9] = X # Extrinsic rotation - extrinsic rotation
        F[9:12, 6:9] = Z # Extrinsic translation - extrinsic rotation
        F[9:12, 9:12] = X  # Extrinsic translation - extrinsic translation

    F[12:15, 3:6] = hat(state.grav) # Velocity-orientation
    F[12:15, 18:21] = -np.eye(3) # Velocity - accelerometer bias
    F[15:18, 15:18] = X # Gyroscope bias - gyroscope bias

    Y = hat(state.rot @ (imu.acc - state.ba) + hat(state.vel) @ Xtmp + state.grav)

    F[18:21, 15:18] = Y # Accelerometer bias - gyroscope bias
    F[18:21, 18:21] = X # Accelerometer bias - accelerometer bias

    if dim == 23:
        F[0:3, 15:18] = -hat(state.pos)
        F[12:15, 21:23] = ( -hat(state.grav) @ S2_Bx(state.grav))

    elif dim == 24:
        F[0:3, 15:18] = -hat(state.pos)
        F[12:15, 21:24] = np.eye(3)

    return F

def df_dw(state, imu, dim):
    G = np.zeros((dim, 12))
    R = state.rot

    G[0:3, 0:3] = hat(state.pos) @ R # Position - angular velocity noise
    G[3:6, 0:3] = R # Orientation - angular velocity noise
    G[12:15, 0:3] = hat(state.vel) @ R # Velocity - angular velocity noise
    G[12:15, 3:6] = R # Velocity - acceleration noise
    G[15:18, 6:9] = -R # Gyroscope bias - gyroscope bias noise
    G[18:21, 6:9] = -hat(state.vel) @ R # Accelerometer bias - gyroscope bias noise
    G[18:21, 9:12] = -R # Accelerometer bias - accelerometer bias noise

    return G
