import numpy as np

PI_M = 3.14159265358
G_M_S2 = 9.81
NUM_MATCH_POINTS = 5

class Pose6D:
    def __init__(self):
        self.offset_time = 0.0
        self.acc = np.zeros(3)
        self.gyr = np.zeros(3)
        self.vel = np.zeros(3)
        self.pos = np.zeros(3)
        self.rot = np.eye(3).flatten()

class MeasureGroup:
    def __init__(self):
        self.lidar_beg_time = 0.0
        self.lidar_end_time = 0.0
        self.lidar = np.empty((0, 8))
        self.imu = []

def set_pose6d(t, acc, gyro, vel, pos, R):
    pose = Pose6D()
    pose.offset_time = t
    pose.acc = np.asarray(acc, dtype=float).reshape(3)
    pose.gyr = np.asarray(gyro, dtype=float).reshape(3)
    pose.vel = np.asarray(vel, dtype=float).reshape(3)
    pose.pos = np.asarray(pos, dtype=float).reshape(3)
    R = np.asarray(R, dtype=float).reshape(3, 3)
    pose.rot = R.flatten()
    return pose


def calc_dist(p1, p2):
    p1 = np.asarray(p1, dtype=float)
    p2 = np.asarray(p2, dtype=float)
    if p1.size < 3 or p2.size < 3: raise ValueError("Both points must contain at least 3 coordinates.")
    p1 = p1[:3]
    p2 = p2[:3]
    return np.sum((p1 - p2) ** 2)


def esti_plane(points, threshold=0.1):
    points = np.asarray(points, dtype=float)
    if (points.ndim != 2 or points.shape[0] < NUM_MATCH_POINTS or points.shape[1] < 3): return None
    points = points[:NUM_MATCH_POINTS, :3]
    if not np.all(np.isfinite(points)): return None
    A = points
    b = -np.ones(NUM_MATCH_POINTS)

    try: normvec, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    except np.linalg.LinAlgError: return None

    if not np.all(np.isfinite(normvec)): return None
    n = np.linalg.norm(normvec)
    if not np.isfinite(n) or n < 1e-10: return None

    plane = np.zeros(4)
    plane[:3] = normvec / n
    plane[3] = 1.0 / n
    distances = np.abs(points @ plane[:3] + plane[3])

    if not np.all(np.isfinite(distances)): return None
    if np.any(distances > threshold): return None

    return plane
