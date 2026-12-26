import numpy as np
from state_and_dynamics import (State, get_f, df_dx, df_dw, S2_Bx, hat)
from common_lib import NUM_MATCH_POINTS, esti_plane

EPSI = 0.001

def exp_SO3(phi):
    phi = np.asarray(phi, dtype=float).reshape(3)
    theta = np.linalg.norm(phi)
    phi_hat = hat(phi)
    if theta < 1e-10: return ( np.eye(3) + phi_hat + 0.5 * (phi_hat @ phi_hat))
    A = np.sin(theta) / theta
    B = (1.0 - np.cos(theta)) / (theta ** 2)
    return ( np.eye(3) + A * phi_hat + B * (phi_hat @ phi_hat))

def log_SO3(R):
    R = np.asarray(R, dtype=float).reshape(3, 3)
    cos_theta = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    theta = np.arccos(cos_theta)
    if theta < 1e-10: return np.zeros(3)
    if np.pi - theta < 1e-6:
        axis = np.sqrt(np.maximum((np.diag(R) + 1.0) / 2.0, 0.0))
        largest = np.argmax(axis)
        if axis[largest] < 1e-10: raise ValueError("Could not determine rotation axis near pi.")
        if largest == 0:
            axis[1] = np.copysign(axis[1], R[0, 1] + R[1, 0])
            axis[2] = np.copysign(axis[2], R[0, 2] + R[2, 0])
        elif largest == 1:
            axis[0] = np.copysign(axis[0], R[0, 1] + R[1, 0])
            axis[2] = np.copysign(axis[2], R[1, 2] + R[2, 1])
        else:
            axis[0] = np.copysign(axis[0], R[0, 2] + R[2, 0])
            axis[1] = np.copysign(axis[1], R[1, 2] + R[2, 1])

        axis_norm = np.linalg.norm(axis)
        if axis_norm < 1e-10:raise ValueError("Invalid rotation axis near pi.")
        return theta * axis / axis_norm
    return (
        theta / (2.0 * np.sin(theta))
        * np.array([
            R[2, 1] - R[1, 2],
            R[0, 2] - R[2, 0],
            R[1, 0] - R[0, 1]
        ])
    )

class DynamicShareData:
    def __init__(self):
        self.valid = True
        self.converge = True
        self.h = np.zeros(0)
        self.h_x = np.zeros((0, 12))

class ESEKF:
    def __init__(self, dim=24):
        if dim not in (23, 24, 27): raise ValueError("Supported state dimensions are 23, 24 and 27.")
        self.dim = dim
        self.is_grav_S2 = (dim == 23)
        self.x = State()
        self.P = np.eye(dim)
        self._current_converge = True

    def get_x(self): return self.x.copy()

    def get_P(self): return self.P.copy()

    def change_x(self, input_state):
        if not isinstance(input_state, State): raise TypeError("input_state must be a State object.")
        self.x = input_state.copy()

    def change_P(self, input_cov):
        input_cov = np.asarray(input_cov, dtype=float)
        if input_cov.shape != (self.dim, self.dim): raise ValueError("Covariance matrix has an incorrect shape.")
        self.P = input_cov.copy()

    def propagate(self, x, f):
        f = np.asarray(f, dtype=float).reshape(self.dim)
        x_new = State()
        x_new.pos = x.pos + f[0:3]
        x_new.rot = (x.rot @ exp_SO3(f[3:6]))
        x_new.offset_R_L_I = (x.offset_R_L_I @ exp_SO3(f[6:9]))
        x_new.offset_T_L_I = (x.offset_T_L_I + f[9:12])
        x_new.vel = x.vel + f[12:15]
        x_new.bg = x.bg + f[15:18]
        x_new.ba = x.ba + f[18:21]
        x_new.grav = x.grav.copy()
        if self.dim == 27: x_new.bv = x.bv + f[24:27]
        else: x_new.bv = x.bv.copy()
        return x_new

    def compensate(self, x, f, extrinsic_est):
        f = np.asarray(f, dtype=float).reshape(self.dim)
        x_new = State()
        rot_error = exp_SO3(f[3:6])
        x_new.rot = rot_error @ x.rot
        x_new.pos = (f[0:3] + rot_error @ x.pos)
        x_new.vel = (f[12:15] + rot_error @ x.vel)
        offset_R_error = exp_SO3(f[6:9])

        if extrinsic_est:
            x_new.offset_R_L_I = (x.rot.T @ offset_R_error @ x.rot @ x.offset_R_L_I)
            x_new.offset_T_L_I = (x_new.offset_R_L_I @ x.offset_R_L_I.T @ x.offset_T_L_I + x.rot.T @ f[9:12] - x.rot.T @ (np.eye(3) - offset_R_error) @ x.pos)
        else:
            x_new.offset_R_L_I = (x.offset_R_L_I.copy())
            x_new.offset_T_L_I = (x.offset_T_L_I.copy())

        x_new.bg = (x.bg + x.rot.T @ f[15:18])
        x_new.ba = (x.ba + x.rot.T @ f[18:21] - x.rot.T @ hat(x.vel) @ f[15:18])
        if self.dim == 24:
            x_new.grav = (x.grav + f[21:24])
        elif self.dim == 23:
            gravity_increment = (S2_Bx(x.grav) @ f[21:23])
            x_new.grav = (exp_SO3(gravity_increment) @ x.grav)
        else: x_new.grav = x.grav.copy()

        x_new.bv = x.bv.copy()
        return x_new

    def predict(self, dt, Q, imu, extrinsic_est):
        if dt < 0: raise ValueError("dt cannot be negative.")
        Q = np.asarray(Q, dtype=float)
        if Q.shape != (12, 12): raise ValueError("Process noise covariance Q must be 12 x 12.")
        f = get_f(self.x, imu, self.dim)
        f_x = df_dx(self.x, imu, self.dim, extrinsic_est)
        f_w = df_dw(self.x, imu, self.dim)
        self.x = self.propagate(self.x, f * dt)
        F = (np.eye(self.dim) + f_x * dt)
        G = f_w * dt
        self.P = ( F @ self.P @ F.T + G @ Q @ G.T)
        self.P = 0.5 * (self.P + self.P.T)

    def boxminus_grav_S2(self, grav1, grav2):
        v_sin = np.linalg.norm(hat(grav1) @ grav2)
        v_cos = np.dot(grav1, grav2)
        theta = np.arctan2(v_sin, v_cos)
        if v_sin < 1e-7:
            if abs(theta) > 1e-11: return np.array([np.pi, 0.0])
            return np.zeros(2)
        B_g = S2_Bx(grav2)
        return (theta / v_sin * B_g.T @ hat(grav2) @ grav1)

    def boxminus(self, x1, x2, extrinsic_est):
        error = np.zeros(self.dim)
        rot_err = x1.rot @ x2.rot.T
        error[0:3] = (x1.pos - rot_err @ x2.pos)
        error[3:6] = log_SO3(rot_err)
        error[6:9] = log_SO3(x2.offset_R_L_I.T @ x1.offset_R_L_I)
        error[9:12] = (x1.offset_T_L_I - x2.offset_T_L_I)
        error[12:15] = (x1.vel - rot_err @ x2.vel)
        error[15:18] = (x2.rot @ (x1.bg - x2.bg))
        error[18:21] = (x2.rot @ (x1.ba - x2.ba) + hat(x2.vel) @ error[15:18])
        if self.dim == 24:error[21:24] = (x1.grav - x2.grav)
        elif self.dim == 23: error[21:23] = self.boxminus_grav_S2(x1.grav, x2.grav)
        return error

    def h_share_model(self, feats_down_body, nearest_points, extrinsic_est, nearest_search=None, converge=True):
        feats = np.asarray(feats_down_body, dtype=float)
        if feats.ndim != 2 or feats.shape[1] < 3: raise ValueError("LiDAR features must have shape (N, 3) or (N, >=3).")
        num_features = len(feats)
        if nearest_search is None:
            if len(nearest_points) != num_features:
                raise ValueError("nearest_points must contain one entry per feature when nearest_search is not provided.")
        else:
            if not isinstance(nearest_points, list):
                raise TypeError("nearest_points must be a mutable list when nearest_search is provided.")
            if len(nearest_points) == 0: nearest_points.extend([None] * num_features)
            elif len(nearest_points) != num_features:
                raise ValueError("nearest_points must either be empty or contain one entry per feature.")
        selected_points = []
        selected_normals = []
        selected_residuals = []

        for i in range(num_features):
            point_body = feats[i, :3]
            # LiDAR frame -> IMU frame.
            point_I = (self.x.offset_R_L_I @ point_body + self.x.offset_T_L_I)
            # IMU frame -> World frame.
            point_world = (self.x.rot @ point_I + self.x.pos)

            cached_neighbours = nearest_points[i]
            needs_search = (nearest_search is not None and (converge or cached_neighbours is None))

            if needs_search:
                neighbours, distances = nearest_search(point_world, NUM_MATCH_POINTS)
                neighbours = np.asarray(neighbours, dtype=float)
                distances = np.asarray(distances, dtype=float).reshape(-1)
                if len(neighbours) < NUM_MATCH_POINTS: continue
                if len(distances) < NUM_MATCH_POINTS: continue
                if distances[NUM_MATCH_POINTS - 1] > 5: continue
                nearest_points[i] = neighbours

            else:
                if cached_neighbours is None:
                    raise ValueError("No cached correspondences are available for this feature, and nearest-neighbour search cannot be performed.")
                neighbours = np.asarray(cached_neighbours, dtype=float)
                if len(neighbours) < NUM_MATCH_POINTS: continue

            plane = esti_plane(neighbours, threshold=0.1)
            if plane is None: continue
            plane = np.asarray(plane, dtype=float).reshape(-1)
            if len(plane) < 4: continue
            normal = plane[:3]
            if not np.all(np.isfinite(normal)): continue

            pd2 = (normal @ point_world + plane[3])
            point_norm = np.linalg.norm(point_body)
            if point_norm < 1e-10: continue

            s = (1.0 - 0.9 * abs(pd2) / np.sqrt(point_norm))
            if s <= 0.9: continue
            selected_points.append(point_body)
            selected_normals.append(normal)
            selected_residuals.append(pd2)

        num_effective = len(selected_points)
        data = DynamicShareData()
        if num_effective < 1:
            data.valid = False
            return data
        data.h_x = np.zeros((num_effective, 12))
        data.h = np.zeros(num_effective)

        for i in range(num_effective):
            point = selected_points[i]
            normal = selected_normals[i]
            point_I = (self.x.offset_R_L_I @ point + self.x.offset_T_L_I)
            point_world = (self.x.rot @ point_I + self.x.pos)
            point_world_cross = hat(point_world)
            A = point_world_cross @ normal

            if extrinsic_est: data.h_x[i, :] = np.concatenate([normal, A, A, normal])
            else: data.h_x[i, :] = np.concatenate([normal, A, np.zeros(6)])

            data.h[i] = -selected_residuals[i]

        return data

    def update_iterated_dyn_share_modified(self, R, feats_down_body, nearest_points, maximum_iter, extrinsic_est, nearest_search=None):
        if R <= 0: raise ValueError("Measurement noise R must be positive.")
        if maximum_iter < 1: raise ValueError("maximum_iter must be at least 1.")
        if nearest_search is not None:
            if not isinstance(nearest_points, list):
                raise TypeError("nearest_points must be a mutable list when nearest_search is provided.")
            nearest_points.clear()

        x_propagated = self.x.copy()
        dx_new = np.zeros(self.dim)
        t = 0
        KH = np.zeros((self.dim, self.dim))
        last_valid_KH = None
        identity = np.eye(self.dim)
        for i in range(-1, maximum_iter):
            dyn_share = self.h_share_model(feats_down_body, nearest_points, extrinsic_est, nearest_search=nearest_search, converge=self._current_converge)
            if not dyn_share.valid:continue
            dx_new = self.boxminus(self.x, x_propagated, extrinsic_est)
            H = dyn_share.h_x
            HTH = np.zeros((self.dim, self.dim))
            HTH[0:12, 0:12] = H.T @ H
            P_inv = np.linalg.solve(self.P, identity)
            K_front_matrix = (HTH / R + P_inv)
            K_front = np.linalg.solve(K_front_matrix, identity)
            K = (K_front[:, 0:12] @ H.T / R)
            KH = K @ H
            last_valid_KH = KH.copy()
            dx = (K @ dyn_share.h + (KH - identity) @ dx_new)
            self.x = self.compensate(self.x, dx, extrinsic_est)
            converged = np.all(np.abs(dx) <= EPSI)
            self._current_converge = bool(converged)
            if converged: t += 1
            if not t and i == maximum_iter - 2: self._current_converge = True
            if t > 1 or i == maximum_iter - 1:
                self.P = ((identity - KH) @ self.P)
                self.P = (0.5 * (self.P + self.P.T))
                return
        if last_valid_KH is not None:
            self.P = ((identity - last_valid_KH) @ self.P)
            self.P = (0.5 * (self.P + self.P.T))

        return
