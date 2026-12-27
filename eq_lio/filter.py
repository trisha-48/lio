from copy import deepcopy
import numpy as np
from state_and_dynamics import(State, IMUInput, get_f, df_dx, df_dw, process_noise_cov, S2_Bx, hat)
from common_lib import(NUM_MATCH_POINTS, calc_dist, esti_plane)
EPSI = 0.001 

def exp_SO3(phi):
    theta = np.linalg.norm(phi)
    if theta < 1e-10: return np.eye(3) + hat(phi)
    A = np.sin(theta)/theta
    B = (1-np.cos(theta)) / theta**2
    return (np.eye(3) + A * hat(phi) + B*(hat(phi)@hat(phi)))

def log_SO3(R):
    cos_theta = np.clip((np.trace(R)-1)/2, -1.0, 1.0)
    theta = np.arccos(cos_theta)
    if theta < 1e-10: return np.zeros(3)
    return (
        theta / (2 * np.sin(theta))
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
    def __init__(self, dim=23):
        if dim not in (23, 24): raise ValueError("dim must be 23 (S2 gravity) or 24 (Euclidean gravity).")
        self.dim = int(dim)
        self.is_grav_S2 = (self.dim == 23)
        self.x = State()
        self.P = np.eye(self.dim, dtype=float)
        self._current_converge = True
        self._point_selected_surf = np.zeros(0, dtype=bool)

    def get_x(self): return deepcopy(self.x)

    def get_P(self): return self.P.copy()

    def change_x(self, input_state):
        required = ("pos", "rot", "offset_R_L_I", "offset_T_L_I", "vel", "bg", "ba", "grav", "bv")
        missing = [name for name in required if not hasattr(input_state, name)]
        if missing: raise TypeError(f"State is missing required fields: {missing}")
        self.x = deepcopy(input_state)

    def change_P(self, input_cov):
        covariance = np.asarray(input_cov, dtype=float)
        if covariance.shape != (self.dim, self.dim):
            raise ValueError(
                f"Covariance must have shape ({self.dim}, {self.dim}); "
                f"got {covariance.shape}."
            )
        if not np.all(np.isfinite(covariance)): raise ValueError("Covariance must contain only finite values.")
        self.P = 0.5 * (covariance + covariance.T)

    def propagate(self, x, f):
        x_new =State()
        x_new.pos = x.pos + f[0:3]
        x_new.rot = (x.rot @ exp_SO3(f[3:6]))
        x_new.offset_R_L_I = ( x.offset_R_L_I @ exp_SO3(f[6:9]))
        x_new.offset_T_L_I = (x.offset_T_L_I + f[9:12])
        x_new.vel = x.vel + f[12:15]
        x_new.bg = x.bg + f[15:18]
        x_new.ba = x.ba + f[18:21]

        if self.dim == 23: x_new.grav = (exp_SO3(S2_Bx(x.grav) @ f[21:23]) @ x.grav)
        elif self.dim in (24, 27): x_new.grav = x.grav +f[21:24]    

        if self.dim == 27: x_new.bv = x.bv + f[24:27]
        else: x_new.bv = x.bv.copy()
        return x_new

    def compensate(self, x, f, extrinsic_est):
        x_new = State()
        rot_error = exp_SO3(f[3:6])
        x_new.rot = rot_error @ x.rot
        x_new.pos = f[0:3] + rot_error @ x.pos
        x_new.vel = f[12:15] + rot_error @ x.vel
        offset_R_error = exp_SO3(f[6:9])

        if extrinsic_est:
            x_new.offset_R_L_I = (x.rot.T @ offset_R_error @ x.rot @ x.offset_R_L_I)
            x_new.offset_T_L_I = ( x_new.offset_R_L_I @ x.offset_R_L_I.T @ x.offset_T_L_I  + x.rot.T @ f[9:12] - x.rot.T @ (np.eye(3) - offset_R_error) @ x.pos)
        else:
            x_new.offset_R_L_I = x.offset_R_L_I.copy()
            x_new.offset_T_L_I = x.offset_T_L_I.copy()

        x_new.bg = ( x.bg + x.rot.T @ f[15:18])
        x_new.ba = ( x.ba + x.rot.T @ f[18:21] - x.rot.T @ hat(x.vel) @ f[15:18])

        if self.dim == 24: x_new.grav = x.grav + f[21:24]
        elif self.dim == 23: x_new.grav = (exp_SO3(S2_Bx(x.grav) @ f[21:23]) @ x.grav)
        else: x_new.grav = x.grav.copy()
        x_new.bv = x.bv.copy()
        return x_new

    def predict(self, dt, Q, imu, extrinsic_est):
        f = get_f(self.x, imu, self.dim)
        f_x = df_dx(self.x, imu, self.dim, extrinsic_est)
        f_w = df_dw(self.x, imu, self.dim)
        self.x = self.propagate(self.x, f * dt)
        F = np.eye(self.dim) + f_x * dt
        G = f_w * dt
        self.P = (F @ self.P @ F.T + G @ Q @ G.T)
        self.P = 0.5 * (self.P + self.P.T)

    def boxminus_grav_S2(self, grav1, grav2):
        v_sin = np.linalg.norm( hat(grav1) @ grav2)
        v_cos = np.dot(grav1, grav2)
        theta = np.arctan2(v_sin, v_cos)

        if v_sin < 1e-7:
            if abs(theta) > 1e-11: return np.array([np.pi, 0.0])
            return np.zeros(2)

        B_g = S2_Bx(grav2)
        return ( theta / v_sin * B_g.T @ hat(grav2) @ grav1)

    def boxminus(self, x1, x2, extrinsic_est):
        error = np.zeros(self.dim)
        rot_err = x1.rot @ x2.rot.T
        error[0:3] = ( x1.pos - rot_err @ x2.pos)
        error[3:6] = log_SO3(rot_err)

        if extrinsic_est:

            tmp = (x2.rot @ x1.offset_R_L_I @ x2.offset_R_L_I.T @ x2.rot.T)
            error[6:9] = log_SO3(tmp)
            error[9:12] = ((np.eye(3) - tmp) @ x2.pos  + x2.rot @ x1.offset_T_L_I - tmp @ x2.rot @ x2.offset_T_L_I)

        else:
            error[6:9] = log_SO3(x2.offset_R_L_I.T @ x1.offset_R_L_I)
            error[9:12] = (x1.offset_T_L_I - x2.offset_T_L_I)
        error[12:15] = ( x1.vel - rot_err @ x2.vel)
        error[15:18] = ( x2.rot @ (x1.bg - x2.bg))
        error[18:21] = (x2.rot @ (x1.ba - x2.ba) + hat(x2.vel) @ error[15:18])

        if self.dim == 24: error[21:24] = x1.grav - x2.grav
        elif self.dim == 23: error[21:23] = self.boxminus_grav_S2(x1.grav, x2.grav )
        return error

    #LiDAR 
    def h_share_model(self, feats_down_body, nearest_points, extrinsic_est, nearest_search=None, converge=None,):
        """Build LiDAR residuals, refreshing or reusing per-point neighbours.

        ``converge`` is explicit for parity with the source callback contract;
        when omitted, the filter's current iteration flag is used.
        """
        feats = np.asarray(feats_down_body, dtype=float)
        if feats.ndim != 2 or feats.shape[1] < 3: raise ValueError("feats_down_body must have shape (N, >=3).")

        num_features = len(feats)
        if nearest_points is None: nearest_points = []
        while len(nearest_points) < num_features: nearest_points.append(np.empty((0, 3), dtype=float))
        if len(nearest_points) > num_features: del nearest_points[num_features:]

        do_search = self._current_converge if converge is None else bool(converge)
        if self._point_selected_surf.size != num_features: self._point_selected_surf = np.ones(num_features, dtype=bool)

        selected_points = []
        selected_normals = []
        selected_residuals = []

        for i in range(num_features):
            point_body = feats[i, :3]
            # LiDAR -> IMU -> World
            point_I = (self.x.offset_R_L_I @ point_body + self.x.offset_T_L_I)
            point_world = (self.x.rot @ point_I + self.x.pos)

            neighbours = np.asarray(nearest_points[i], dtype=float).reshape(-1, 3)

            if do_search and nearest_search is not None:
                neighbours, distances = nearest_search(point_world, 5)
                neighbours = np.asarray(neighbours, dtype=float).reshape(-1, 3)
                nearest_points[i] = neighbours.copy()
                self._point_selected_surf[i] = (len(neighbours) >= 5 and len(distances) >= 5 and distances[4] <= 5)
            if not self._point_selected_surf[i]: continue
            if len(neighbours) < 5:
                self._point_selected_surf[i] = False
                continue
            self._point_selected_surf[i] = False
            plane = esti_plane(neighbours, threshold=0.1)
            if plane is None: continue

            plane = np.asarray(plane, dtype=float)
            normal = plane[:3]
            pd2 = (normal @ point_world + plane[3])
            s = (1 - 0.9 * abs(pd2) / np.sqrt(np.linalg.norm(point_body)))

            if s <= 0.9: continue

            self._point_selected_surf[i] = True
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

        # Construct measurement Jacobian
        for i in range(num_effective):
            point = selected_points[i]
            normal = selected_normals[i]
            point_I = ( self.x.offset_R_L_I @ point + self.x.offset_T_L_I)

            point_world = (self.x.rot @ point_I + self.x.pos)
            point_world_cross = hat(point_world)
            A = point_world_cross @ normal

            if extrinsic_est: data.h_x[i, :] = np.concatenate([normal, A, A, normal])
            else: data.h_x[i, :] = np.concatenate([normal, A, np.zeros(6)])
            data.h[i] = -selected_residuals[i]
        return data

    def update_iterated_dyn_share_modified(self, R, feats_down_body, nearest_points, maximum_iter, extrinsic_est, nearest_search=None):
        R = float(R)
        maximum_iter = int(maximum_iter)
        if not np.isfinite(R) or R <= 0.0: raise ValueError("LiDAR measurement variance R must be positive and finite.")
        if maximum_iter < 1: raise ValueError("maximum_iter must be at least 1.")
        if nearest_points is None: nearest_points = []

        x_propagated = deepcopy(self.x)
        P_propagated = self.P.copy()
        dx_new = np.zeros(self.dim)

        t = 0
        KH = np.zeros((self.dim, self.dim))
        last_valid_KH = None
        covariance_updated = False
        self._current_converge = True
        self._point_selected_surf = np.ones(len(np.asarray(feats_down_body)), dtype=bool)

        for i in range(-1, maximum_iter):
            dyn_share = DynamicShareData()
            dyn_share.converge = (True if i == -1 else self._current_converge)
            self._current_converge = dyn_share.converge
            dyn_share = self.h_share_model(feats_down_body, nearest_points, extrinsic_est, nearest_search=nearest_search, converge=self._current_converge,)
            if not dyn_share.valid: continue

            dx_new = self.boxminus(self.x, x_propagated, extrinsic_est)

            H = dyn_share.h_x
            HTH = np.zeros((self.dim, self.dim))
            HTH[0:12, 0:12] = H.T @ H
            P_inv = np.linalg.inv(self.P)
            K_front = np.linalg.inv(HTH / R + P_inv )
            K = (K_front[:, 0:12] @ H.T / R)
            KH = np.zeros((self.dim, self.dim))
            KH[:, :] = K @ H
            last_valid_KH = KH.copy()

            dx = (K @ dyn_share.h + (KH - np.eye(self.dim)) @ dx_new)

            self.x = self.compensate(self.x, dx, extrinsic_est)
            converged = bool(np.all(np.abs(dx) <= EPSI))
            self._current_converge = converged
            if converged: t += 1
            if not t and i == maximum_iter - 2:
                self._current_converge = True

            if t > 1 or i == maximum_iter - 1:
                self.P = (np.eye(self.dim) - KH) @ self.P
                self.P = 0.5 * (self.P + self.P.T)
                covariance_updated = True
                return
        if not covariance_updated and last_valid_KH is not None:
            self.P = (np.eye(self.dim) - last_valid_KH) @ self.P
            self.P = 0.5 * (self.P + self.P.T)

        return

   
        
