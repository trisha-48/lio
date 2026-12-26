import numpy as np

try:
    from scipy.spatial import cKDTree
    SCIPY_AVAILABLE = True
except ImportError:
    cKDTree = None
    SCIPY_AVAILABLE = False


EPSS = 1e-6
MINIMAL_UNBALANCED_TREE_SIZE = 10
MULTI_THREAD_REBUILD_POINT_NUM = 1500
DOWNSAMPLE_SWITCH = True


class BoxPointType:
    def __init__(self, vertex_min, vertex_max):
        self.vertex_min = np.asarray(vertex_min, dtype=float).reshape(3)
        self.vertex_max = np.asarray(vertex_max, dtype=float).reshape(3)

        if not np.all(np.isfinite(self.vertex_min)) or not np.all(np.isfinite(self.vertex_max)):
            raise ValueError("Box boundaries must contain finite coordinates.")
        if np.any(self.vertex_min > self.vertex_max):
            raise ValueError("Each minimum box coordinate must be <= its maximum.")


class KDTree:
    def __init__(self, delete_param=0.5, balance_param=0.6, box_length=0.2):
        self.delete_criterion_param = float(delete_param)
        self.balance_criterion_param = float(balance_param)
        self.downsample_size = float(box_length)

        if self.downsample_size <= 0: raise ValueError("Downsample size must be positive.")

        self.points = np.empty((0, 3), dtype=float)
        self.tree = None
        self._size = 0
        self._rebuild_index()

    def _as_points(self, points):
        points = np.asarray(points, dtype=float)

        if points.size == 0:
            width = self.points.shape[1] if hasattr(self, "points") else 3
            return np.empty((0, width), dtype=float)

        if points.ndim == 1: points = points.reshape(1, -1)
        if points.ndim != 2 or points.shape[1] < 3: raise ValueError("Points must have at least x, y and z columns.")
        if not np.all(np.isfinite(points[:, :3])): raise ValueError("Point coordinates must be finite.")

        return points.copy()

    def _check_compatible_width(self, points):
        if len(self.points) and len(points) and points.shape[1] != self.points.shape[1]:
            raise ValueError("New points must have the same number of columns as the existing cloud.")

    def _rebuild_index(self):
        self._size = len(self.points)

        if self._size == 0:
            self.tree = None
            return

        xyz = self.points[:, :3]

        if SCIPY_AVAILABLE:self.tree = cKDTree(xyz)
        else: self.tree = None

    @staticmethod
    def _calc_dist(p1, p2):
        difference = np.asarray(p1, dtype=float)[:3] - np.asarray(p2, dtype=float)[:3]
        return float(np.dot(difference, difference))

    @staticmethod
    def _same_point(p1, p2): return bool(np.all(np.abs(np.asarray(p1)[:3] - np.asarray(p2)[:3]) < EPSS))

    @staticmethod
    def _points_inside_box(points, box):
        if len(points) == 0: return np.zeros(0, dtype=bool)

        xyz = points[:, :3]
        return np.all((xyz >= box.vertex_min) & (xyz < box.vertex_max), axis=1,)

    def Build(self, point_cloud):
        new_points = self._as_points(point_cloud)
        self.points = new_points
        self._rebuild_index()

    def InitializeKDTree(self, delete_param=0.5, balance_param=0.7, box_length=0.2):
        box_length = float(box_length)
        if box_length <= 0: raise ValueError("Downsample size must be positive.")
        self.delete_criterion_param = float(delete_param)
        self.balance_criterion_param = float(balance_param)
        self.downsample_size = box_length

    def size(self): return self._size

    def validnum(self): return self._size

    def tree_range(self):
        if len(self.points) == 0: return BoxPointType(np.zeros(3), np.zeros(3))
        xyz = self.points[:, :3]
        return BoxPointType(np.min(xyz, axis=0), np.max(xyz, axis=0),)

    def root_alpha(self): return 0.0, 0.0

    def Nearest_Search(self, point, k_nearest, Nearest_Points=None, Point_Distance=None, max_dist=np.inf,):
        point = np.asarray(point, dtype=float).reshape(-1)[:3]
        if point.size != 3 or not np.all(np.isfinite(point)): raise ValueError("Query point must contain three finite coordinates.")
        if int(k_nearest) != k_nearest: raise ValueError("k_nearest must be an integer.")
        k_nearest = int(k_nearest)
        max_dist = float(max_dist)
        if max_dist < 0: raise ValueError("max_dist must be non-negative.")

        if k_nearest <= 0 or len(self.points) == 0:
            neighbours = np.empty((0, self.points.shape[1]), dtype=float)
            distances = np.empty(0, dtype=float)
        else:
            k = min(k_nearest, len(self.points))
            if SCIPY_AVAILABLE:
                distances, indices = self.tree.query(point, k=k, distance_upper_bound=max_dist,)
                distances = np.atleast_1d(distances)
                indices = np.atleast_1d(indices)
                valid = np.isfinite(distances) & (indices < len(self.points))
                distances = distances[valid]
                indices = indices[valid]
                neighbours = self.points[indices].copy()
                distances = distances ** 2
            else:
                difference = self.points[:, :3] - point
                squared_distances = np.sum(difference ** 2, axis=1)
                valid = squared_distances <= max_dist ** 2
                indices = np.where(valid)[0]
                indices = indices[np.argsort(squared_distances[indices])[:k]]
                neighbours = self.points[indices].copy()
                distances = squared_distances[indices]

        if Nearest_Points is not None:
            Nearest_Points.clear()
            Nearest_Points.extend(neighbours.tolist())

        if Point_Distance is not None:
            Point_Distance.clear()
            Point_Distance.extend(distances.tolist())

        return neighbours, distances

    def Box_Search(self, Box_of_Point, Storage=None):
        if len(self.points) == 0: result = np.empty((0, self.points.shape[1]), dtype=float)
        else:
            mask = self._points_inside_box(self.points, Box_of_Point)
            result = self.points[mask].copy()
        if Storage is not None:
            Storage.clear()
            Storage.extend(result.tolist())

        return result

    def Radius_Search(self, point, radius, Storage=None):
        point = np.asarray(point, dtype=float).reshape(-1)[:3]
        radius = float(radius)
        if point.size != 3 or not np.all(np.isfinite(point)): raise ValueError("Query point must contain three finite coordinates.")
        if radius < 0: raise ValueError("Radius must be non-negative.")
        if len(self.points) == 0: result = np.empty((0, self.points.shape[1]), dtype=float)
        else:
            difference = self.points[:, :3] - point
            squared_distances = np.sum(difference ** 2, axis=1)
            result = self.points[squared_distances <= radius ** 2].copy()
        if Storage is not None:
            Storage.clear()
            Storage.extend(result.tolist())

        return result

    def Add_Points(self, PointToAdd, downsample_on=False):
        new_points = self._as_points(PointToAdd)
        if len(new_points) == 0: return 0
        self._check_compatible_width(new_points)
        downsample_switch = bool(downsample_on and DOWNSAMPLE_SWITCH)

        if not downsample_switch:
            if len(self.points) == 0: self.points = new_points.copy()
            else: self.points = np.vstack((self.points, new_points))
            self._rebuild_index()
            return len(new_points)

        voxel_size = self.downsample_size
        if voxel_size <= 0: raise ValueError("Downsample size must be positive.")
        if len(self.points) == 0: self.points = np.empty((0, new_points.shape[1]), dtype=float)
        added_count = 0

        for point in new_points:
            voxel_index = np.floor(point[:3] / voxel_size)
            voxel_min = voxel_index * voxel_size
            voxel_max = voxel_min + voxel_size
            box = BoxPointType(voxel_min, voxel_max)
            existing = self.Box_Search(box)
            voxel_center = (voxel_min + voxel_max) / 2.0
            selected_point = point.copy()
            min_dist = self._calc_dist(point, voxel_center)

            for existing_point in existing:
                distance = self._calc_dist(existing_point, voxel_center)
                if distance < min_dist:
                    min_dist = distance
                    selected_point = existing_point.copy()

            if len(existing) == 0:
                self.points = np.vstack((self.points, point.reshape(1, -1)))
                added_count += 1
            elif len(existing) > 1 or not self._same_point(selected_point, existing[0]):
                inside_mask = self._points_inside_box(self.points, box)
                self.points = self.points[~inside_mask]
                self.points = np.vstack((self.points, selected_point.reshape(1, -1)))
                added_count += 1

        self._rebuild_index()
        return added_count

    def Delete_Points(self, PointToDel):
        points_to_delete = self._as_points(PointToDel)
        if len(self.points) == 0 or len(points_to_delete) == 0: return
        keep_mask = np.ones(len(self.points), dtype=bool)
        for point in points_to_delete:
            difference = np.abs(self.points[:, :3] - point[:3])
            matches = np.all(difference < EPSS, axis=1)
            keep_mask[matches] = False
        self.points = self.points[keep_mask]
        self._rebuild_index()

    def Delete_Point_Boxes(self, BoxPoints):
        if len(self.points) == 0: return 0
        delete_mask = np.zeros(len(self.points), dtype=bool)
        for box in BoxPoints: delete_mask |= self._points_inside_box(self.points, box)
        deleted_count = int(np.sum(delete_mask))
        if deleted_count:
            self.points = self.points[~delete_mask]
            self._rebuild_index()
        return deleted_count

    def Add_Point_Boxes(self, BoxPoints): return None

    def acquire_removed_points(self, removed_points=None):
        if removed_points is not None: removed_points.clear()
        return np.empty((0, self.points.shape[1]), dtype=float)
