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

class KDTree:
    def __init__(self, delete_param=0.5, balance_param=0.6, box_length=0.2):
        self.delete_criterion_param = delete_param
        self.balance_criterion_param = balance_param
        self.downsample_size = box_length
        self.points = np.empty((0, 3), dtype=float)
        self.tree = None
        self._size = 0
        self._rebuild_index()

    def _as_points(self, points):
        points = np.asarray(points, dtype=float)
        if points.size == 0: return np.empty((0, 3), dtype=float)
        if points.ndim == 1:points = points.reshape(1, -1)
        if points.ndim !=2 or points.shape[1] < 3:
            raise ValueError("Points must have at least x, y and z columns.")
        if not np.all(np.isfinite(points[:, :3])):
            raise ValueError("points coordinates must be finite.")
        return points.copy()

    def _rebuild_index(self):
        self._size = len(self.points)
        if self._size == 0:
            self.tree = None
            return
        xyz = self.points[:, :3]
        if SCIPY_AVAILABLE: self.tree = cKDTree(xyz)
        else : self.tree = None

    def _calc_dist(self, p1, p2):
        difference = np.asarray(p1)[:3] - np.asarray(p2)[:3]
        return float(np.dot(difference, difference))

    def _same_point(self, p1, p2):
        return (abs(p1[0] - p2[0]) < EPSS and abs(p1[1] - p2[1]) < EPSS and abs(p1[2] - p2[2]) < EPSS)

    def _points_inside_box(self, points, box):
        xyz = points[:, :3]
        return np.all((xyz >= box.vertex_min) & (xyz < box.vertex_max), axis=1)

    def Build(self, point_cloud):
        self.points = self._as_points(point_cloud)
        self._rebuild_index()

    def InitializeKDTree(self, delete_param=0.5, balance_param=0.7, box_length=0.2):
        self.delete_criterion_param = delete_param
        self.balance_criterion_param = balance_param
        self.downsample_size = box_length

    def size(self): return self._size
    def validnum(self): return self._size
    def tree_range(self):
        if self._size == 0:
            return BoxPointType(np.zeros(3), np.zeros(3))
        xyz = self.points[:, :3]
        return BoxPointType(np.min(xyz, axis=0), np.max(xyz, axis=0))

    def root_alpha(self): return 0.0, 0.0
    def Nearest_Search(self, point, k_nearest, Nearest_Points=None, Point_Distance=None, max_dist=np.inf):
        point = np.asarray(point, dtype=float)[:3]
        if k_nearest <=0 or self._size==0:
            neighbours = np.empty((0, self.points.shape[1]))
            distances = np.empty(0)
        else: 
            k = min(k_nearest, self._size)
            if SCIPY_AVAILABLE:
                distances, indices = self.tree.query(point, k=k, distance_upper_bound=max_dist)
                distances = np.atleast_1d(distances)
                indices = np.atleast_1d(indices)
                valid = (np.isfinite(distances) & (indices < self._size))
                distances = distances[valid]
                indices = indices[valid]
                neighbours = self.points[indices]
                distances = distances ** 2
            else:
                difference = self/self.points[:, :3] - point
                squared_distances = np.sum(difference ** 2, axis=1)
                valid = squared_distances <= max_dist ** 2
                indices = np.where(valid)[0]
                indices = indices[np.argsort(squared_distances[indices])][:k]
                neighbours = self.points[indices]
                distances = squared_distances[indices]

        if Nearest_Points is not None:
            Nearest_Points.clear()
            Nearest_Points.extend(neighbours.tolist())

        if Point_Distance is not None:
            Point_Distance.clear()
            Point_Distance.extend(distances.tolist())

        return neighbours, distances

    def Box_Search(self, Box_of_Point, Storage=None):

        if self._size == 0: result = np.empty((0, self.points.shape[1]))
        else:
            mask = self._point_inside_box(self.points, Box_of_Point)
            result = self.points[mask].copy()

        if Storage is not None:
            Storage.clear()
            Storage.extend(result.tolist())

        return result

    def Radius_Search(self, point, radius, Storage=None):
        point = np.asarray(point, dtype=float)[:3]
        if self._size == 0: result = np.empty((0, self.points.shape[1]))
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
        downsample_switch = (downsample_on and DOWNSAMPLE_SWITCH)

        added_count = 0
        if not downsample_switch:
            if self._size == 0: self.points = new_points.copy()
            else: self.points = np.vstack((self.points, new_points))
            added_count = len(new_points)

        else:
            voxel_size = self.downsample_size
            if voxel_size <= 0:raise ValueError("Downsample size must be positive.")

            for point in new_points:
                voxel_index = np.floor(point[:3] / voxel_size)
                voxel_min = voxel_index * voxel_size
                voxel_max = voxel_min + voxel_size

                box = BoxPointType(voxel_min, voxel_max)
                existing = self.Box_Search(box)
                voxel_center = (voxel_min + voxel_max) / 2.0
                selected_point = point.copy()
                min_dist = self._calc_dist(point,voxel_center)

                for existing_point in existing:
                    distance = self._calc_dist(existing_point, voxel_center)
                    if distance < min_dist:
                        min_dist = distance
                        selected_point = existing_point.copy()

                if len(existing) > 1 or self._same_point(point, selected_point):
                    if len(existing) > 0: self.Delete_Point_Boxes([box])
                    self.points = np.vstack((self.points, selected_point.reshape(1, -1)))
                    added_count += 1

        self._rebuild_index()

        return added_count

    def Delete_Points(self, PointToDel):
        points_to_delete = self._as_points(PointToDel)

        if self._size == 0: return
        keep_mask = np.ones(self._size, dtype=bool)

        for point in points_to_delete:
            difference = np.abs(self.points[:, :3] - point[:3])
            matches = np.all(difference < EPSS, axis=1)
            keep_mask[matches] = False

        self.points = self.points[keep_mask]
        self._rebuild_index()

    def Delete_Point_Boxes(self, BoxPoints):
        if self._size == 0: return 0
        delete_mask = np.zeros(self._size, dtype=bool)

        for box in BoxPoints:
            delete_mask |= self._point_inside_box(self.points, box)

        deleted_count = int(np.sum(delete_mask))
        self.points = self.points[~delete_mask]
        self._rebuild_index()

        return deleted_count

    def Add_Point_Boxes(self, BoxPoints): pass

    def acquire_removed_points(self, removed_points=None):
        if removed_points is not None: removed_points.clear()
        return np.empty((0, self.points.shape[1]))
