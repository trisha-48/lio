
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Iterable, Optional
import math
import numpy as np

class LID_TYPE(IntEnum):
    AVIA = 1
    VELO16 = 2
    OUST64 = 3
    RS32 = 4

class TIME_UNIT(IntEnum):
    SEC = 0
    MS = 1
    US = 2
    NS = 3

class Feature(IntEnum):
    Nor = 0
    Poss_Plane = 1
    Real_Plane = 2
    Edge_Jump = 3
    Edge_Plane = 4
    Wire = 5
    ZeroPoint = 6

class Surround(IntEnum):
    Prev = 0
    Next = 1

class E_jump(IntEnum):
    Nr_nor = 0
    Nr_zero = 1
    Nr_180 = 2
    Nr_inf = 3
    Nr_blind = 4

X, Y, Z, INTENSITY = 0, 1, 2, 3
NORMAL_X, NORMAL_Y, NORMAL_Z, CURVATURE = 4, 5, 6, 7
POINT_WIDTH = 8

def empty_cloud() -> np.ndarray: return np.empty((0, POINT_WIDTH), dtype=np.float64)

def point_row(x, y, z, intensity=0.0, curvature=0.0, normal_x=0.0, normal_y=0.0, normal_z=0.0) -> np.ndarray:
    return np.array([x, y, z, intensity, normal_x, normal_y, normal_z, curvature], dtype=np.float64)

def _get(record: Any, name: str, default=None):
    if isinstance(record, dict): return record.get(name, default)
    names = getattr(getattr(record, "dtype", None), "names", None)
    if names and name in names: return record[name]
    return getattr(record, name, default)

def _records(points: Iterable[Any]) -> list:
    if isinstance(points, np.ndarray) and points.ndim == 0: return [points.item()]
    return list(points)

def _xyz_range2(p: np.ndarray) -> float: return float(np.dot(p[:3], p[:3]))


@dataclass
class OrgType:
    range: float = 0.0
    dista: float = 0.0
    angle: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=float))
    intersect: float = 2.0
    edj: list = field(default_factory=lambda: [E_jump.Nr_nor, E_jump.Nr_nor])
    ftype: Feature = Feature.Nor


class Preprocess:
   
    def __init__(self, disB: Optional[float] = None):
        self.feature_enabled = False
        self.lidar_type = LID_TYPE.AVIA
        self.blind = 0.01
        self.point_filter_num = 1

        self.inf_bound = 10.0
        self.N_SCANS = 6
        self.SCAN_RATE = 10
        self.group_size = 8
        self.disA = 0.1                 # C++ first sets 0.01, then overwrites it
        self.disB = disB
        self.p2l_ratio = 225.0
        self.limit_maxmid = 6.25
        self.limit_midmin = 6.25
        self.limit_maxmin = 3.24
        self.jump_up_limit = math.cos(math.radians(170.0))
        self.jump_down_limit = math.cos(math.radians(8.0))
        self.cos160 = math.cos(math.radians(160.0))
        self.edgea = 2.0
        self.edgeb = 0.1
        self.smallp_intersect = math.cos(math.radians(172.5))
        self.smallp_ratio = 1.2

        self.time_unit = TIME_UNIT.MS
        self.time_unit_scale = 1.0
        self.given_offset_time = False

        self.pl_full = empty_cloud()
        self.pl_corn = empty_cloud()
        self.pl_surf = empty_cloud()
        self.pl_buff = [[] for _ in range(128)]
        self.typess = [[] for _ in range(128)]

        self.vx = self.vy = self.vz = 0.0

    #  public API 
    def set(self, feat_en: bool, lid_type: int, bld: float, pfilt_num: int):
        if pfilt_num <= 0: raise ValueError("point_filter_num must be a positive integer")
        self.feature_enabled = bool(feat_en)
        self.lidar_type = LID_TYPE(lid_type)
        self.blind = float(bld)
        self.point_filter_num = int(pfilt_num)

    def set_time_unit(self, unit: int):
        self.time_unit = TIME_UNIT(unit)
        self.time_unit_scale = {
            TIME_UNIT.SEC: 1e3,
            TIME_UNIT.MS: 1.0,
            TIME_UNIT.US: 1e-3,
            TIME_UNIT.NS: 1e-6,
        }[self.time_unit]

    def process_avia(self, points: Iterable[Any]) -> np.ndarray:
        self.avia_handler(points)
        return self.pl_surf.copy()

    def process_pointcloud2(self, points: Iterable[Any], lidar_type: Optional[int] = None, time_unit: Optional[int] = None) -> np.ndarray:
        if lidar_type is not None: self.lidar_type = LID_TYPE(lidar_type)
        if time_unit is not None: self.set_time_unit(time_unit)
        else: self.set_time_unit(self.time_unit)

        if self.lidar_type == LID_TYPE.OUST64: self.oust64_handler(points)
        elif self.lidar_type == LID_TYPE.VELO16: self.velodyne_handler(points)
        elif self.lidar_type == LID_TYPE.RS32: self.rs_handler(points)
        else: raise ValueError("PointCloud2 processing supports OUST64, VELO16, and RS32")
        return self.pl_surf.copy()

    # point helpers 
    @staticmethod
    def _append(cloud: list, p: np.ndarray): cloud.append(p)

    @staticmethod
    def _cloud(rows: list) -> np.ndarray: return np.vstack(rows).astype(np.float64, copy=False) if rows else empty_cloud()

    def _reset_scan_state(self):
        self.pl_buff = [[] for _ in range(128)]
        self.typess = [[] for _ in range(128)]
        self.pl_surf = empty_cloud()
        self.pl_corn = empty_cloud()
        self.pl_full = empty_cloud()

    @staticmethod
    def _has_point_timestamps(points: list, field_name: str) -> bool:
        values = []
        for point in points:
            try: value = float(_get(point, field_name, 0.0))
            except (TypeError, ValueError): continue
            if math.isfinite(value): values.append(value)
        return len(values) >= 2 and (max(values) - min(values)) > 0.0

    def _require_feature_parameters(self):
        if self.disB is None:
            raise ValueError(
                "Feature extraction needs disB, but the supplied C++ source "
                "declares disB without initialising it. Supply the intended "
                "value explicitly when constructing Preprocess(disB=...)."
            )

    def _prepare_line(self, line: list, squared_distance: bool):
        n = len(line)
        types = [OrgType() for _ in range(n)]
        for i in range(max(0, n - 1)):
            p, q = line[i], line[i + 1]
            types[i].range = math.hypot(p[X], p[Y])
            d2 = float(np.sum((p[:3] - q[:3]) ** 2))
            types[i].dista = d2 if squared_distance else math.sqrt(d2)
        if n: types[-1].range = math.hypot(line[-1][X], line[-1][Y])
        return types

    # AVIA 
    def avia_handler(self, points: Iterable[Any]):
        pts = _records(points)
        self._reset_scan_state()
        full = [point_row(0, 0, 0) for _ in pts]

        if self.feature_enabled:
            self._require_feature_parameters()
            for i in range(1, len(pts)):
                p = pts[i]
                line = int(_get(p, "line", 999))
                tag = int(_get(p, "tag", 0))
                if not (0 <= line < self.N_SCANS) or (tag & 0x30) not in (0x10, 0x00):
                    continue
                row = point_row(_get(p, "x", 0), _get(p, "y", 0),
                                _get(p, "z", 0), _get(p, "reflectivity", 0),
                                float(_get(p, "offset_time", 0)) / 1e6)
                full[i] = row
                if np.any(np.abs(row[:3] - full[i - 1][:3]) > 1e-7): self.pl_buff[line].append(row)

            for j in range(self.N_SCANS):
                line = self.pl_buff[j]
                if len(line) <= 5: continue
                self.typess[j] = self._prepare_line(line, squared_distance=False)
                self.give_feature(line, self.typess[j])
        else:
            valid_num = 0
            surf = []
            for i in range(1, len(pts)):
                p = pts[i]
                line = int(_get(p, "line", 999))
                tag = int(_get(p, "tag", 0))
                if not (0 <= line < self.N_SCANS) or (tag & 0x30) not in (0x10, 0x00):
                    continue
                valid_num += 1
                if valid_num % self.point_filter_num: continue
                row = point_row(_get(p, "x", 0), _get(p, "y", 0),
                                _get(p, "z", 0), _get(p, "reflectivity", 0),
                                float(_get(p, "offset_time", 0)) / 1e6)
                diff = np.abs(row[:3] - full[i - 1][:3]) > 1e-7
                if diff[0] or diff[1] or (diff[2] and _xyz_range2(row) > self.blind**2):surf.append(row)
                full[i] = row
            self.pl_surf = self._cloud(surf)
        self.pl_full = self._cloud(full)

    #Ouster
    def oust64_handler(self, points: Iterable[Any]):
        pts = _records(points)
        self._reset_scan_state()
        if self.feature_enabled:
            self._require_feature_parameters()
            self.pl_buff = [[] for _ in range(128)]
            for p in pts:
                row = point_row(_get(p, "x", 0), _get(p, "y", 0),
                                _get(p, "z", 0), _get(p, "intensity", 0),
                                float(_get(p, "t", 0)) * self.time_unit_scale)
                if _xyz_range2(row) < self.blind**2:continue
                ring = int(_get(p, "ring", 999))
                if 0 <= ring < self.N_SCANS: self.pl_buff[ring].append(row)
            for j in range(self.N_SCANS):
                line = self.pl_buff[j]
                if not line: continue
                self.typess[j] = self._prepare_line(line, squared_distance=True)
                self.give_feature(line, self.typess[j])
        else:
            surf = []
            for i, p in enumerate(pts):
                if i % self.point_filter_num: continue
                row = point_row(_get(p, "x", 0), _get(p, "y", 0),
                                _get(p, "z", 0), _get(p, "intensity", 0),
                                float(_get(p, "t", 0)) * self.time_unit_scale)
                if _xyz_range2(row) >= self.blind**2: surf.append(row)
            self.pl_surf = self._cloud(surf)

    #Velodyne
    def _synthetic_timing(self, row, layer, first, yaw_first, time_last, omega):
        yaw = math.degrees(math.atan2(row[Y], row[X]))
        if first[layer]:
            yaw_first[layer] = yaw
            first[layer] = False
            time_last[layer] = 0.0
            row[CURVATURE] = 0.0
            return False
        if yaw <= yaw_first[layer]: offset = (yaw_first[layer] - yaw) / omega
        else: offset = (yaw_first[layer] - yaw + 360.0) / omega
        if offset < time_last[layer]: offset += 360.0 / omega
        row[CURVATURE] = offset
        time_last[layer] = offset
        return True

    def velodyne_handler(self, points: Iterable[Any]):
        pts = _records(points)
        self._reset_scan_state()
        if not pts:
            self.given_offset_time = False
            return
        omega = 0.361 * self.SCAN_RATE
        first = [True] * self.N_SCANS
        yaw_first = [0.0] * self.N_SCANS
        time_last = [0.0] * self.N_SCANS
        self.given_offset_time = self._has_point_timestamps(pts, "time")

        if self.feature_enabled:
            self._require_feature_parameters()
            self.pl_buff = [[] for _ in range(128)]
            for p in pts:
                layer = int(_get(p, "ring", 999))
                if layer >= self.N_SCANS or layer < 0: continue
                row = point_row(_get(p, "x", 0), _get(p, "y", 0),
                                _get(p, "z", 0), _get(p, "intensity", 0),
                                float(_get(p, "time", 0)) * self.time_unit_scale)
                if not self.given_offset_time:
                    if not self._synthetic_timing(row, layer, first, yaw_first, time_last, omega):continue
                self.pl_buff[layer].append(row)
            for j in range(self.N_SCANS):
                line = self.pl_buff[j]
                if len(line) < 2: continue
                self.typess[j] = self._prepare_line(line, squared_distance=True)
                self.give_feature(line, self.typess[j])
        else:
            surf = []
            for i, p in enumerate(pts):
                layer = int(_get(p, "ring", 999))
                row = point_row(_get(p, "x", 0), _get(p, "y", 0),
                                _get(p, "z", 0), _get(p, "intensity", 0),
                                float(_get(p, "time", 0)) * self.time_unit_scale)
                if not self.given_offset_time:
                    if not (0 <= layer < self.N_SCANS): continue
                    if not self._synthetic_timing(row, layer, first, yaw_first, time_last, omega):continue
                if i % self.point_filter_num == 0 and _xyz_range2(row) > self.blind**2: surf.append(row)
            self.pl_surf = self._cloud(surf)

    #RS32 
    def rs_handler(self, points: Iterable[Any]):
        pts = _records(points)
        self._reset_scan_state()
        if not pts:
            self.given_offset_time = False
            return
        omega = 0.361 * self.SCAN_RATE
        first = [True] * self.N_SCANS
        yaw_first = [0.0] * self.N_SCANS
        time_last = [0.0] * self.N_SCANS
        self.given_offset_time = self._has_point_timestamps(pts, "timestamp")
        surf = []
        first_timestamp = float(_get(pts[0], "timestamp", 0))

        for i, p in enumerate(pts):
            row = point_row(_get(p, "x", 0), _get(p, "y", 0),
                            _get(p, "z", 0), _get(p, "intensity", 0),
                            (float(_get(p, "timestamp", 0)) - first_timestamp) * 1000.0)
            if not self.given_offset_time:
                layer = int(_get(p, "ring", 999))
                if not (0 <= layer < self.N_SCANS):continue
                if not self._synthetic_timing(row, layer, first, yaw_first, time_last, omega):continue
            if i % self.point_filter_num == 0 and _xyz_range2(row) > self.blind**2: surf.append(row)
        self.pl_surf = self._cloud(surf)


    def give_feature(self, pl: list, types: list):
        n = len(pl)
        if n == 0: return
        head = 0
        while head < n and types[head].range < self.blind: head += 1
        if head >= n: return
        plsize2 = max(n - self.group_size, 0)
        curr_direct = np.zeros(3)
        last_direct = np.zeros(3)
        last_state = 0
        i = head
        while i < plsize2:
            if types[i].range < self.blind:
                i += 1
                continue

            plane_type, i_nex, curr_direct = self.plane_judge(pl, types, i)
            if plane_type == 1:
                for j in range(i, min(i_nex + 1, n)):
                    types[j].ftype = (
                        Feature.Poss_Plane
                        if j == i or j == i_nex
                        else Feature.Real_Plane
                    )

                if last_state == 1 and np.linalg.norm(last_direct) > 0.1:
                    mod = float(np.dot(last_direct, curr_direct))
                    types[i].ftype = (
                        Feature.Edge_Plane
                        if -0.707 < mod < 0.707
                        else Feature.Real_Plane
                    )

                i = i_nex
                last_state = 1
            else:
                i = i_nex + 1
                last_state = 0

            last_direct = curr_direct.copy()

        plsize2 = max(n - 3, 0)
        for i in range(head + 3, plsize2):
            if types[i].range < self.blind or types[i].ftype >= Feature.Real_Plane: continue
            if types[i - 1].dista < 1e-16 or types[i].dista < 1e-16: continue
            vec_a = pl[i][:3]
            vecs = [None, None]

            for side, m in enumerate((-1, 1)):
                if types[i + m].range < self.blind:
                    types[i].edj[side] = (
                        E_jump.Nr_inf
                        if types[i].range > self.inf_bound
                        else E_jump.Nr_blind
                    )
                    continue

                vecs[side] = pl[i + m][:3] - vec_a
                denom = np.linalg.norm(vec_a) * np.linalg.norm(vecs[side])
                types[i].angle[side] = (
                    float(np.dot(vec_a, vecs[side]) / denom)
                    if denom > 0.0 else 0.0
                )

                if types[i].angle[side] < self.jump_up_limit: types[i].edj[side] = E_jump.Nr_180
                elif types[i].angle[side] > self.jump_down_limit: types[i].edj[side] = E_jump.Nr_zero

            if vecs[0] is not None and vecs[1] is not None:
                denom = np.linalg.norm(vecs[0]) * np.linalg.norm(vecs[1])
                if denom > 0.0: types[i].intersect = float( np.dot(vecs[0], vecs[1]) / denom)
            prev, nxt = types[i].edj

            if (prev == E_jump.Nr_nor and nxt == E_jump.Nr_zero and types[i].dista > 0.0225 and types[i].dista > 4 * types[i - 1].dista):
                if (types[i].intersect > self.cos160 and self.edge_jump_judge(types, i, Surround.Prev)):
                    types[i].ftype = Feature.Edge_Jump

            elif (prev == E_jump.Nr_zero and nxt == E_jump.Nr_nor and types[i - 1].dista > 0.0225 and types[i - 1].dista > 4 * types[i].dista):
                if (types[i].intersect > self.cos160 and self.edge_jump_judge(types, i, Surround.Next)):
                    types[i].ftype = Feature.Edge_Jump

            elif prev == E_jump.Nr_nor and nxt == E_jump.Nr_inf:
                if self.edge_jump_judge(types, i, Surround.Prev): types[i].ftype = Feature.Edge_Jump

            elif prev == E_jump.Nr_inf and nxt == E_jump.Nr_nor:
                if self.edge_jump_judge(types, i, Surround.Next): types[i].ftype = Feature.Edge_Jump

            elif (prev > E_jump.Nr_nor and nxt > E_jump.Nr_nor and types[i].ftype == Feature.Nor):
                types[i].ftype = Feature.Wire

        for i in range(head + 1, n - 1):
            if (types[i].range < self.blind or types[i - 1].range < self.blind or types[i + 1].range < self.blind): continue
            if types[i - 1].dista < 1e-8 or types[i].dista < 1e-8: continue
            if types[i].ftype == Feature.Nor:
                ratio = ( max(types[i - 1].dista, types[i].dista)/ min(types[i - 1].dista, types[i].dista))
                if (types[i].intersect < self.smallp_intersect and ratio < self.smallp_ratio):
                    if types[i - 1].ftype == Feature.Nor: types[i - 1].ftype = Feature.Real_Plane
                    if types[i + 1].ftype == Feature.Nor: types[i + 1].ftype = Feature.Real_Plane
                    types[i].ftype = Feature.Real_Plane

        last_surface = -1
        surf, corn = [], []

        for j in range(head, n):
            if types[j].ftype in (Feature.Poss_Plane, Feature.Real_Plane):
                if last_surface == -1: last_surface = j
                if j == last_surface + self.point_filter_num - 1:
                    surf.append(pl[j].copy())
                    last_surface = -1
            else:
                if types[j].ftype in (Feature.Edge_Jump, Feature.Edge_Plane): corn.append(pl[j].copy())
                if last_surface != -1 and j > last_surface: surf.append( np.mean(np.vstack(pl[last_surface:j]), axis=0))
                last_surface = -1

        if surf: self.pl_surf = np.vstack((self.pl_surf, self._cloud(surf)))
        if corn: self.pl_corn = np.vstack((self.pl_corn, self._cloud(corn)))

    def plane_judge(self, pl: list, types: list, i_cur: int):
        self._require_feature_parameters()

        n = len(pl)
        group_dis = (self.disA * types[i_cur].range + self.disB) ** 2
        disarr = []
        i_nex = i_cur

        for i_nex in range(i_cur, i_cur + self.group_size):
            if i_nex >= n or types[i_nex].range < self.blind: return 2, i_nex, np.zeros(3)
            disarr.append(types[i_nex].dista)

        vx = vy = vz = 0.0
        two_dis = None

        while True:
            if i_cur >= n or i_nex >= n: break
            if types[i_nex].range < self.blind:return 2, i_nex, np.zeros(3)

            delta = pl[i_nex][:3] - pl[i_cur][:3]
            vx, vy, vz = map(float, delta)
            two_dis = float(np.dot(delta, delta))

            if two_dis >= group_dis: break

            disarr.append(types[i_nex].dista)
            i_nex += 1

        if two_dis is None: return 0, i_nex, np.zeros(3)

        leng_wid = 0.0
        base = pl[i_cur][:3]
        line_vec = np.array([vx, vy, vz])

        for j in range(i_cur + 1, min(i_nex, n)):
            v1 = pl[j][:3] - base
            cross = np.cross(line_vec, v1)
            leng_wid = max(leng_wid, float(np.dot(cross, cross)))

        if leng_wid == 0.0: return 0, i_nex, np.zeros(3)
        if (two_dis * two_dis / leng_wid) < self.p2l_ratio: return 0, i_nex, np.zeros(3)

        disarr.sort(reverse=True)
        size = len(disarr)

        if size < 2 or disarr[size - 2] < 1e-16: return 0, i_nex, np.zeros(3)
        if self.lidar_type == LID_TYPE.AVIA:
            mid = disarr[size // 2]
            if mid <= 0.0: return 0, i_nex, np.zeros(3)
            dismax_mid = disarr[0] / mid
            dismid_min = mid / disarr[size - 2]

            if (dismax_mid >= self.limit_maxmid or dismid_min >= self.limit_midmin):
                return 0, i_nex, np.zeros(3)
        else:
            dismax_min = disarr[0] / disarr[size - 2]
            if dismax_min >= self.limit_maxmin: return 0, i_nex, np.zeros(3)

        norm = np.linalg.norm(line_vec)
        if norm == 0.0: return 0, i_nex, np.zeros(3)

        return 1, i_nex, line_vec / norm

    def edge_jump_judge(self, types: list, i: int, nor_dir: Surround) -> bool:
        if nor_dir == Surround.Prev:
            if types[i - 1].range < self.blind or types[i - 2].range < self.blind:return False
        else:
            if types[i + 1].range < self.blind or types[i + 2].range < self.blind:return False

        d1 = types[i + int(nor_dir) - 1].dista
        d2 = types[i + 3 * int(nor_dir) - 2].dista
        d1, d2 = max(d1, d2), min(d1, d2)
        d1, d2 = math.sqrt(max(d1, 0.0)), math.sqrt(max(d2, 0.0))
        return not (d1 > self.edgea * d2 or (d1 - d2) > self.edgeb)
