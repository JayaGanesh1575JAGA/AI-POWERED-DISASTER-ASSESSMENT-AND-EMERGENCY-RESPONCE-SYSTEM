"""Pinhole camera geometry and WGS84 local ENU flat-ground ray intersection."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple

import numpy as np

WGS84_A = 6378137.0
WGS84_E2 = 0.00669437999014


@dataclass(frozen=True)
class CameraIntrinsics:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int

    def K(self) -> np.ndarray:
        return np.array(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )


@dataclass(frozen=True)
class UAVPose:
    lat: float
    lon: float
    alt_m: float
    yaw_deg: float
    pitch_deg: float
    roll_deg: float


def _radii_of_curvature(lat_deg: float) -> Tuple[float, float]:
    lat_rad = math.radians(lat_deg)
    sin_lat = math.sin(lat_rad)
    denom = math.sqrt(1.0 - WGS84_E2 * sin_lat * sin_lat)
    nu = WGS84_A / denom
    rho = WGS84_A * (1.0 - WGS84_E2) / (denom ** 3)
    return rho, nu


def latlon_to_enu(lat: float, lon: float, ref_lat: float, ref_lon: float) -> Tuple[float, float]:
    """Convert WGS84 (lat, lon) to local (east_m, north_m) relative to (ref_lat, ref_lon)."""
    rho, nu = _radii_of_curvature(ref_lat)
    d_lat = math.radians(lat - ref_lat)
    d_lon = math.radians(lon - ref_lon)
    north = d_lat * rho
    east = d_lon * nu * math.cos(math.radians(ref_lat))
    return east, north


def enu_to_latlon(east_m: float, north_m: float, ref_lat: float, ref_lon: float) -> Tuple[float, float]:
    """Convert local (east_m, north_m) back to WGS84 (lat, lon)."""
    rho, nu = _radii_of_curvature(ref_lat)
    d_lat = north_m / rho
    cos_lat = max(math.cos(math.radians(ref_lat)), 1e-9)
    d_lon = east_m / (nu * cos_lat)
    return ref_lat + math.degrees(d_lat), ref_lon + math.degrees(d_lon)


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in meters."""
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))


def _rx(deg: float) -> np.ndarray:
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _ry(deg: float) -> np.ndarray:
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rz(deg: float) -> np.ndarray:
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


# Maps camera frame (x=right, y=down, z=forward) -> body NED (x=forward, y=right, z=down)
_CAM_TO_BODY = np.array(
    [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64
)
# Maps NED (N, E, D) -> ENU (E, N, U)
_NED_TO_ENU = np.array(
    [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64
)


def rotation_cam_to_enu(yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    """Return 3x3 rotation matrix mapping camera-frame vectors to local ENU."""
    r_body_to_ned = _rz(yaw_deg) @ _ry(pitch_deg) @ _rx(roll_deg)
    return _NED_TO_ENU @ r_body_to_ned @ _CAM_TO_BODY


def pixel_to_ray_enu(u: float, v: float, intrinsics: CameraIntrinsics, pose: UAVPose) -> np.ndarray:
    """Compute unit ray direction in ENU from pixel (u, v)."""
    x_norm = (u - intrinsics.cx) / intrinsics.fx
    y_norm = (v - intrinsics.cy) / intrinsics.fy
    ray_cam = np.array([x_norm, y_norm, 1.0], dtype=np.float64)
    ray_enu = rotation_cam_to_enu(pose.yaw_deg, pose.pitch_deg, pose.roll_deg) @ ray_cam
    return ray_enu / np.linalg.norm(ray_enu)


def pixel_to_latlon(
    u: float,
    v: float,
    intrinsics: CameraIntrinsics,
    pose: UAVPose,
    ground_alt_m: float = 0.0,
) -> Tuple[float, float]:
    """Intersect pinhole camera ray with flat ground plane U=ground_alt_m."""
    ray_enu = pixel_to_ray_enu(u, v, intrinsics, pose)
    dz = ray_enu[2]
    if dz >= -1e-4:
        raise ValueError(f"Camera ray does not intersect ground plane (dz={dz:.5f})")
    t = (ground_alt_m - pose.alt_m) / dz
    east_m = t * ray_enu[0]
    north_m = t * ray_enu[1]
    return enu_to_latlon(east_m, north_m, pose.lat, pose.lon)


def project_latlon_to_pixel(
    lat: float,
    lon: float,
    intrinsics: CameraIntrinsics,
    pose: UAVPose,
    ground_alt_m: float = 0.0,
) -> Tuple[float, float]:
    """Forward-project a ground WGS84 coordinate into pixel (u, v)."""
    east_m, north_m = latlon_to_enu(lat, lon, pose.lat, pose.lon)
    vec_enu = np.array([east_m, north_m, ground_alt_m - pose.alt_m], dtype=np.float64)
    r_enu_to_cam = rotation_cam_to_enu(pose.yaw_deg, pose.pitch_deg, pose.roll_deg).T
    vec_cam = r_enu_to_cam @ vec_enu
    if vec_cam[2] <= 1e-4:
        raise ValueError("Ground point is behind camera")
    u = intrinsics.fx * (vec_cam[0] / vec_cam[2]) + intrinsics.cx
    v = intrinsics.fy * (vec_cam[1] / vec_cam[2]) + intrinsics.cy
    return float(u), float(v)
