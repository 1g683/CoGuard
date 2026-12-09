"""Staged Z and XY correction for attacked cooperative-vehicle poses."""

import math

import numpy as np
import open3d as o3d
import torch
from scipy.spatial import cKDTree

from opencood.utils.transformation_utils import x1_to_x2
import warnings as _warnings

_STAGED_TORCH_THREADS = 4
_STAGED_BLAS_THREADS = 1
if _STAGED_TORCH_THREADS:
    if torch.get_num_threads() != _STAGED_TORCH_THREADS:
        torch.set_num_threads(_STAGED_TORCH_THREADS)
_STAGED_BLAS_LIMITER = None
if _STAGED_BLAS_THREADS:
    try:
        from threadpoolctl import threadpool_limits as _threadpool_limits
    except ImportError:
        _warnings.warn('threadpoolctl unavailable: BLAS threads not limited', RuntimeWarning)
    else:
        _STAGED_BLAS_LIMITER = _threadpool_limits(limits=_STAGED_BLAS_THREADS, user_api='blas')

XY_LIMIT = 1.118
Z_LIMIT = 1.395


def _pose_to_list(pose):
    if isinstance(pose, torch.Tensor):
        return pose.detach().cpu().numpy().tolist()
    return np.asarray(pose).tolist()


def _project_recovery_xyz(homogeneous_points, cav_pose, ego_pose_list):
    transform = x1_to_x2(_pose_to_list(cav_pose), ego_pose_list)
    return (transform @ homogeneous_points.T).T[:, :3]


def estimate_dz_ground_plane(ego_points, cav_points_in_ego, z_limit=Z_LIMIT, ego_histogram=None):
    cav_z = np.asarray(cav_points_in_ego)[:, 2]
    candidates = np.arange(-z_limit, z_limit + 0.1, 0.2)
    best_dz = 0.0
    best_score = float('inf')

    if ego_histogram is None:
        ego_z = np.asarray(ego_points)[:, 2]
        ego_histogram, _ = np.histogram(ego_z, bins=50, range=(-4, 3))
        ego_histogram = ego_histogram.astype(float)
        ego_histogram /= ego_histogram.sum() + 1e-8

    for dz in candidates:
        cav_histogram, _ = np.histogram(cav_z + dz, bins=50, range=(-4, 3))
        cav_histogram = cav_histogram.astype(float)
        cav_histogram /= cav_histogram.sum() + 1e-8
        score = float(np.abs(ego_histogram - cav_histogram).sum())
        if score < best_score:
            best_score = score
            best_dz = float(dz)

    return float(np.clip(best_dz, -z_limit, z_limit))


def remove_ground(points, height_thresh=0.3):
    points = np.asarray(points)[:, :3]
    if len(points) == 0:
        return points
    ground_z = np.percentile(points[:, 2], 10)
    above_ground = points[points[:, 2] > ground_z + height_thresh]
    return above_ground if len(above_ground) >= 30 else points


def _voxel_downsample(points, voxel_size, maximum_points):
    point_cloud = o3d.geometry.PointCloud()
    point_cloud.points = o3d.utility.Vector3dVector(points.astype(np.float64))
    sampled = np.asarray(point_cloud.voxel_down_sample(voxel_size).points).astype(np.float32)
    if len(sampled) > maximum_points:
        indices = np.linspace(0, len(sampled) - 1, maximum_points).astype(np.int64)
        sampled = sampled[indices]
    return sampled


def _prepare_xy_reference(ego_points, pose_ego):
    ego_points = remove_ground(np.asarray(ego_points, dtype=np.float32)[:, :3])
    if len(ego_points) < 30:
        return None
    ego_sampled = _voxel_downsample(ego_points, 0.8, 500)
    if len(ego_sampled) < 20:
        return None

    yaw = math.radians(float(_pose_to_list(pose_ego)[4]))
    return cKDTree(ego_sampled), math.cos(yaw), math.sin(yaw)


def estimate_dxy(ego_points, cav_points_in_ego, pose_ego,
                 xy_limit=XY_LIMIT, ego_reference=None):
    cav_points = remove_ground(np.asarray(cav_points_in_ego, dtype=np.float32)[:, :3])
    if ego_reference is None:
        ego_reference = _prepare_xy_reference(ego_points, pose_ego)
    if ego_reference is None or len(cav_points) < 30:
        return 0.0, 0.0, 0.0

    cav_sampled = _voxel_downsample(cav_points, 0.8, 350)
    if len(cav_sampled) < 20:
        return 0.0, 0.0, 0.0

    ego_tree, cosine, sine = ego_reference

    search_values = np.arange(-xy_limit, xy_limit + 0.2, 0.45)
    search_values = np.clip(search_values, -xy_limit, xy_limit)
    search_values = np.unique(np.round(search_values, 4))
    if 0.0 not in search_values:
        search_values = np.sort(np.append(search_values, 0.0))

    def score_at(dx_world, dy_world):
        dx_ego = cosine * dx_world + sine * dy_world
        dy_ego = -sine * dx_world + cosine * dy_world
        shifted_points = cav_sampled.copy()
        shifted_points[:, 0] += dx_ego
        shifted_points[:, 1] += dy_ego
        distances, _ = ego_tree.query(shifted_points)
        return float(np.mean(np.exp(-4.0 * distances)))

    best_score = score_at(0.0, 0.0)
    best_dx = 0.0
    best_dy = 0.0
    for dx_world in search_values:
        for dy_world in search_values:
            score = score_at(float(dx_world), float(dy_world))
            if score > best_score:
                best_score = score
                best_dx = float(dx_world)
                best_dy = float(dy_world)

    return best_dx, best_dy, best_score


def correct_attacked_pose_staged(attacked_pose, base_data_dict, car_ids,
                                  xy_limit=XY_LIMIT, z_limit=Z_LIMIT):
    num_cavs = attacked_pose.shape[0]
    corrected_pose = attacked_pose.clone()
    deltas = torch.zeros(num_cavs, 6, dtype=attacked_pose.dtype, device=attacked_pose.device)
    recovery_info = [None] * num_cavs

    ego_id = car_ids[0]
    if ego_id not in base_data_dict or 'lidar_np' not in base_data_dict[ego_id]:
        return corrected_pose, deltas, recovery_info

    ego_points = np.asarray(base_data_dict[ego_id]['lidar_np'])
    ego_pose = attacked_pose[0, 1]
    ego_pose_list = _pose_to_list(ego_pose)
    ego_z = ego_points[:, 2]
    ego_histogram, _ = np.histogram(ego_z, bins=50, range=(-4, 3))
    ego_histogram = ego_histogram.astype(float)
    ego_histogram /= ego_histogram.sum() + 1e-8
    ego_xy_reference = _prepare_xy_reference(ego_points, ego_pose)

    for cav_index in range(1, num_cavs):
        cav_id = car_ids[cav_index]
        if (cav_id not in base_data_dict or 'lidar_np' not in base_data_dict[cav_id]):
            continue
        cav_points = np.asarray(base_data_dict[cav_id]['lidar_np'])
        if len(cav_points) == 0:
            continue

        xyz = cav_points[:, :3]
        homogeneous_points = np.concatenate([xyz, np.ones((len(xyz), 1), dtype=xyz.dtype)], axis=1)
        cav_pose = corrected_pose[cav_index, 0].clone()
        cav_in_ego = _project_recovery_xyz(homogeneous_points, cav_pose, ego_pose_list)
        dz = estimate_dz_ground_plane(ego_points, cav_in_ego, z_limit=z_limit, ego_histogram=ego_histogram)
        dz = float(np.clip(dz, -z_limit, z_limit))
        cav_pose[2] += dz

        cav_in_ego = _project_recovery_xyz(homogeneous_points, cav_pose, ego_pose_list)
        dx_world, dy_world, _ = estimate_dxy(
            ego_points, cav_in_ego, ego_pose, xy_limit=xy_limit,
            ego_reference=ego_xy_reference)
        dx_world = float(np.clip(dx_world, -xy_limit, xy_limit))
        dy_world = float(np.clip(dy_world, -xy_limit, xy_limit))
        cav_pose[0] += dx_world
        cav_pose[1] += dy_world

        corrected_pose[cav_index, 0, :3] = cav_pose[:3]
        deltas[cav_index] = torch.tensor(
            [dx_world, dy_world, dz, 0.0, 0.0, 0.0],
            dtype=attacked_pose.dtype,
            device=attacked_pose.device,
        )
        recovery_info[cav_index] = {'total': {'dx': dx_world, 'dy': dy_world, 'dz': dz}}

    return corrected_pose, deltas, recovery_info

