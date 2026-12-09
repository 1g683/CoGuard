# -*- coding: utf-8 -*-
import torch

from opencood.utils import box_utils
from opencood.utils.pcd_utils import mask_points_by_range
from opencood.utils.transformation_utils import dist_two_pose, x1_to_x2


def _fast_voxelize(preprocessor, points):
    if len(points) == 0:
        return {
            'voxel_features': [],
            'voxel_coords': [],
            'voxel_num_points': [],
        }

    if not isinstance(points, torch.Tensor):
        points = torch.as_tensor(points)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    points = points.to(device)

    lower = torch.tensor(preprocessor.lidar_range[:3], dtype=points.dtype, device=device)
    voxel_size = torch.tensor(
        [float(preprocessor.vw), float(preprocessor.vh),
         float(preprocessor.vd)],
        dtype=points.dtype, device=device)
    grid_size = preprocessor.grid_size.to(device)

    coordinates = torch.floor((points[:, :3] - lower) / voxel_size)
    valid = torch.all((coordinates >= 0) & (coordinates < grid_size), dim=1)
    points = points[valid]
    coordinates = coordinates[valid]
    if len(points) == 0:
        return {
            'voxel_features': [],
            'voxel_coords': [],
            'voxel_num_points': [],
        }

    coordinates = coordinates[:, [2, 1, 0]]
    coordinates, inverse = torch.unique(coordinates, sorted=False, return_inverse=True, dim=0)
    voxel_count = len(coordinates)
    point_count = len(points)
    counts = torch.bincount(inverse, minlength=voxel_count)

    original_index = torch.arange(point_count, dtype=torch.long, device=device)
    stable_key = inverse.long() * (point_count + 1) + original_index
    order = torch.argsort(stable_key)
    sorted_inverse = inverse[order].long()
    starts = torch.cumsum(counts, dim=0) - counts
    rank = original_index - torch.repeat_interleave(starts, counts)

    max_points = int(preprocessor.T.item())
    keep = rank < max_points
    voxel_features = torch.zeros((voxel_count, max_points, points.shape[1]), dtype=torch.float32, device=device)
    voxel_features[sorted_inverse[keep], rank[keep].long()] = points[order[keep]]
    counts = torch.clamp(counts, max=max_points)

    return {
        'voxel_features': voxel_features.cpu(),
        'voxel_coords': coordinates.cpu(),
        'voxel_num_points': counts.cpu(),
    }


def process_pose_fast(attack_process, base_data_dict, processed_lidar_np, pose):
    ego_pose = None
    for _cav_id, content in base_data_dict.items():
        if content['ego']:
            ego_pose = content['params']['lidar_pose']
            break
    if ego_pose is None:
        raise RuntimeError('No ego vehicle in base_data_dict')

    processed_features = []
    lidar_index = 0
    for pose_index, (_cav_id, content) in enumerate(base_data_dict.items()):
        if dist_two_pose(content['params']['lidar_pose'], ego_pose) > 70:
            continue

        transform = x1_to_x2(pose[pose_index][0], pose[pose_index][1])
        points = torch.tensor(processed_lidar_np[0][lidar_index])
        points[:, :3] = box_utils.project_points_by_matrix_torch(points[:, :3], transform)
        points = mask_points_by_range(points, attack_process.hypes['preprocess']['cav_lidar_range'])
        processed_features.append(_fast_voxelize(attack_process.pre_processor, points))
        lidar_index += 1

    merged = attack_process.merge_features_to_dict(processed_features)
    merged = attack_process.merge_features_to_dict([merged])
    return attack_process.pre_processor.collate_batch(merged)
