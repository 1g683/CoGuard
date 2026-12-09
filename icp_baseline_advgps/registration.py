import numpy as np


def validate_transform(matrix):
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError('Invalid ICP transformation')
    if not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-7):
        raise ValueError('Invalid homogeneous row')
    rotation = matrix[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5) or not np.isclose(np.linalg.det(rotation), 1, atol=1e-5):
        raise ValueError('ICP returned a non-rigid transform')
    return matrix


def align_neighbors(clouds, received_transforms, voxel=.5, max_distance=3., iterations=50):
    import open3d as o3d
    if len(clouds) != len(received_transforms) or not len(clouds):
        raise ValueError('Cloud/transform count mismatch')
    reg = o3d.pipelines.registration if hasattr(o3d, 'pipelines') else o3d.registration
    initial = [validate_transform(t).copy() for t in received_transforms]
    def cloud(points):
        points = np.asarray(points, dtype=np.float64)[:, :3]
        points = points[np.isfinite(points).all(1)]
        result = o3d.geometry.PointCloud()
        result.points = o3d.utility.Vector3dVector(points)
        return result.voxel_down_sample(voxel) if voxel > 0 else result
    target = cloud(clouds[0])
    target.transform(initial[0])
    corrected = [initial[0]]
    logs = []
    criteria = reg.ICPConvergenceCriteria(relative_fitness=1e-6,
        relative_rmse=1e-6, max_iteration=iterations)
    estimator = reg.TransformationEstimationPointToPoint(False)
    for i in range(1, len(clouds)):
        source = cloud(clouds[i])
        record = {'agent_index': i, 'source_points': len(source.points), 'target_points': len(target.points)}
        transform = initial[i]
        if len(source.points) < 3 or len(target.points) < 3:
            record['status'] = 'insufficient_points_keep_received_transform'
        else:
            result = reg.registration_icp(source, target, max_distance, initial[i], estimator, criteria)
            correspondences = np.asarray(result.correspondence_set)
            record.update(fitness=float(result.fitness),
                inlier_rmse=float(result.inlier_rmse),
                correspondence_count=len(correspondences))
            if len(correspondences) < 3:
                record['status'] = 'insufficient_correspondences_keep_received_transform'
            else:
                transform = validate_transform(result.transformation).copy()
                record['status'] = 'applied'
        delta = transform @ np.linalg.inv(initial[i])
        record.update(initial_transform=initial[i].tolist(),
            corrected_transform=transform.tolist(), correction_matrix=delta.tolist(),
            correction_translation=delta[:3, 3].tolist())
        corrected.append(transform)
        logs.append(record)
    return corrected, logs
