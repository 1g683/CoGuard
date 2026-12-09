import numpy as np

def corners_to_hwl(corners):
    corners = np.asarray(corners, dtype=np.float64).reshape(-1, 8, 3)
    out = np.empty((len(corners), 7), np.float32)
    out[:, :3] = corners.mean(1)
    out[:, 3] = np.linalg.norm(corners[:, 4] - corners[:, 0], axis=1)
    out[:, 4] = np.linalg.norm(corners[:, 1, :2] - corners[:, 0, :2], axis=1)
    edge = corners[:, 0, :2] - corners[:, 3, :2]
    out[:, 5] = np.linalg.norm(edge, axis=1)
    out[:, 6] = np.arctan2(edge[:, 1], edge[:, 0])
    return out


def reflect_for_cbm(boxes, transform=None):
    result = boxes.copy()
    result[:, 1] *= -1
    result[:, 6] *= -1
    if transform is None:
        return result
    reflection = np.diag([1., -1., 1., 1.])
    return result, reflection @ transform @ reflection


def transform_points(points, transform):
    return np.asarray(points) @ transform[:3, :3].T + transform[:3, 3]
