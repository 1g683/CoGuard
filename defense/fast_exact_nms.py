# -*- coding: utf-8 -*-
import numpy as np

from opencood.utils import box_utils, common_utils


class FastExactNMS(object):
    def __call__(self, boxes, scores, threshold):
        if boxes.shape[0] == 0:
            return np.array([], dtype=np.int32)
        boxes_numpy = boxes.cpu().detach().numpy()
        scores_numpy = scores.cpu().detach().numpy()
        planar = boxes_numpy[:, :4, :2]
        minimum = planar.min(axis=1)
        maximum = planar.max(axis=1)
        polygons = np.empty(len(boxes_numpy), dtype=object)
        constructed = np.zeros(len(boxes_numpy), dtype=np.bool_)

        def ensure_polygons(indices):
            missing = indices[~constructed[indices]]
            if len(missing):
                converted = common_utils.convert_format(boxes_numpy[missing])
                for index, polygon in zip(missing, converted):
                    polygons[index] = polygon
                constructed[missing] = True

        indices = scores_numpy.argsort()[::-1][:1000]
        picked = []
        while len(indices) > 0:
            current = indices[0]
            picked.append(current)
            remaining = indices[1:]
            if len(remaining) == 0:
                break
            possible = (
                (minimum[remaining, 0] <= maximum[current, 0]) &
                (maximum[remaining, 0] >= minimum[current, 0]) &
                (minimum[remaining, 1] <= maximum[current, 1]) &
                (maximum[remaining, 1] >= minimum[current, 1]))
            candidate_positions = np.flatnonzero(possible)
            remove = np.zeros(len(remaining), dtype=np.bool_)
            if len(candidate_positions):
                candidate_indices = remaining[candidate_positions]
                ensure_polygons(np.concatenate([np.asarray([current]), candidate_indices]))
                iou = common_utils.compute_iou(polygons[current], polygons[candidate_indices])
                remove[candidate_positions[iou > threshold]] = True
            indices = remaining[~remove]
        return np.asarray(picked, dtype=np.int32)


def install_fast_exact_nms():
    box_utils.nms_rotated = FastExactNMS()