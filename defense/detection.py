# -*- coding: utf-8 -*-
"""Q detection with maximum-cardinality feasible target association."""

from collections import OrderedDict

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from opencood.tools import train_utils


CENTER_THRESHOLD = 0.5
LOSS_DOMINANCE_THRESHOLD = 0.85
MIN_EGO_BOXES = 1


def _outputs_to_float(output_dict):
    return {
        key: (value.float()
              if isinstance(value, torch.Tensor) and value.is_floating_point()
              else value)
        for key, value in output_dict.items()
    }


def extract_ego_only_lidar(processed_lidar):
    coordinates = processed_lidar['voxel_coords']
    mask = coordinates[:, 0] == 0
    return {
        'voxel_features': processed_lidar['voxel_features'][mask],
        'voxel_coords': coordinates[mask],
        'voxel_num_points': processed_lidar['voxel_num_points'][mask],
    }


def run_fused_inference(model, batch, dataset, device, include_gt=True):
    with torch.no_grad():
        batch = train_utils.to_device(batch, device)
        output = OrderedDict([('ego', _outputs_to_float(model(batch['ego'])))])
        with torch.cuda.amp.autocast(enabled=False):
            if include_gt:
                return dataset.post_process(batch, output)
            pred_box, pred_score = dataset.post_processor.post_process(batch, output)
    return pred_box, pred_score, None


def _box_centers(boxes):
    if boxes is None or len(boxes) == 0:
        return None
    return boxes.mean(dim=1)[:, :2]


def _match_targets(distances):
    n_ego, n_fused = distances.shape
    if not n_ego or not n_fused:
        return {}
    feasible = distances < CENTER_THRESHOLD
    if not feasible.any():
        return {}

    unmatched_cost = (n_ego + 1) * CENTER_THRESHOLD
    costs = np.full((n_ego, n_fused + n_ego), unmatched_cost, dtype=np.float64)
    costs[:, :n_fused] = np.where(feasible, distances, 2.0 * unmatched_cost)
    rows, columns = linear_sum_assignment(costs)
    real = columns < n_fused
    return {
        int(row): int(column)
        for row, column in zip(rows[real], columns[real])
    }


def compute_detection_evidence(pred_ego, score_ego, pred_fused, score_fused):
    ego_centers = _box_centers(pred_ego)
    if ego_centers is None:
        return {
            'detected': False, 'n_ego': 0, 'n_matched': 0, 'n_missed': 0,
            'loss': 0.0, 'gain': 0.0, 'q': 0.5,
        }

    ego_xy = ego_centers.detach().cpu().numpy()
    ego_scores = (score_ego.detach().cpu().numpy()
                  if score_ego is not None else
                  np.full(len(ego_xy), 0.5, dtype=np.float32))
    fused_centers = _box_centers(pred_fused)
    if fused_centers is None:
        fused_xy = np.empty((0, 2), dtype=np.float32)
        fused_scores = np.empty((0,), dtype=np.float32)
    else:
        fused_xy = fused_centers.detach().cpu().numpy()
        fused_scores = (score_fused.detach().cpu().numpy()
                        if score_fused is not None else
                        np.full(len(fused_xy), 0.5, dtype=np.float32))

    matches = {}
    if len(fused_xy):
        distances = np.linalg.norm(ego_xy[:, None, :] - fused_xy[None, :, :], axis=2)
        matches = _match_targets(distances)

    changes = []
    for ego_index, ego_score in enumerate(ego_scores):
        if ego_index in matches:
            change = float(fused_scores[matches[ego_index]]) - float(ego_score)
        else:
            change = -float(ego_score)
        changes.append(change)

    loss = sum(max(-value, 0.0) for value in changes)
    gain = sum(max(value, 0.0) for value in changes)
    q_value = (loss + 1e-6) / (loss + gain + 2e-6)
    n_ego = len(ego_xy)
    n_matched = len(matches)
    return {
        'detected': bool(
            n_ego >= MIN_EGO_BOXES and
            q_value >= LOSS_DOMINANCE_THRESHOLD),
        'n_ego': n_ego,
        'n_matched': n_matched,
        'n_missed': n_ego - n_matched,
        'loss': loss,
        'gain': gain,
        'q': q_value,
    }
