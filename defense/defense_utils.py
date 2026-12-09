# -*- coding: utf-8 -*-
"""Model, dataset, pose, and metric utilities for the final defense."""

import copy
import os
import random

import numpy as np
import torch
from torch.utils.data import DataLoader

import opencood.hypes_yaml.yaml_utils as yaml_utils
from opencood.data_utils.datasets import build_dataset
from opencood.data_utils.datasets.attack_process import Attack_Process
from opencood.data_utils.datasets.basedataset import BaseDataset
from opencood.tools import train_utils


def _seed_loader_worker(_worker_id):
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def _add_independent_loc_noise(self, pose, xyz_std, ryp_std):
    xyz_noise = np.random.normal(0, xyz_std, 3)
    angle_noise = np.random.normal(0, ryp_std, 3)
    return [
        pose[0] + xyz_noise[0],
        pose[1] + xyz_noise[1],
        pose[2] + xyz_noise[2],
        pose[3],
        pose[4] + angle_noise[1],
        pose[5],
    ]

BaseDataset.add_loc_noise = _add_independent_loc_noise

def load_model_and_dataset(hypes_yaml_path, model_path, is_sim=True):
    hypes = yaml_utils.load_yaml(hypes_yaml_path, None)
    print('Building dataset...')
    dataset = build_dataset(hypes, visualize=True, train=False, isSim=is_sim)
    loader_generator = torch.Generator()
    loader_generator.manual_seed(int(hypes.get('wild_setting', {}).get('seed', 0)))
    data_loader = DataLoader(
        dataset, batch_size=1, num_workers=2,
        collate_fn=dataset.collate_batch_test,
        shuffle=False, pin_memory=False, drop_last=False,
        worker_init_fn=_seed_loader_worker,
        generator=loader_generator)
    if hypes.get('wild_setting', {}).get('loc_err', False):
        print('Localization noise RNG: independent and reproducible')
    print('{} frames found.'.format(len(dataset)))

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = train_utils.create_model(hypes).to(device)
    checkpoint = torch.load(model_path, map_location='cpu')
    model_state = model.state_dict()
    matched = {
        key: value for key, value in checkpoint.items()
        if key in model_state and value.shape == model_state[key].shape
    }
    model_state.update(matched)
    model.load_state_dict(model_state)
    #print('Model: {}/{} params matched.'.format(len(matched), len(model_state)))
    for parameter in model.parameters():
        parameter.requires_grad = False
    model.eval()

    attack_process = Attack_Process(hypes, train=False)
    return hypes, dataset, data_loader, model, device, attack_process


def extract_pose_from_batch(batch_data):
    base_data = batch_data['ego']['base_data_dict'][0]
    lidar_points = batch_data['ego']['processered_lidar_np']
    poses = []
    car_ids = []
    for car_id in base_data:
        parameters = base_data[car_id]['params']
        poses.append([
            parameters['delay_cav_lidar_pose'],
            parameters['cur_ego_lidar_pose'],
        ])
        car_ids.append(str(car_id))
    return torch.tensor(poses).float(), base_data, lidar_points, car_ids


def load_attacked_pose(attacked_pose_path, frame_id, pose, car_ids):
    add_pose = torch.zeros_like(pose)
    attack_file = os.path.join(attacked_pose_path, '{}.npy'.format(frame_id))
    if not os.path.exists(attack_file):
        return add_pose, False

    saved = torch.load(attack_file, map_location='cpu')
    file_add_pose = saved['add_pose']
    file_car_ids = [str(value) for value in saved['car_id']]
    id_to_index = {car_id: index for index, car_id in enumerate(file_car_ids)}
    matched = 0
    for current_index, car_id in enumerate(car_ids):
        if car_id in id_to_index:
            add_pose[current_index] = file_add_pose[id_to_index[car_id]]
            matched += 1

    if matched == 0:
        count = min(add_pose.shape[0], file_add_pose.shape[0])
        add_pose[:count] = file_add_pose[:count]
        print('[WARNING] frame {}: CAV IDs do not match; using positional '
              'alignment'.format(frame_id))
    return add_pose, True


def build_batch_with_lidar(batch_data, processed_lidar):
    batch = copy.copy(batch_data)
    batch['ego'] = copy.copy(batch_data['ego'])
    batch['ego']['processed_lidar'] = processed_lidar
    batch['ego']['transformation_matrix'] = torch.eye(4).float()
    batch['ego'].pop('base_data_dict', None)
    batch['ego'].pop('processered_lidar_np', None)
    return batch


def compute_detection_metrics(tp, fp, tn, fn):
    total = tp + fp + tn + fn
    accuracy = (tp + tn) / total if total else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    f1 = 2.0 * precision * recall / (precision + recall + 1e-8)
    return {
        'total': total, 'tp': tp, 'fp': fp, 'tn': tn, 'fn': fn,
        'accuracy': accuracy, 'precision': precision, 'recall': recall,
        'fpr': fpr, 'f1': f1,
    }


def print_detection_summary(stats):
    print('=' * 55)
    print('[Detection Performance]')
    for key, value in stats.items():
        if isinstance(value, float):
            print('{:12s}: {:.4f}'.format(key, value))
        else:
            print('{:12s}: {}'.format(key, value))
    print('=' * 55)


def save_stats_to_txt(stats, save_path, filename):
    os.makedirs(save_path, exist_ok=True)
    output_path = os.path.join(save_path, filename)
    with open(output_path, 'w', encoding='utf-8') as handle:
        for key, value in stats.items():
            if isinstance(value, float):
                handle.write('{}: {:.4f}\n'.format(key, value))
            else:
                handle.write('{}: {}\n'.format(key, value))
    print('Saved -> {}'.format(output_path))
