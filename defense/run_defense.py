# -*- coding: utf-8 -*-

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import datetime
import json
import os
import random
import re
import sys
import time


def _uses_v2x_transformer(arguments):
    yaml_path = None
    for index, value in enumerate(arguments):
        if value == '--hypes_yaml' and index + 1 < len(arguments):
            yaml_path = arguments[index + 1]
            break
        if value.startswith('--hypes_yaml='):
            yaml_path = value.split('=', 1)[1]
            break
    if not yaml_path:
        return False
    try:
        with open(yaml_path, 'r', encoding='utf-8') as handle:
            yaml_text = handle.read()
    except OSError:
        return False
    return re.search(r'(?m)^\s*core_method\s*:\s*point_pillar_transformer\s*$', yaml_text) is not None


V2X_SINGLE_THREAD = _uses_v2x_transformer(sys.argv[1:])
if V2X_SINGLE_THREAD:
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['MKL_NUM_THREADS'] = '1'
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['NUMEXPR_NUM_THREADS'] = '1'

import numpy as np
import torch
import tqdm
import yaml

from opencood.utils import eval_utils
from opencood.tools import train_utils

from defense_utils import (
    build_batch_with_lidar,
    compute_detection_metrics,
    extract_pose_from_batch,
    load_attacked_pose,
    load_model_and_dataset,
    print_detection_summary,
    save_stats_to_txt,
)
from detection import (
    CENTER_THRESHOLD,
    LOSS_DOMINANCE_THRESHOLD,
    run_fused_inference,
)
from fast_exact_nms import install_fast_exact_nms
from fast_recovery_voxel import process_pose_fast
from staged_recovery import correct_attacked_pose_staged
from universal_detection import (
    run_cached_ego_recovery,
    run_universal_detection,
    supports_fast_path,
)


class DeferredLoaderVoxelization(object):
    def __init__(self, max_points):
        self.max_points = int(max_points)

    def __call__(self, _points):
        return {
            'voxel_features': torch.empty((0, self.max_points, 4), dtype=torch.float32),
            'voxel_coords': torch.empty((0, 3), dtype=torch.int64),
            'voxel_num_points': torch.empty((0,), dtype=torch.int64),
        }


def get_args():
    parser = argparse.ArgumentParser(description='Q-only detection and staged recovery')
    parser.add_argument('--hypes_yaml', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--attacked_pose_path', required=True)
    parser.add_argument('--attack_ratio', type=float, default=0.5)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--dual_gpu', action='store_true')
    parser.add_argument('--max_frames', type=int, default=0)
    parser.add_argument('--save_path', default='')
    return parser.parse_args()


def set_reproducible(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def synchronize_cuda():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def inference_call(function, *args, **kwargs):
    with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
        return function(*args, **kwargs)


def timed_inference_call(function, *args, **kwargs):
    synchronize_cuda()
    start = time.perf_counter()
    result = inference_call(function, *args, **kwargs)
    synchronize_cuda()
    return result, time.perf_counter() - start


def ego_voxels_equal(first_batch, second_batch):
    first = first_batch['ego']['processed_lidar']
    second = second_batch['ego']['processed_lidar']
    first_mask = first['voxel_coords'][:, 0] == 0
    second_mask = second['voxel_coords'][:, 0] == 0
    for key in ('voxel_features', 'voxel_coords', 'voxel_num_points'):
        if not torch.equal(first[key][first_mask], second[key][second_mask]):
            return False
    return True


def install_model_acceleration(model):
    class_name = model.__class__.__name__
    if class_name == 'PointPillarTransformer':
        from fast_v2x_attention import install_fast_v2x_attention
        from fast_v2x_window_attention import install_fast_v2x_window_attention
        install_fast_v2x_attention()
        install_fast_v2x_window_attention()
    elif class_name == 'PointPillarFax':
        from fast_cobevt_attention import install_fast_cobevt_attention
        install_fast_cobevt_attention()


def new_binary_stats():
    return {'tp': 0, 'fp': 0, 'tn': 0, 'fn': 0}


def update_binary_stats(stats, truth, prediction):
    if truth:
        stats['tp' if prediction else 'fn'] += 1
    else:
        stats['fp' if prediction else 'tn'] += 1


def new_ap_stats():
    return {
        0.5: {'tp': [], 'fp': [], 'gt': 0},
        0.7: {'tp': [], 'fp': [], 'gt': 0},
    }


def update_ap(stats, result):
    pred_box, pred_score, gt_box = result
    if gt_box is None:
        raise ValueError('Missing GT')

    if pred_box is None or len(pred_box) == 0:
        for value in stats.values():
            value['gt'] += len(gt_box)
        return
    for iou in (0.5, 0.7):
        eval_utils.caluclate_tp_fp(pred_box, pred_score, gt_box, stats, iou)


def with_gt(result, gt_box):
    return result[0], result[1], gt_box


def evaluate_ap(name, stats, save_path):
    print('[{}]'.format(name))
    output_path = os.path.join(save_path, name)
    os.makedirs(output_path, exist_ok=True)
    eval_utils.eval_final_results(stats, output_path)


def print_timing(label, seconds, calls):
    average_ms = seconds * 1000.0 / calls if calls else 0.0
    fps = calls / seconds if seconds > 0.0 else 0.0
    print('{:18s}: {:10.4f} s total | {:9.3f} ms average | '
          '{:7.3f} FPS | {} calls'.format(label, seconds, average_ms, fps, calls))


def main():
    args = get_args()
    if not 0.0 <= args.attack_ratio <= 1.0:
        raise ValueError('--attack_ratio must be between 0 and 1')
    if args.max_frames < 0:
        raise ValueError('--max_frames must be non-negative')

    set_reproducible(args.seed)
    timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    save_path = args.save_path or os.path.join('results', 'q_' + timestamp)
    os.makedirs(save_path, exist_ok=True)

    if not getattr(yaml, '__with_libyaml__', False):
        raise RuntimeError('PyYAML with LibYAML is required')
    yaml.Loader = yaml.CLoader

    hypes, dataset, data_loader, model, device, attack_process = \
        load_model_and_dataset(args.hypes_yaml, args.model, is_sim=True)
    
    install_model_acceleration(model)
    ego_model = None
    ego_device = None
    detection_executor = None
    pose_executor = None
    if args.dual_gpu:
        if not supports_fast_path(model):
            raise ValueError('--dual_gpu currently supports CoBEVT and V2X-ViT only')
        ego_device = torch.device('cuda:1')
        ego_model = train_utils.create_model(hypes)
        ego_model.load_state_dict({
            key: value.detach().cpu()
            for key, value in model.state_dict().items()
        })
        ego_model.to(ego_device)
        ego_model.eval()
        for parameter in ego_model.parameters():
            parameter.requires_grad = False
        detection_executor = ThreadPoolExecutor(max_workers=2)
        pose_executor = ThreadPoolExecutor(max_workers=1)

    max_points_value = dataset.pre_processor.T
    max_points = int(max_points_value.item() if isinstance(max_points_value, torch.Tensor) else max_points_value)
    dataset.pre_processor.preprocess = DeferredLoaderVoxelization(max_points)
    install_fast_exact_nms()

    frame_count = len(dataset)
    if args.max_frames:
        frame_count = min(frame_count, args.max_frames)
    attack_count = int(frame_count * args.attack_ratio)
    requested_attacks = set(random.sample(range(frame_count), attack_count))
    with open(os.path.join(save_path, 'attacked_frames.txt'), 'w', encoding='utf-8') as handle:
        handle.write('\n'.join(str(value) for value in sorted(requested_attacks)))

    detection_stats = new_binary_stats()
    baseline_ap = new_ap_stats()
    no_defense_ap = new_ap_stats()
    recovered_ap = new_ap_stats()
    detection_seconds = 0.0
    detection_calls = 0
    recovery_seconds = 0.0
    recovery_calls = 0
    cached_recovery_calls = 0
    cached_recovery_fallbacks = 0
    recovery_failures = []
    skipped = {'single_cav': 0, 'no_neighbor_voxel': 0}

    log_path = os.path.join(save_path, 'frame_log.csv')
    fieldnames = (
        'frame_id', 'requested_attack', 'attack_loaded', 'gt_attacked',
        'detected', 'q', 'loss', 'gain', 'n_ego',
        'n_matched', 'n_missed', 'n_cavs', 'recovery_applied')
    with open(log_path, 'w', encoding='utf-8', newline='') as log_handle:
        writer = csv.DictWriter(log_handle, fieldnames=fieldnames)
        writer.writeheader()
        progress = tqdm.tqdm(total=frame_count, leave=True)
        for frame_id, batch_data in enumerate(data_loader):
            if frame_id >= frame_count:
                break
            progress.update(1)
            pose, base_data, lidar_points, car_ids = extract_pose_from_batch(batch_data)
            if pose.shape[0] <= 1:
                skipped['single_cav'] += 1
                continue

            requested = frame_id in requested_attacks
            add_pose = torch.zeros_like(pose)
            attack_loaded = False
            if requested:
                add_pose, attack_loaded = load_attacked_pose(args.attacked_pose_path, frame_id, pose, car_ids)
                if not attack_loaded:
                    raise RuntimeError('Missing attacked pose for frame {}'.format(frame_id))
            gt_attacked = requested and attack_loaded
            attacked_pose = pose + add_pose

            processed_clean = process_pose_fast(attack_process, base_data, lidar_points, pose)
            processed_attacked = process_pose_fast(attack_process, base_data, lidar_points, attacked_pose)
            if len(processed_clean.get('voxel_features', [])) == 0:
                skipped['no_neighbor_voxel'] += 1
                continue
            n_cavs = len(processed_clean['voxel_coords'][:, 0].unique())
            if n_cavs <= 1:
                skipped['no_neighbor_voxel'] += 1
                continue

            batch_clean = build_batch_with_lidar(batch_data, processed_clean)
            batch_attacked = build_batch_with_lidar(batch_data, processed_attacked)
            pose_future = None
            if pose_executor is not None:
                pose_future = pose_executor.submit(correct_attacked_pose_staged, attacked_pose, base_data, car_ids)
            detection_result, elapsed = timed_inference_call(
                run_universal_detection,
                model, batch_attacked, dataset, device,
                ego_model, ego_device, detection_executor)
            detection_seconds += elapsed
            detection_calls += 1
            detected, metrics, ego_result, fused_result = detection_result
            update_binary_stats(detection_stats, gt_attacked, detected)

            defended_result = fused_result
            recovery_applied = False
            if detected:
                synchronize_cuda()
                recovery_start = time.perf_counter()
                try:
                    if pose_future is None:
                        corrected_pose, _, _ = correct_attacked_pose_staged(attacked_pose, base_data, car_ids)
                    else:
                        corrected_pose, _, _ = pose_future.result()
                    processed_recovered = process_pose_fast(attack_process, base_data, lidar_points, corrected_pose)
                    if len(processed_recovered.get('voxel_features', [])) == 0:
                        raise RuntimeError('Recovered lidar has no voxels')
                    batch_recovered = build_batch_with_lidar(batch_data, processed_recovered)
                    use_cached_ego = (
                        metrics.get('_ego_spatial_feature') is not None and
                        ego_voxels_equal(batch_attacked, batch_recovered))
                    if use_cached_ego:
                        recovered_result = inference_call(
                            run_cached_ego_recovery,
                            model, batch_recovered, dataset, device,
                            metrics['_ego_spatial_feature'])
                        cached_recovery_calls += 1
                    else:
                        if supports_fast_path(model):
                            cached_recovery_fallbacks += 1
                        recovered_result = inference_call(
                            run_fused_inference,
                            model, batch_recovered, dataset, device,
                            include_gt=False)
                    defended_result = recovered_result
                    recovery_applied = True
                except Exception as error:
                    recovery_failures.append((frame_id, str(error)))
                    defended_result = ego_result
                synchronize_cuda()
                recovery_seconds += time.perf_counter() - recovery_start
                recovery_calls += 1

            baseline_result = inference_call(run_fused_inference, model, batch_clean, dataset, device, include_gt=True)
            gt_box = baseline_result[2]
            fused_result = with_gt(fused_result, gt_box)
            defended_result = with_gt(defended_result, gt_box)
            update_ap(baseline_ap, baseline_result)
            update_ap(no_defense_ap, fused_result)
            update_ap(recovered_ap, defended_result)
            writer.writerow({
                'frame_id': frame_id,
                'requested_attack': int(requested),
                'attack_loaded': int(attack_loaded),
                'gt_attacked': int(gt_attacked),
                'detected': int(detected),
                'q': '{:.10g}'.format(metrics['q']),
                'loss': '{:.10g}'.format(metrics['loss']),
                'gain': '{:.10g}'.format(metrics['gain']),
                'n_ego': metrics['n_ego'],
                'n_matched': metrics['n_matched'],
                'n_missed': metrics['n_missed'],
                'n_cavs': n_cavs,
                'recovery_applied': int(recovery_applied),
            })
        progress.close()

    if detection_executor is not None:
        detection_executor.shutdown(wait=True)
    if pose_executor is not None:
        pose_executor.shutdown(wait=True)

    print('\n[Detection Performance]')
    detection_metrics = compute_detection_metrics(**detection_stats)
    print_detection_summary(detection_metrics)
    save_stats_to_txt(detection_metrics, save_path, 'detection_metrics_q.txt')

    print('\n[3D Detection AP]')
    evaluate_ap('Baseline_No_Attack', baseline_ap, save_path)
    evaluate_ap('No_Defense_Under_Attack', no_defense_ap, save_path)
    evaluate_ap('Detect_Plus_Recover', recovered_ap, save_path)

    print('\n[Defense Timing]')
    print_timing('Detection', detection_seconds, detection_calls)
    print_timing('Recovery pipeline', recovery_seconds, recovery_calls)
    with open(os.path.join(save_path, 'timing_summary.json'), 'w', encoding='utf-8') as handle:
        json.dump({
            'detection_seconds': detection_seconds,
            'detection_calls': detection_calls,
            'recovery_seconds': recovery_seconds,
            'recovery_calls': recovery_calls,
            'cached_recovery_calls': cached_recovery_calls,
            'cached_recovery_fallbacks': cached_recovery_fallbacks,
        }, handle, indent=2)

    if recovery_failures:
        print('Recovery failures: {} (first: frame {}: {})'.format(len(recovery_failures), recovery_failures[0][0], recovery_failures[0][1]))
    #print('Skipped: {}'.format(skipped))
    print('All results saved to: {}'.format(save_path))


if __name__ == '__main__':
    main()

