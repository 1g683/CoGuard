import argparse
import copy
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
DEFENSE = HERE.parent / 'defense'
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(DEFENSE))
sys.path.insert(0, str(HERE / 'upstream'))
import numpy as np
import torch
import tqdm
from CBM_torch import CBM
from geometry import corners_to_hwl, reflect_for_cbm, transform_points
from welsch_backend import fit_planar_welsch
from timing_report import print_timing, receiver_seconds
import run_defense as runner
from defense_utils import (load_model_and_dataset, extract_pose_from_batch,
                           load_attacked_pose, build_batch_with_lidar)
from fast_recovery_voxel import process_pose_fast, _fast_voxelize
from detection import run_fused_inference
from opencood.utils.transformation_utils import x1_to_x2, dist_two_pose
from opencood.utils import box_utils
from opencood.utils.pcd_utils import mask_points_by_range

UPSTREAM_COMMIT = '49d16445e9dcdb24678ce0abefa313d79965b4da'


def cpu_result(result):
    boxes, scores = result[:2]
    return (torch.empty((0, 8, 3)) if boxes is None else boxes.detach().float().cpu(),
            torch.empty(0) if scores is None else scores.detach().float().cpu())


def own_voxels(process, points):
    points = torch.as_tensor(np.ascontiguousarray(points, dtype=np.float32)).clone()
    points = mask_points_by_range(points, process.hypes['preprocess']['cav_lidar_range'])
    if not len(points):
        raise RuntimeError('Empty CAV cloud; do not silently change evaluation cohort')
    feature = _fast_voxelize(process.pre_processor, points)
    result = {k: v.clone() if isinstance(v, torch.Tensor) else np.array(v, copy=True) for k, v in feature.items()}
    if not len(result['voxel_coords']):
        raise RuntimeError('Empty CAV voxels')
    return result


def collate_features(process, features):
    merged = process.merge_features_to_dict(features)
    merged = process.merge_features_to_dict([merged])
    return process.pre_processor.collate_batch(merged)


def single_batch(template, feature, process, agent_index):
    data = copy.copy(template['ego'])
    data.pop('base_data_dict', None)
    data.pop('processered_lidar_np', None)
    data['processed_lidar'] = collate_features(process, [feature])
    data['record_len'] = torch.ones_like(data['record_len'])
    data['transformation_matrix'] = torch.eye(4)
    for name in ('pairwise_t_matrix', 'spatial_correction_matrix'):
        if name in data:
            data[name] = torch.eye(4, dtype=data[name].dtype, device=data[name].device).expand_as(data[name]).clone()
    if 'prior_encoding' in data:
        prior = torch.zeros_like(data['prior_encoding'])
        prior[:, 0] = data['prior_encoding'][:, agent_index]
        if prior.shape[-1] != 3:
            raise RuntimeError('Review unknown prior_encoding layout')
        prior[:, 0, 1] = 0
        data['prior_encoding'] = prior
    return {'ego': data}


def associate_and_correct(matcher, ego, neighbor, initial):
    target = corners_to_hwl(ego.numpy())
    source = corners_to_hwl(neighbor.numpy())
    record = {'ego_boxes': len(target), 'neighbor_boxes': len(source)}
    if len(target) < 2 or len(source) < 2:
        record.update(status='insufficient_detections', matches=[])
        return initial.copy(), record
    target_rh = reflect_for_cbm(target)
    source_rh, initial_rh = reflect_for_cbm(source, initial)
    pairs = matcher(target_rh, source_rh, initial_rh).detach().cpu().numpy().astype(int)
    if pairs.ndim != 2 or pairs.shape[1] != 2:
        raise RuntimeError('Unexpected official CBM output')
    if len(np.unique(pairs[:, 0])) != len(pairs) or len(np.unique(pairs[:, 1])) != len(pairs):
        raise RuntimeError('CBM did not return one-to-one correspondences')
    projected = transform_points(source[:, :3], initial)
    correction, status, solver_info = fit_planar_welsch(target[pairs[:, 0], :2], projected[pairs[:, 1], :2], target_support=target[:, :2])
    record['robust_backend'] = solver_info
    record.update(status=status, matches=pairs.tolist(),
                  correction_matrix=correction.tolist(),
                  xy_correction=correction[:2, 3].tolist(),
                  yaw_correction_deg=float(np.rad2deg(np.arctan2(correction[1, 0], correction[0, 0]))))
    if len(pairs):
        before = target[pairs[:, 0], :2] - projected[pairs[:, 1], :2]
        after = target[pairs[:, 0], :2] - transform_points(projected, correction)[pairs[:, 1], :2]
        record.update(match_rmse_before=float(np.sqrt(np.mean(np.sum(before**2, axis=1)))),
                      match_rmse_after=float(np.sqrt(np.mean(np.sum(after**2, axis=1)))))
    return correction @ initial, record


def late_fusion(local, transforms, nms_threshold, roi):
    boxes, scores = [], []
    for (b, s), transform in zip(local, transforms):
        if len(b):
            boxes.append(torch.from_numpy(transform_points(b.numpy(), transform)).float())
            scores.append(s)
    if not boxes:
        return torch.empty((0, 8, 3)), torch.empty(0)
    boxes, scores = torch.cat(boxes), torch.cat(scores)
    valid = ((boxes[:, :, :2] >= torch.tensor(roi[:2])).all(2) & (boxes[:, :, :2] <= torch.tensor(roi[3:5])).all(2)).all(1)
    boxes, scores = boxes[valid], scores[valid]
    keep = box_utils.nms_rotated(boxes[:, :4, :2], scores, nms_threshold)
    return boxes[keep], scores[keep]


def update_ap(stats, prediction, gt):
    if not len(prediction[0]):
        for value in stats.values():
            value['gt'] += len(gt)
    else:
        runner.update_ap(stats, (prediction[0], prediction[1], gt))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('hypes_yaml', 'model', 'attacked_pose_path', 'save_path'):
        parser.add_argument('--' + key, required=True)
    parser.add_argument('--attacked_frames_file')
    parser.add_argument('--attack_ratio', type=float, default=0.5)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--max_frames', type=int, default=0)
    a = parser.parse_args()
    if a.max_frames < 0 or not 0 <= a.attack_ratio <= 1:
        parser.error('Invalid frame count or attack ratio')
    out = Path(a.save_path)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError('Use a new empty save_path')
    out.mkdir(parents=True, exist_ok=True)
    runner.set_reproducible(a.seed)
    h, dataset, loader, model, device, process = load_model_and_dataset(a.hypes_yaml, a.model)
    checkpoint = torch.load(a.model, map_location='cpu')
    model.load_state_dict(checkpoint, strict=True)
    runner.install_fast_exact_nms()
    defaults = dict(sigma1=10*math.pi/180, sigma2=3, sigma3=1, absolute_dis_lim=20)
    matcher = CBM(SimpleNamespace(**defaults))
    matcher.device = device
    if a.attacked_frames_file:
        requested = {int(x) for x in Path(a.attacked_frames_file).read_text().split()}
    else:
        requested = set(random.Random(a.seed).sample(range(len(dataset)), int(len(dataset)*a.attack_ratio)))
    if any(x < 0 or x >= len(dataset) for x in requested):
        raise ValueError('Attack mask contains indices outside this dataset')
    names = ('Baseline_No_Attack', 'No_Defense_Under_Attack', 'CBM_OfficialMatcher_WelschMM_Late')
    stats = {name: runner.new_ap_stats() for name in names}
    roi = list(h['postprocess'].get('gt_range', h['preprocess']['cav_lidar_range']))
    nms_threshold = float(h['postprocess']['nms_thresh'])
    config = {'args': vars(a), 'official_commit': UPSTREAM_COMMIT,
              'official_matcher_defaults': defaults, 'nms_threshold': nms_threshold,
              'evaluation_roi': roi, 'solver': 'fixed-match planar Welsch MM with safeguarded Anderson history=5',
              'robust_settings': {'max_iterations_per_scale':1000,'tolerance':1e-5,
                  'nu_max':'max(3*median initial matched residual,nu_min)',
                  'nu_min':'median of target six-neighbor median distances / (3*sqrt(3))',
                  'scale_update':'halve to nu_min','correspondences':'fixed CBM matches'},
              'protocol': 'all evaluated frames and all participating neighbors; no Q or GT trigger',
              'limitations': 'SE(2); paper-formula backend implemented in NumPy; CBM-specific unpublished scale settings unavailable; RICP dense-cloud scale recipe adapted to sparse target centers',
              'source_hashes': {str(p.relative_to(HERE)): hashlib.sha256(p.read_bytes()).hexdigest() for p in HERE.rglob('*.py')}}
    (out/'config.json').write_text(json.dumps(config, indent=2))
    (out/'attacked_frames.txt').write_text('\n'.join(map(str, sorted(requested))))
    skipped = {'single_cav': 0, 'no_neighbor_voxel': 0}
    timing = {key: 0. for key in ('single_vehicle', 'cbm_matching_welsch', 'late_fusion')}
    evaluated = 0
    def infer(batch, gt=False):
        return runner.inference_call(run_fused_inference, model, batch, dataset, device, include_gt=gt)
    with torch.no_grad(), (out/'frame_log.jsonl').open('w') as frames_log, (out/'neighbor_log.jsonl').open('w') as neighbors_log:
        for frame_id, batch in enumerate(tqdm.tqdm(loader)):
            if a.max_frames and frame_id >= a.max_frames:
                break
            pose, base, clouds, ids = extract_pose_from_batch(batch)
            if len(pose) <= 1:
                skipped['single_cav'] += 1
                continue
            clean_voxels = process_pose_fast(process, base, clouds, pose)
            if not len(clean_voxels.get('voxel_features', [])) or len(clean_voxels['voxel_coords'][:, 0].unique()) <= 1:
                skipped['no_neighbor_voxel'] += 1
                continue
            ego_entry = next(v for v in base.values() if v['ego'])
            kept = [i for i, v in enumerate(base.values())
                    if dist_two_pose(v['params']['lidar_pose'], ego_entry['params']['lidar_pose']) <= 70]
            if not next(iter(base.values()))['ego'] or kept[0] != 0:
                raise ValueError('Expected ego first')
            if len(kept) != len(clouds[0]) or len(kept) != int(batch['ego']['record_len'].item()):
                raise ValueError('CAV order/cloud count mismatch')
            delta = torch.zeros_like(pose)
            if frame_id in requested:
                saved = torch.load(Path(a.attacked_pose_path)/'{}.npy'.format(frame_id), map_location='cpu')
                saved_ids = [str(x) for x in saved['car_id']]
                if len(saved_ids) != len(set(saved_ids)) or not set(str(ids[i]) for i in kept if i != 0).issubset(saved_ids):
                    raise ValueError('Attack CAV IDs do not cover participating vehicles')
                delta, loaded = load_attacked_pose(a.attacked_pose_path, frame_id, pose, ids)
                if not loaded:
                    raise FileNotFoundError('Missing saved attack')
            received = (pose+delta).cpu().numpy().astype(np.float64)
            if torch.any(delta[0] != 0):
                raise ValueError('Attack modifies trusted ego pose')
            reference = received[0, 1]
            if not np.allclose(received[kept, 1], reference, atol=1e-4, rtol=0):
                raise ValueError('Per-CAV target frames differ; review attack pose representation')
            runner.synchronize_cuda()
            start = time.perf_counter()
            local = []
            for agent_index, points in enumerate(clouds[0]):
                feature = own_voxels(process, points)
                local.append(cpu_result(infer(single_batch(batch, feature, process, agent_index))))
            runner.synchronize_cuda()
            timing['single_vehicle'] += time.perf_counter()-start
            start = time.perf_counter()
            ego_to_current = np.asarray(x1_to_x2(received[0, 0].tolist(), reference.tolist()))
            initial_local = [np.asarray(x1_to_x2(received[i, 0].tolist(), received[0, 0].tolist())) for i in kept]
            corrected_current = [ego_to_current @ initial_local[0]]
            frame_neighbors = []
            for agent_index in range(1, len(kept)):
                corrected_local, record = associate_and_correct(matcher, local[0][0], local[agent_index][0], initial_local[agent_index])
                corrected_current.append(ego_to_current @ corrected_local)
                record.update(frame_id=frame_id, cav_id=str(ids[kept[agent_index]]))
                frame_neighbors.append(record)
            runner.synchronize_cuda()
            timing['cbm_matching_welsch'] += time.perf_counter()-start
            start = time.perf_counter()
            calibrated_late = late_fusion(local, corrected_current, nms_threshold, roi)
            timing['late_fusion'] += time.perf_counter()-start
            original_attack = cpu_result(infer(build_batch_with_lidar(batch, process_pose_fast(process, base, clouds, pose+delta))))
            original_clean = infer(build_batch_with_lidar(batch, clean_voxels), gt=True)
            gt = original_clean[2]
            if gt is None:
                raise ValueError('Missing evaluation GT')
            gt = gt.detach().float().cpu()
            results = (cpu_result(original_clean), original_attack, calibrated_late)
            for name, result in zip(names, results):
                update_ap(stats[name], result, gt)
            frames_log.write(json.dumps({'frame_id': frame_id,
                'gt_attacked': frame_id in requested, 'agents': len(kept),
                'applied_neighbors': sum(x['status']=='applied' for x in frame_neighbors),
                'neighbors': frame_neighbors})+'\n')
            for record in frame_neighbors:
                neighbors_log.write(json.dumps(record)+'\n')
            frames_log.flush()
            neighbors_log.flush()
            evaluated += 1
    for name in names:
        runner.evaluate_ap(name, stats[name], str(out))
    late = sum(timing[k] for k in ('single_vehicle','cbm_matching_welsch','late_fusion'))
    summary = {'frames': evaluated, 'skipped': skipped, 'stage_seconds': timing,
               'method': 'CBM_OfficialMatcher_WelschMM_Late',
               'cbm_late_serial_total_ms': late*1000/evaluated if evaluated else None,
               'timing_scope': 'stage_seconds also records local detection; printed receiver time includes matching/Welsch-MM and box transformation/NMS'}
    receiver = receiver_seconds(summary)
    summary['cbm_receiver_seconds'] = receiver
    summary['cbm_receiver_ms'] = receiver*1000/evaluated if evaluated else None
    summary['printed_timing_scope'] = ('receiver-side object-level late fusion: matching/Welsch-MM '
        '+ box transformation/ROI filtering/NMS; excludes local detection input generation, '
        'communication, loader and original-model evaluation forwards')
    (out/'summary.json').write_text(json.dumps(summary, indent=2))
    print_timing(summary)


if __name__ == '__main__':
    main()
