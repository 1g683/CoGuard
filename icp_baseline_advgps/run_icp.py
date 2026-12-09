import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFENSE = HERE.parent/'defense'
sys.path.insert(0, str(HERE.parents[2]))
sys.path.insert(0, str(DEFENSE))
import numpy as np
import torch
import open3d as o3d
import tqdm
import run_defense as runner
from defense_utils import (load_model_and_dataset, extract_pose_from_batch,
                           load_attacked_pose, build_batch_with_lidar)
from fast_recovery_voxel import process_pose_fast, _fast_voxelize
from detection import run_fused_inference
from opencood.utils import box_utils
from opencood.utils.pcd_utils import mask_points_by_range
from opencood.utils.transformation_utils import x1_to_x2, dist_two_pose
from registration import align_neighbors


def rebuild(process, clouds, transforms):
    features = []
    for cloud, transform in zip(clouds, transforms):
        points = torch.as_tensor(np.asarray(cloud), dtype=torch.float32).clone()
        points[:, :3] = box_utils.project_points_by_matrix_torch(points[:, :3], torch.as_tensor(transform, dtype=torch.float32))
        points = mask_points_by_range(points, process.hypes['preprocess']['cav_lidar_range'])
        feature = _fast_voxelize(process.pre_processor, points)
        if not len(feature['voxel_coords']):
            raise RuntimeError('Empty corrected CAV voxels; review cohort rather than silently drop')
        features.append({k: v.clone() if isinstance(v, torch.Tensor) else np.array(v, copy=True)
                         for k, v in feature.items()})
    merged = process.merge_features_to_dict(features)
    merged = process.merge_features_to_dict([merged])
    return process.pre_processor.collate_batch(merged)


def cpu_result(result):
    boxes, scores = result[:2]
    return (torch.empty((0,8,3)) if boxes is None else boxes.detach().float().cpu(),
            torch.empty(0) if scores is None else scores.detach().float().cpu())


def update_ap(stats, result, gt):
    if not len(result[0]):
        for values in stats.values():
            values['gt'] += len(gt)
    else:
        runner.update_ap(stats, (result[0], result[1], gt))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('hypes_yaml','model','attacked_pose_path','save_path'):
        p.add_argument('--'+key, required=True)
    p.add_argument('--attacked_frames_file')
    p.add_argument('--attack_ratio', type=float, default=.5)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--max_frames', type=int, default=0)
    p.add_argument('--icp_voxel', type=float, default=.5)
    p.add_argument('--icp_max_distance', type=float, default=3.)
    p.add_argument('--icp_iterations', type=int, default=50)
    a = p.parse_args()
    if a.max_frames < 0 or not 0<=a.attack_ratio<=1 or a.icp_voxel < 0 or a.icp_max_distance<=0 or a.icp_iterations<1:
        p.error('Invalid frame/ICP settings')
    out = Path(a.save_path)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError('Use a new empty save_path')
    out.mkdir(parents=True, exist_ok=True)
    runner.set_reproducible(a.seed)
    h, dataset, loader, model, device, process = load_model_and_dataset(a.hypes_yaml,a.model)
    model.load_state_dict(torch.load(a.model,map_location='cpu'),strict=True)
    runner.install_fast_exact_nms()
    if a.attacked_frames_file:
        attacks = {int(x) for x in Path(a.attacked_frames_file).read_text().split()}
    else:
        frame_count = (min(len(dataset), a.max_frames) if a.max_frames else len(dataset))
        attacks = set(random.Random(a.seed).sample(range(frame_count), int(frame_count * a.attack_ratio)))
    if any(x<0 or x>=len(dataset) for x in attacks):
        raise ValueError('Attack frame IDs outside dataset')
    config = {'args':vars(a), 'open3d_version':o3d.__version__,
        'method':'Open3D point-to-point rigid ICP, no scaling, full SE(3)',
        'protocol':'all effective frames, every neighbor; no Q/GT trigger, no staged correction or attack-budget clipping',
        'timing_scope':'receiver: cloud preparation/downsample + all-neighbor ICP + corrected revoxelization/full fusion/postprocess; excludes network transmission, loader, original clean/attack evaluation forwards',
        'source_hashes':{str(f.relative_to(HERE)):hashlib.sha256(f.read_bytes()).hexdigest() for f in HERE.rglob('*.py')}}
    (out/'config.json').write_text(json.dumps(config,indent=2))
    (out/'attacked_frames.txt').write_text('\n'.join(map(str,sorted(attacks))))
    names = ('Baseline_No_Attack','No_Defense_Under_Attack','ICP_Corrected_Intermediate')
    stats = {name:runner.new_ap_stats() for name in names}
    skipped = {'single_cav':0,'no_neighbor_voxel':0}
    elapsed_total = registration_total = rebuild_total = 0.
    evaluated = applied = kept_count = 0
    def infer(batch,gt=False):
        return runner.inference_call(run_fused_inference,model,batch,dataset,device,include_gt=gt)
    with torch.no_grad(), (out/'frame_log.jsonl').open('w') as frame_log, (out/'neighbor_log.jsonl').open('w') as neighbor_log:
        for frame_id,batch in enumerate(tqdm.tqdm(loader)):
            if a.max_frames and frame_id>=a.max_frames:
                break
            pose,base,clouds,ids = extract_pose_from_batch(batch)
            if len(pose)<=1:
                skipped['single_cav']+=1
                continue
            clean_voxels = process_pose_fast(process,base,clouds,pose)
            if not len(clean_voxels.get('voxel_features',[])) or len(clean_voxels['voxel_coords'][:,0].unique())<=1:
                skipped['no_neighbor_voxel']+=1
                continue
            ego = next(v for v in base.values() if v['ego'])
            kept = [i for i,v in enumerate(base.values()) if dist_two_pose(v['params']['lidar_pose'],ego['params']['lidar_pose'])<=70]
            if not next(iter(base.values()))['ego'] or kept[0]!=0:
                raise ValueError('Expected ego first')
            if len(kept)!=len(clouds[0]) or len(kept)!=int(batch['ego']['record_len'].item()):
                raise ValueError('CAV/cloud order mismatch')
            delta = torch.zeros_like(pose)
            if frame_id in attacks:
                saved = torch.load(Path(a.attacked_pose_path)/'{}.npy'.format(frame_id),map_location='cpu')
                saved_ids = [str(x) for x in saved['car_id']]
                if len(saved_ids)!=len(set(saved_ids)) or not {str(ids[i]) for i in kept if i!=0}.issubset(saved_ids):
                    raise ValueError('Saved attack IDs do not cover neighbors')
                delta,ok = load_attacked_pose(a.attacked_pose_path,frame_id,pose,ids)
                if not ok:
                    raise FileNotFoundError('Missing saved attack')
            received = (pose+delta).detach().cpu().numpy().astype(np.float64)
            if torch.any(delta[0]!=0):
                raise ValueError('Attack changes trusted ego pose')
            reference = received[0,1]
            if not np.allclose(received[kept,1],reference,atol=1e-4,rtol=0):
                raise ValueError('CAV target reference frames differ')
            runner.synchronize_cuda()
            start = time.perf_counter()
            initial = [np.asarray(x1_to_x2(received[i,0].tolist(),reference.tolist())) for i in kept]
            corrected,logs = align_neighbors(clouds[0],initial,a.icp_voxel, a.icp_max_distance,a.icp_iterations)
            registration_end = time.perf_counter()
            recovered_voxels = rebuild(process,clouds[0],corrected)
            defended = cpu_result(infer(build_batch_with_lidar(batch,recovered_voxels)))
            runner.synchronize_cuda()
            end = time.perf_counter()
            elapsed_total += end-start
            registration_total += registration_end-start
            rebuild_total += end-registration_end
            attack_result = cpu_result(infer(build_batch_with_lidar(batch, process_pose_fast(process,base,clouds,pose+delta))))
            clean_result = infer(build_batch_with_lidar(batch,clean_voxels),gt=True)
            if clean_result[2] is None:
                raise ValueError('Missing GT for evaluation')
            gt = clean_result[2].detach().float().cpu()
            for name,result in zip(names,(cpu_result(clean_result),attack_result,defended)):
                update_ap(stats[name],result,gt)
            for record in logs:
                record.update(frame_id=frame_id,cav_id=str(ids[kept[record['agent_index']]]))
                neighbor_log.write(json.dumps(record)+'\n')
                applied += int(record['status']=='applied')
                kept_count += int(record['status']!='applied')
            frame_log.write(json.dumps({'frame_id':frame_id,'gt_attacked':frame_id in attacks,
                'n_agents':len(kept),'receiver_seconds':end-start,
                'registration_seconds':registration_end-start,
                'rebuild_forward_seconds':end-registration_end})+'\n')
            frame_log.flush()
            neighbor_log.flush()
            evaluated+=1
    for name in names:
        runner.evaluate_ap(name,stats[name],str(out))
    summary = {'frames':evaluated,'skipped':skipped,
        'icp_receiver_seconds':elapsed_total,
        'icp_receiver_ms':1000*elapsed_total/evaluated if evaluated else None,
        'registration_seconds':registration_total,'rebuild_forward_seconds':rebuild_total,
        'applied_neighbors':applied,'kept_received_neighbors':kept_count,
        'timing_scope':config['timing_scope']}
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    print('\n[Defense Timing]')
    print('ICP receiver processing : {:10.4f} s total | {:9.3f} ms average | {:7.3f} FPS | {} calls'.format(
        elapsed_total,1000*elapsed_total/evaluated if evaluated else 0.,
        evaluated/elapsed_total if elapsed_total else 0.,evaluated))


if __name__=='__main__':
    main()
