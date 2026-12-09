# -*- coding: utf-8 -*-
"""Q detection with unchanged model fast paths and recovery cache."""

import copy
from collections import OrderedDict
from concurrent.futures import Future

import torch

from opencood.models.sub_modules.fuse_utils import regroup
from opencood.tools import train_utils

from detection import (
    _outputs_to_float,
    compute_detection_evidence,
    extract_ego_only_lidar,
)


FAST_MODEL_CLASSES = frozenset({
    'PointPillarFax',
    'PointPillarTransformer',
})


def supports_fast_path(model):
    return model.__class__.__name__ in FAST_MODEL_CLASSES


def _make_ego_only_batch(fused_batch):
    ego_batch = copy.copy(fused_batch)
    ego_batch['ego'] = copy.copy(fused_batch['ego'])
    ego_data = ego_batch['ego']
    ego_data['processed_lidar'] = extract_ego_only_lidar(fused_batch['ego']['processed_lidar'])
    record_len = fused_batch['ego']['record_len']
    if record_len.numel() != 1:
        raise ValueError('The detector requires batch size 1')
    ego_data['record_len'] = torch.ones_like(record_len)
    return ego_batch


def _slice_batch_output(output_dict, index):
    result = {}
    for key, value in output_dict.items():
        if (isinstance(value, torch.Tensor) and value.ndim > 0 and value.shape[0] == 2):
            result[key] = value[index:index + 1]
        else:
            result[key] = value
    return result


def _finish_detection(pred_ego, score_ego, pred_fused, score_fused):
    metrics = compute_detection_evidence(pred_ego, score_ego, pred_fused, score_fused)
    return (
        metrics['detected'], metrics,
        (pred_ego, score_ego, None),
        (pred_fused, score_fused, None),
    )


def _run_generic_detection(model, batch_fused, dataset, device):
    with torch.no_grad():
        fused_batch = train_utils.to_device(batch_fused, device)
        ego_batch = _make_ego_only_batch(fused_batch)
        ego_output = OrderedDict([('ego', _outputs_to_float(model(ego_batch['ego'])))])
        fused_output = OrderedDict([('ego', _outputs_to_float(model(fused_batch['ego'])))])
        with torch.cuda.amp.autocast(enabled=False):
            pred_ego, score_ego = dataset.post_processor.post_process(ego_batch, ego_output)
            pred_fused, score_fused = dataset.post_processor.post_process(fused_batch, fused_output)
    return _finish_detection(pred_ego, score_ego, pred_fused, score_fused)


def _encode_pointpillar(model, data_dict):
    processed = data_dict['processed_lidar']
    features = {
        'voxel_features': processed['voxel_features'],
        'voxel_coords': processed['voxel_coords'],
        'voxel_num_points': processed['voxel_num_points'],
        'record_len': data_dict['record_len'],
    }
    features = model.pillar_vfe(features)
    features = model.scatter(features)
    features = model.backbone(features)
    spatial = features['spatial_features_2d']
    if getattr(model, 'shrink_flag', False):
        spatial = model.shrink_conv(spatial)
    if getattr(model, 'compression', False):
        spatial = model.naive_compressor(spatial)
    return spatial


def _fusion_from_spatial(model, spatial, data_dict, include_ego_view):
    class_name = model.__class__.__name__
    if class_name not in FAST_MODEL_CLASSES:
        raise ValueError('No fast fusion path for {}'.format(class_name))

    record_len = data_dict['record_len']
    if record_len.numel() != 1:
        raise ValueError('The fast path requires batch size 1')
    if include_ego_view:
        fusion_spatial = torch.cat([spatial[:1], spatial], dim=0)
        fusion_record_len = torch.cat([torch.ones_like(record_len), record_len], dim=0)
    else:
        fusion_spatial = spatial
        fusion_record_len = record_len

    grouped, mask = regroup(fusion_spatial, fusion_record_len, model.max_cav)
    if class_name == 'PointPillarFax':
        height, width = grouped.shape[3:5]
        communication_mask = mask[:, None, None, None, :].repeat(1, height, width, 1, 1)
        fused_features = model.fusion_net(grouped, communication_mask)
    else:
        prior = data_dict['prior_encoding']
        correction = data_dict['spatial_correction_matrix']
        if include_ego_view:
            prior = torch.cat([prior, prior], dim=0)
            correction = torch.cat([correction, correction], dim=0)
        prior = prior.unsqueeze(-1).unsqueeze(-1).repeat(1, 1, 1, grouped.shape[3], grouped.shape[4])
        grouped = torch.cat([grouped, prior], dim=2)
        grouped = grouped.permute(0, 1, 3, 4, 2)
        fused_features = model.fusion_net(grouped, mask, correction).permute(0, 3, 1, 2)

    return {
        'psm': model.cls_head(fused_features),
        'rm': model.reg_head(fused_features),
    }


def _run_fast_detection(model, batch_fused, dataset, device):
    with torch.inference_mode():
        fused_batch = train_utils.to_device(batch_fused, device)
        ego_batch = _make_ego_only_batch(fused_batch)
        spatial = _encode_pointpillar(model, fused_batch['ego'])
        combined_output = _outputs_to_float(_fusion_from_spatial(model, spatial, fused_batch['ego'], include_ego_view=True))
        ego_output = OrderedDict([('ego', _slice_batch_output(combined_output, 0))])
        fused_output = OrderedDict([('ego', _slice_batch_output(combined_output, 1))])
        with torch.cuda.amp.autocast(enabled=False):
            pred_ego, score_ego = dataset.post_processor.post_process(ego_batch, ego_output)
            pred_fused, score_fused = dataset.post_processor.post_process(fused_batch, fused_output)

    result = _finish_detection(pred_ego, score_ego, pred_fused, score_fused)
    result[1]['_ego_spatial_feature'] = spatial[:1].detach()
    return result


def _dual_gpu_fused_forward(model, batch_fused, device, ego_feature_future=None):
    try:
        with torch.cuda.device(device), torch.inference_mode(), torch.cuda.amp.autocast(enabled=True):
            fused_batch = train_utils.to_device(batch_fused, device)
            spatial = _encode_pointpillar(model, fused_batch['ego'])
            if ego_feature_future is not None:
                ready = torch.cuda.Event()
                ready.record(torch.cuda.current_stream(device))
                ego_feature_future.set_result((spatial[:1].detach(), ready))
            output = _outputs_to_float(_fusion_from_spatial(model, spatial, fused_batch['ego'], include_ego_view=False))
        return fused_batch, output, spatial[:1].detach()
    except BaseException as error:
        if ego_feature_future is not None and not ego_feature_future.done():
            ego_feature_future.set_exception(error)
        raise


def _dual_gpu_ego_forward(model, batch_fused, device, ego_feature_future=None):
    with torch.cuda.device(device), torch.inference_mode(), torch.cuda.amp.autocast(enabled=True):
        if ego_feature_future is None:
            ego_source = _make_ego_only_batch(batch_fused)
            ego_batch = train_utils.to_device(ego_source, device)
            return _outputs_to_float(model(ego_batch['ego']))

        ego_spatial, ready = ego_feature_future.result()
        ready.synchronize()
        ego_spatial = ego_spatial.to(device)
        ego_data = {'record_len': torch.ones(1, dtype=torch.long, device=device)}
        output = _outputs_to_float(_fusion_from_spatial(model, ego_spatial, ego_data, include_ego_view=False))

        return output


def _run_dual_gpu_detection(model, ego_model, batch_fused, dataset, device, ego_device, executor):
    if not supports_fast_path(model):
        raise ValueError('Dual-GPU detection requires a supported fast path')
    if ego_model is None or ego_device is None or executor is None:
        raise ValueError('Dual-GPU detection was not initialized')

    if model.__class__.__name__ == 'PointPillarFax':
        ego_feature_future = Future()
        fused_future = executor.submit(_dual_gpu_fused_forward, model, batch_fused, device, ego_feature_future)
        ego_future = executor.submit(_dual_gpu_ego_forward, ego_model, batch_fused, ego_device, ego_feature_future)
    else:
        fused_future = executor.submit(_dual_gpu_fused_forward, model, batch_fused, device)
        ego_future = executor.submit(_dual_gpu_ego_forward, ego_model, batch_fused, ego_device)
    fused_batch, fused_raw, ego_spatial = fused_future.result()
    ego_raw = ego_future.result()

    ego_raw = {
        key: (value.to(device, non_blocking=True)
              if isinstance(value, torch.Tensor) else value) for key, value in ego_raw.items()
    }
    ego_batch = _make_ego_only_batch(fused_batch)
    ego_output = OrderedDict([('ego', ego_raw)])
    fused_output = OrderedDict([('ego', fused_raw)])
    with torch.cuda.device(device), torch.cuda.amp.autocast(enabled=False):
        pred_ego, score_ego = dataset.post_processor.post_process(ego_batch, ego_output)
        pred_fused, score_fused = dataset.post_processor.post_process(fused_batch, fused_output)
    torch.cuda.synchronize(ego_device)

    result = _finish_detection(pred_ego, score_ego, pred_fused, score_fused)
    result[1]['_ego_spatial_feature'] = ego_spatial
    return result


def run_universal_detection(model, batch_fused, dataset, device, ego_model=None, ego_device=None, executor=None):
    if ego_model is not None:
        return _run_dual_gpu_detection(model, ego_model, batch_fused, dataset, device, ego_device, executor)
    if supports_fast_path(model):
        return _run_fast_detection(model, batch_fused, dataset, device)
    return _run_generic_detection(model, batch_fused, dataset, device)


def run_cached_ego_recovery(model, batch_recovered, dataset, device, ego_spatial_feature):
    if ego_spatial_feature is None or not supports_fast_path(model):
        raise ValueError('A compatible cached ego feature is required')

    with torch.inference_mode():
        recovered_batch = train_utils.to_device(batch_recovered, device)
        data_dict = recovered_batch['ego']
        record_len = data_dict['record_len']
        if record_len.numel() != 1 or int(record_len[0]) < 2:
            raise ValueError('Cached recovery requires one multi-CAV frame')

        processed = data_dict['processed_lidar']
        coordinates = processed['voxel_coords']
        neighbor_mask = coordinates[:, 0] > 0
        if not bool(torch.any(neighbor_mask)):
            raise ValueError('Recovered frame has no neighbor voxels')
        neighbor_processed = {
            'voxel_features': processed['voxel_features'][neighbor_mask],
            'voxel_coords': coordinates[neighbor_mask].clone(),
            'voxel_num_points': processed['voxel_num_points'][neighbor_mask],
        }
        neighbor_processed['voxel_coords'][:, 0] -= 1
        neighbor_data = copy.copy(data_dict)
        neighbor_data['processed_lidar'] = neighbor_processed
        neighbor_data['record_len'] = record_len - 1
        neighbor_spatial = _encode_pointpillar(model, neighbor_data)
        if neighbor_spatial.shape[0] != int(record_len[0]) - 1:
            raise ValueError('Recovered CAV count differs from record_len')

        spatial = torch.cat([ego_spatial_feature.to(neighbor_spatial.device), neighbor_spatial], dim=0)
        output = _outputs_to_float(_fusion_from_spatial(model, spatial, data_dict, include_ego_view=False))
        output_dict = OrderedDict([('ego', output)])
        with torch.cuda.amp.autocast(enabled=False):
            pred_box, pred_score = dataset.post_processor.post_process(recovered_batch, output_dict)
    return pred_box, pred_score, None

