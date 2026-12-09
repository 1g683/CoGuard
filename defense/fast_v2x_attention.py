import os
from contextvars import ContextVar
from functools import wraps

import torch

from opencood.models.base_transformer import HGTCavAttention


_TYPE_ROWS_SCOPE = ContextVar('v2x_attention_type_rows', default=None)


def _type_rows(types):
    cache = _TYPE_ROWS_SCOPE.get()
    if cache is None:
        return types.detach().to(device='cpu', dtype=torch.long).tolist()
    key = id(types)
    entry = cache.get(key)
    if entry is not None and entry[0] is types:
        return entry[1]
    rows = types.detach().to(device='cpu', dtype=torch.long).tolist()
    cache[key] = (types, rows)
    return rows


def _scoped_forward(original):
    @wraps(original)
    def forward(self, *args, **kwargs):
        token = _TYPE_ROWS_SCOPE.set({})
        try:
            return original(self, *args, **kwargs)
        finally:
            _TYPE_ROWS_SCOPE.reset(token)
    return forward


def _fast_to_qkv(self, x, types):
    type_rows = _type_rows(types)
    q_batch = []
    k_batch = []
    v_batch = []
    for batch_index in range(x.shape[0]):
        q_list = []
        k_list = []
        v_list = []
        for cav_index, cav_type in enumerate(type_rows[batch_index]):
            features = x[batch_index, :, :, cav_index, :].unsqueeze(2)
            q_list.append(self.q_linears[cav_type](features))
            k_list.append(self.k_linears[cav_type](features))
            v_list.append(self.v_linears[cav_type](features))
        q_batch.append(torch.cat(q_list, dim=2).unsqueeze(0))
        k_batch.append(torch.cat(k_list, dim=2).unsqueeze(0))
        v_batch.append(torch.cat(v_list, dim=2).unsqueeze(0))
    return (
        torch.cat(q_batch, dim=0),
        torch.cat(k_batch, dim=0),
        torch.cat(v_batch, dim=0),
    )


def _fast_edge_weights(self, x, types):
    type_rows = _type_rows(types)
    batch_count = len(type_rows)
    cav_count = len(type_rows[0])
    att_weights = []
    msg_weights = []
    for row in type_rows:
        if len(row) != cav_count:
            raise ValueError('V2X type rows must have equal lengths')
        for source_type in row:
            for target_type in row:
                relation = self.get_relation_type_index(source_type, target_type)
                att_weights.append(self.relation_att[relation])
                msg_weights.append(self.relation_msg[relation])
    att = torch.stack(att_weights, dim=0)
    msg = torch.stack(msg_weights, dim=0)
    att = att.reshape(batch_count, cav_count, cav_count, *att.shape[1:])
    msg = msg.reshape(batch_count, cav_count, cav_count, *msg.shape[1:])
    return (
        att.permute(0, 3, 1, 2, 4, 5),
        msg.permute(0, 3, 1, 2, 4, 5),
    )


def _fast_to_out(self, x, types):
    type_rows = _type_rows(types)
    out_batch = []
    for batch_index, row in enumerate(type_rows):
        out_list = []
        for cav_index, cav_type in enumerate(row):
            features = x[batch_index, :, :, cav_index, :].unsqueeze(2)
            out_list.append(self.a_linears[cav_type](features))
        out_batch.append(torch.cat(out_list, dim=2).unsqueeze(0))
    return torch.cat(out_batch, dim=0)


def install_fast_v2x_attention(validate_calls=0):
    if getattr(HGTCavAttention, '_fast_indexing_installed', False):
        return
    original_methods = {
        'to_qkv': HGTCavAttention.to_qkv,
        'get_hetero_edge_weights': HGTCavAttention.get_hetero_edge_weights,
        'to_out': HGTCavAttention.to_out,
    }
    replacements = {
        'to_qkv': _fast_to_qkv,
        'get_hetero_edge_weights': _fast_edge_weights,
        'to_out': _fast_to_out,
    }
    validate_calls = int(os.environ.get('V2X_ATTENTION_VALIDATE', str(validate_calls)))
    remaining = {name: validate_calls for name in replacements}

    def make_wrapper(name):
        original = original_methods[name]
        replacement = replacements[name]

        def wrapper(self, *args):
            result = replacement(self, *args)
            if remaining[name] > 0:
                reference = original(self, *args)
                actual_parts = result if isinstance(result, tuple) else (result,)
                reference_parts = (reference if isinstance(reference, tuple) else (reference,))
                if len(actual_parts) != len(reference_parts) or any(not torch.equal(actual, expected)
                        for actual, expected in zip(actual_parts, reference_parts)):
                    raise RuntimeError('Fast V2X attention changed {} output'.format(name))
                remaining[name] -= 1
            return result

        return wrapper

    HGTCavAttention.forward = _scoped_forward(HGTCavAttention.forward)
    for method_name in replacements:
        setattr(HGTCavAttention, method_name, make_wrapper(method_name))
    HGTCavAttention._fast_indexing_installed = True

