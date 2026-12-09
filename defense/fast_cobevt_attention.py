# -*- coding: utf-8 -*-
import os
from contextvars import ContextVar
from functools import wraps

import torch
import torch.nn.functional as functional
from einops import rearrange

from opencood.models.sub_modules.swap_fusion_modules import (Attention, SwapFusionEncoder)

_UNIFORM_SPATIAL_MASK = ContextVar('cobevt_uniform_spatial_mask', default=None)


def _sdpa_forward(self, x, mask=None):
    batch, agent_size, height, width, window_height, window_width, _ = x.shape
    heads = self.heads

    sequence = rearrange(x, 'b l x y w1 w2 d -> (b x y) (l w1 w2) d')
    query, key, value = self.to_qkv(sequence).chunk(3, dim=-1)
    query, key, value = [
        rearrange(tensor, 'b n (h d) -> b h n d', h=heads)
        for tensor in (query, key, value)
    ]

    relative_bias = self.relative_position_bias_table(self.relative_position_index)
    attention_bias = rearrange(relative_bias, 'i j h -> 1 h i j').to(query.dtype)

    if mask is not None and batch == 1:
        uniform = _UNIFORM_SPATIAL_MASK.get()
        if uniform is None:
            first = mask[:, :1, :1, ...]
            uniform = torch.equal(mask, first.expand_as(mask))
        if uniform:
            mask = mask[:, :1, :1, ...]

    if mask is not None:
        key_valid = rearrange(mask, 'b x y w1 w2 e l -> (b x y) e (l w1 w2)')
        key_valid = key_valid.unsqueeze(1)
        invalid_bias = torch.zeros(key_valid.shape, dtype=query.dtype, device=query.device)
        invalid_bias = invalid_bias.masked_fill(key_valid == 0, -float('inf'))
        attention_bias = attention_bias + invalid_bias

    output = functional.scaled_dot_product_attention(query, key, value, attn_mask=attention_bias, dropout_p=0.0)
    output = rearrange(
        output, 'b h (l w1 w2) d -> b l w1 w2 (h d)',
        l=agent_size, w1=window_height, w2=window_width)
    output = self.to_out(output)
    return rearrange(
        output, '(b x y) l w1 w2 d -> b l x y w1 w2 d',
        b=batch, x=height, y=width)

def _reference_sdpa_forward(self, x, mask=None):
    batch, agent_size, height, width, window_height, window_width, _ = x.shape
    heads = self.heads

    sequence = rearrange(x, 'b l x y w1 w2 d -> (b x y) (l w1 w2) d')
    query, key, value = self.to_qkv(sequence).chunk(3, dim=-1)
    query, key, value = [
        rearrange(tensor, 'b n (h d) -> b h n d', h=heads)
        for tensor in (query, key, value)
    ]

    relative_bias = self.relative_position_bias_table(self.relative_position_index)
    attention_bias = rearrange(relative_bias, 'i j h -> 1 h i j').to(query.dtype)

    if mask is not None:
        key_valid = rearrange(mask, 'b x y w1 w2 e l -> (b x y) e (l w1 w2)')
        key_valid = key_valid.unsqueeze(1)
        invalid_bias = torch.zeros(key_valid.shape, dtype=query.dtype, device=query.device)
        invalid_bias = invalid_bias.masked_fill(key_valid == 0, -float('inf'))
        attention_bias = attention_bias + invalid_bias

    output = functional.scaled_dot_product_attention(query, key, value, attn_mask=attention_bias, dropout_p=0.0)
    output = rearrange(
        output, 'b h (l w1 w2) d -> b l w1 w2 (h d)',
        l=agent_size, w1=window_height, w2=window_width)
    output = self.to_out(output)
    return rearrange(
        output, '(b x y) l w1 w2 d -> b l x y w1 w2 d',
        b=batch, x=height, y=width)

def _scoped_fusion_forward(original):
    @wraps(original)
    def forward(self, x, mask=None):
        uniform = False
        if mask is not None and x.shape[0] == 1:
            first = mask[:, :1, :1, ...]
            uniform = torch.equal(mask, first.expand_as(mask))
        token = _UNIFORM_SPATIAL_MASK.set(uniform)
        try:
            return original(self, x, mask=mask)
        finally:
            _UNIFORM_SPATIAL_MASK.reset(token)
    return forward


def install_fast_cobevt_attention():
    if getattr(Attention, '_sdpa_backend_installed', False):
        return

    SwapFusionEncoder.forward = _scoped_fusion_forward(SwapFusionEncoder.forward)
    Attention.forward = _sdpa_forward
    Attention._sdpa_backend_installed = True