# -*- coding: utf-8 -*-
import torch.nn.functional as functional
from einops import rearrange

from opencood.models.mwin_tranformer import BaseWindowAttention


def _sdpa_forward(self, x):
    batch, cavs, height, width, _, heads = *x.shape, self.heads
    query, key, value = self.to_qkv(x).chunk(3, dim=-1)
    new_height = height // self.window_size
    new_width = width // self.window_size

    query, key, value = [
        rearrange(
            tensor,
            'b l (nh wh) (nw ww) (m c) -> '
            '(b l nh nw) m (wh ww) c',
            m=heads, wh=self.window_size, ww=self.window_size)
        for tensor in (query, key, value)
    ]

    if self.relative_pos_embedding:
        position_bias = self.pos_embedding[self.relative_indices[:, :, 0], self.relative_indices[:, :, 1]]
    else:
        position_bias = self.pos_embedding
    position_bias = position_bias.to(query.dtype)[None, None, :, :]

    output = functional.scaled_dot_product_attention(query, key, value, attn_mask=position_bias, dropout_p=0.0)
    output = rearrange(
        output,
        '(b l nh nw) m (wh ww) c -> '
        'b l (nh wh) (nw ww) (m c)',
        b=batch, l=cavs, nh=new_height, nw=new_width,
        wh=self.window_size, ww=self.window_size)
    return self.to_out(output)


def install_fast_v2x_window_attention():
    if getattr(
        BaseWindowAttention,
        '_sdpa_backend_installed',
        False,
    ):
        return

    BaseWindowAttention.forward = _sdpa_forward
    BaseWindowAttention._sdpa_backend_installed = True