from abc import ABC, abstractmethod

import torch
from torch.nn import functional as F

from .model import MAX_LENGTH


class KVCache(ABC):
    @abstractmethod
    def append(self, kv):
        ...


class DynamicKV(KVCache):
    def __init__(self):
        self.data = None

    def append(self, kv):
        if self.data is None:
            self.data = kv
            return self.data

        keys, values = self.data
        new_keys, new_values = kv
        self.data = torch.cat((keys, new_keys), dim=2), torch.cat((values, new_values), dim=2)
        return self.data


class StaticKV(KVCache):
    def __init__(self):
        self.size = 0

    def append(self, kv):
        keys, values = kv
        if self.size == 0:
            batch, heads, _, width = keys.shape
            self.keys = keys.new_empty(batch, heads, MAX_LENGTH, width)
            self.values = torch.empty_like(self.keys)

        end = self.size + keys.size(2)
        self.keys[:, :, self.size : end] = keys
        self.values[:, :, self.size : end] = values
        self.size = end
        return self.keys[:, :, :end], self.values[:, :, :end]


def split_heads(x, heads):
    return x.unflatten(-1, (heads, -1)).transpose(1, 2)


def project_memory(decoder, memory):
    result = []

    for layer in decoder.layers:
        attn = layer.multihead_attn
        width = attn.embed_dim
        kv = F.linear(memory, attn.in_proj_weight[width:], attn.in_proj_bias[width:])
        keys, values = kv.chunk(2, dim=-1)
        result.append((split_heads(keys, attn.num_heads), split_heads(values, attn.num_heads)))

    return result


def decode_step(model, token, step, memory, padding, caches):
    decoder = model.transformer.decoder
    x = model.word(token) + model.position.weight[step]
    valid_memory = ~padding[:, None, None, :]

    for layer, (keys, values), cache in zip(decoder.layers, memory, caches):
        attn = layer.self_attn
        qkv = F.linear(layer.norm1(x), attn.in_proj_weight, attn.in_proj_bias)
        q, k, v = (split_heads(t, attn.num_heads) for t in qkv.chunk(3, dim=-1))
        k, v = cache.append((k, v))
        heads = F.scaled_dot_product_attention(q, k, v)
        x = x + attn.out_proj(heads.transpose(1, 2).flatten(2))

        cross = layer.multihead_attn
        width = cross.embed_dim
        q = F.linear(layer.norm2(x), cross.in_proj_weight[:width], cross.in_proj_bias[:width])
        heads = F.scaled_dot_product_attention(
            split_heads(q, cross.num_heads), keys, values, attn_mask=valid_memory
        )
        x = x + cross.out_proj(heads.transpose(1, 2).flatten(2))

        hidden = layer.activation(layer.linear1(layer.norm3(x)))
        x = x + layer.linear2(hidden)

    return F.linear(decoder.norm(x), model.word.weight)
