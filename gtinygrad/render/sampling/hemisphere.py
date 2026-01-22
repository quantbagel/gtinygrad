"""Hemisphere sampling for diffuse paths."""

import math
from tinygrad.tensor import Tensor
from gtinygrad.core.rng import sample_uniform_tensor


def sample_hemisphere_jit(normal: Tensor, depth: int, dimension_base: int,
                          sample_seed: Tensor) -> Tensor:
  height = normal.shape[-3]
  width = normal.shape[-2]
  u1 = sample_uniform_tensor(width, height, sample_seed, dimension_base)
  u2 = sample_uniform_tensor(width, height, sample_seed, dimension_base + 1)
  r = u1.sqrt()
  theta = 2.0 * math.pi * u2
  x = r * theta.cos()
  y = r * theta.sin()
  z = (1.0 - u1).relu().sqrt()
  local_dir = Tensor.stack([x, y, z], dim=-1)
  up = Tensor([0.0, 1.0, 0.0]).reshape((1,) * (normal.ndim - 1) + (3,)).expand(*normal.shape)
  is_parallel = ((normal * up).sum(axis=-1, keepdim=True).abs() > 0.99).float()
  alt_up = Tensor([1.0, 0.0, 0.0]).reshape((1,) * (normal.ndim - 1) + (3,)).expand(*normal.shape)
  up = is_parallel.where(alt_up, up)
  tangent = up - (up * normal).sum(axis=-1, keepdim=True) * normal
  tangent = tangent / ((tangent * tangent).sum(axis=-1, keepdim=True).sqrt() + 1e-8)
  bitangent = Tensor.stack([
    normal[..., 1] * tangent[..., 2] - normal[..., 2] * tangent[..., 1],
    normal[..., 2] * tangent[..., 0] - normal[..., 0] * tangent[..., 2],
    normal[..., 0] * tangent[..., 1] - normal[..., 1] * tangent[..., 0]
  ], dim=-1)
  world_dir = (local_dir[..., 0:1] * tangent +
               local_dir[..., 1:2] * bitangent +
               local_dir[..., 2:3] * normal)
  return world_dir
