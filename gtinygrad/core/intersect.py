"""Intersection helpers for ray tracing."""

from typing import Tuple
from tinygrad.tensor import Tensor


def intersect_spheres(ray_o: Tensor, ray_d: Tensor, sphere_pos: Tensor, sphere_radius: Tensor) -> Tuple[Tensor, Tensor]:
  sphere_pos = sphere_pos.reshape((1,) * (ray_o.ndim - 1) + sphere_pos.shape)
  sphere_radius = sphere_radius.reshape((1,) * (ray_o.ndim - 1) + sphere_radius.shape)
  ray_o_exp = ray_o.unsqueeze(-2)
  ray_d_exp = ray_d.unsqueeze(-2)
  oc = ray_o_exp - sphere_pos
  a = (ray_d * ray_d).sum(axis=-1, keepdim=True)
  b = 2.0 * (oc * ray_d_exp).sum(axis=-1)
  c = (oc * oc).sum(axis=-1) - sphere_radius * sphere_radius
  discriminant = b * b - 4.0 * a * c
  hit = (discriminant > 0).float()
  sqrt_disc = discriminant.relu().sqrt()
  denom = 2.0 * a
  t = (-b - sqrt_disc) / denom
  t = (t < 0.001).where((-b + sqrt_disc) / denom, t)
  hit_mask = hit * (t > 0.001).float()
  inf = Tensor.ones(*t.shape) * 1e10
  t = hit_mask.where(t, inf)
  closest_t = t.min(axis=-1)
  closest_idx = t.argmin(axis=-1)
  return closest_t, closest_idx
