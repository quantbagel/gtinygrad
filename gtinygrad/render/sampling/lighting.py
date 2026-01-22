"""Direct lighting sampling."""

import math
from tinygrad.tensor import Tensor
from gtinygrad.core.intersect import intersect_spheres


def sample_direct_lighting(hit_point: Tensor, normal: Tensor, sphere_pos: Tensor,
                           sphere_radius: Tensor, sphere_emission: Tensor,
                           light_idx: int) -> Tensor:
  if light_idx < 0:
    return Tensor.zeros(*hit_point.shape)
  light_center = sphere_pos[light_idx].reshape((1,) * (hit_point.ndim - 1) + (3,))
  light_emission = sphere_emission[light_idx].reshape((1,) * (hit_point.ndim - 1) + (3,))
  to_light = light_center - hit_point
  distance = (to_light * to_light).sum(axis=-1, keepdim=True).sqrt()
  light_dir = to_light / (distance + 1e-8)
  cos_theta = (normal * light_dir).sum(axis=-1, keepdim=True).relu()
  inv_dist2 = 1.0 / (distance * distance + 1e-8)
  shadow_origin = hit_point + normal * 0.001
  hit_t, hit_idx = intersect_spheres(shadow_origin, light_dir, sphere_pos, sphere_radius)
  hit_light = ((hit_idx == light_idx) * (hit_t < distance.squeeze(-1))).float().unsqueeze(-1)
  direct = light_emission * cos_theta * inv_dist2 * hit_light * (1.0 / math.pi)
  return direct
