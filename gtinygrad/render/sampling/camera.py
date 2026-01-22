"""Camera ray generation."""

from typing import Tuple
import math
from tinygrad.tensor import Tensor
from gtinygrad.core.rng import sample_uniform_tensor


def generate_camera_rays_jit(width: int, height: int, fov: float,
                             camera_pos: Tuple[float, float, float],
                             sample_seed: Tensor) -> Tuple[Tensor, Tensor]:
  y_coords = Tensor.arange(height).reshape(height, 1).expand(height, width)
  x_coords = Tensor.arange(width).reshape(1, width).expand(height, width)
  random_offset_x = sample_uniform_tensor(width, height, sample_seed, 0)
  random_offset_y = sample_uniform_tensor(width, height, sample_seed, 1)
  x_jittered = x_coords.float() + random_offset_x
  y_jittered = y_coords.float() + random_offset_y
  aspect_ratio = float(width) / float(height)
  fov_rad = float(fov) * math.pi / 180.0
  tan_fov = float(math.tan(fov_rad / 2.0))
  x_ndc = (x_jittered / float(width) - 0.5) * 2.0 * aspect_ratio * tan_fov
  y_ndc = (0.5 - y_jittered / float(height)) * 2.0 * tan_fov
  ray_x = x_ndc
  ray_y = y_ndc
  ray_z = Tensor.ones(*x_ndc.shape) * -1.0
  ray_dirs = Tensor.stack([ray_x, ray_y, ray_z], dim=-1)
  ray_lens = (ray_dirs * ray_dirs).sum(axis=-1, keepdim=True).sqrt()
  ray_dirs = ray_dirs / ray_lens
  cam_pos = Tensor(list(camera_pos)).reshape((1,) * (ray_dirs.ndim - 1) + (3,))
  cam_pos = cam_pos.expand(*ray_dirs.shape)
  return cam_pos, ray_dirs
