"""Geometry helpers for ray tracing."""

from typing import Tuple
from tinygrad.tensor import Tensor


def compute_sphere_normal(hit_point: Tensor, sphere) -> Tensor:
  center = Tensor(list(sphere.position)).reshape(1, 1, 3)
  return compute_sphere_normal_center(hit_point, center)


def compute_sphere_normal_center(hit_point: Tensor, center: Tensor) -> Tensor:
  normal = hit_point - center
  normal = normal / (normal * normal).sum(axis=-1, keepdim=True).sqrt()
  return normal


def reflect_ray(ray_d: Tensor, normal: Tensor) -> Tensor:
  dot_dn = (ray_d * normal).sum(axis=-1, keepdim=True)
  reflect_d = ray_d - 2.0 * dot_dn * normal
  reflect_len = (reflect_d * reflect_d).sum(axis=-1, keepdim=True).sqrt()
  return reflect_d / reflect_len


def refract_ray(ray_d: Tensor, normal: Tensor, entering: Tensor, ior: float = 1.5) -> Tuple[Tensor, Tensor]:
  eta = entering.where(Tensor([1.0 / ior]), Tensor([ior]))
  cos_i = -(ray_d * normal).sum(axis=-1, keepdim=True)
  n = entering.where(normal, -normal)
  sin2_t = eta * eta * (1.0 - cos_i * cos_i)
  tir = (sin2_t > 1.0).float()
  cos_t = (1.0 - sin2_t).relu().sqrt()
  refract_d = eta * ray_d + (eta * cos_i - cos_t) * n
  refract_len = (refract_d * refract_d).sum(axis=-1, keepdim=True).sqrt() + 1e-8
  refract_d = refract_d / refract_len
  return refract_d, tir
