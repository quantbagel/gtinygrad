"""Utility helpers for ray tracing (compatibility layer)."""

from gtinygrad.render.sampling.camera import generate_camera_rays_jit
from gtinygrad.render.sampling.hemisphere import sample_hemisphere_jit
from gtinygrad.render.sampling.lighting import sample_direct_lighting
from gtinygrad.core.geometry import compute_sphere_normal, compute_sphere_normal_center, reflect_ray, refract_ray
from gtinygrad.core.intersect import intersect_spheres

__all__ = [
  "generate_camera_rays_jit",
  "sample_hemisphere_jit",
  "sample_direct_lighting",
  "compute_sphere_normal",
  "compute_sphere_normal_center",
  "reflect_ray",
  "refract_ray",
  "intersect_spheres",
]
