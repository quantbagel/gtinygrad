"""Primitives and scene containers for ray tracing."""

from typing import Tuple, List
from tinygrad.tensor import Tensor


class Sphere:
  """Sphere primitive for ray tracing."""

  def __init__(self, radius: float, position: Tuple[float, float, float],
               emission: Tuple[float, float, float], color: Tuple[float, float, float],
               material: int):
    self.radius = radius
    self.position = position
    self.emission = emission
    self.color = color
    self.material = material

  def intersect(self, ray_o: Tensor, ray_d: Tensor) -> Tuple[Tensor, Tensor]:
    center = Tensor(list(self.position)).reshape(1, 1, 3)
    oc = ray_o - center
    a = (ray_d * ray_d).sum(axis=2)
    b = 2.0 * (oc * ray_d).sum(axis=2)
    c = (oc * oc).sum(axis=2) - self.radius * self.radius
    discriminant = b * b - 4.0 * a * c
    hit = (discriminant > 0).float()
    sqrt_disc = discriminant.relu().sqrt()
    t = (-b - sqrt_disc) / (2.0 * a)
    t = (t < 0.001).where((-b + sqrt_disc) / (2.0 * a), t)
    hit_mask = (hit * (t > 0.001)).float()
    return t, hit_mask

  def is_emissive(self) -> bool:
    return any(e > 0 for e in self.emission)


class Scene:
  """Scene containing spheres for ray tracing."""

  def __init__(self):
    self.spheres: List[Sphere] = []

  def add_sphere(self, sphere: Sphere):
    self.spheres.append(sphere)

  def intersect(self, ray_o: Tensor, ray_d: Tensor) -> Tuple[Tensor, Tensor]:
    H, W = ray_o.shape[0], ray_o.shape[1]
    closest_t = Tensor.ones(H, W) * 1e10
    closest_idx = Tensor.zeros(H, W)
    for idx, sphere in enumerate(self.spheres):
      t, hit_mask = sphere.intersect(ray_o, ray_d)
      is_closer = (hit_mask * (t < closest_t)).float()
      closest_t = is_closer.where(t, closest_t)
      closest_idx = is_closer.where(Tensor([float(idx)]), closest_idx)
    return closest_t, closest_idx

  def get_lights(self) -> List[int]:
    return [i for i, sphere in enumerate(self.spheres) if sphere.is_emissive()]
