"""Packed scene data for tensorized rendering."""

from dataclasses import dataclass
from tinygrad.tensor import Tensor
from gtinygrad.primitives import Scene


@dataclass
class PackedScene:
  light_idx: int
  positions: Tensor
  radii: Tensor
  emissions: Tensor
  colors: Tensor
  materials: Tensor


def pack_scene(scene: Scene) -> PackedScene:
  if not scene.spheres:
    return PackedScene(-1, Tensor.zeros(1, 3), Tensor.ones(1), Tensor.zeros(1, 3), Tensor.zeros(1, 3), Tensor.zeros(1))
  positions = Tensor([list(sphere.position) for sphere in scene.spheres])
  radii = Tensor([sphere.radius for sphere in scene.spheres])
  emissions = Tensor([list(sphere.emission) for sphere in scene.spheres])
  colors = Tensor([list(sphere.color) for sphere in scene.spheres])
  materials = Tensor([float(sphere.material) for sphere in scene.spheres])
  light_indices = scene.get_lights()
  light_idx = light_indices[0] if light_indices else -1
  return PackedScene(light_idx, positions, radii, emissions, colors, materials)
