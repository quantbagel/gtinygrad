"""Path tracing integrator."""

from typing import Tuple
from tinygrad.tensor import Tensor
from tinygrad.engine.jit import TinyJit
from gtinygrad.core.scene_data import pack_scene
from gtinygrad.core.geometry import compute_sphere_normal_center, reflect_ray, refract_ray
from gtinygrad.core.intersect import intersect_spheres
from gtinygrad.core.rng import sample_uniform_tensor
from gtinygrad.materials import Material
from gtinygrad.primitives import Sphere, Scene
from gtinygrad.render.sampling.camera import generate_camera_rays_jit
from gtinygrad.render.sampling.hemisphere import sample_hemisphere_jit
from gtinygrad.render.sampling.lighting import sample_direct_lighting


class PathTracer:
  """Monte Carlo path tracer with next event estimation."""

  def __init__(self, width: int, height: int, samples_per_pixel: int = 64, max_depth: int = 5, batch_size: int = 32):
    self.width = width
    self.height = height
    self.samples_per_pixel = samples_per_pixel
    self.max_depth = max_depth
    self.batch_size = batch_size
    self.scene = Scene()
    self.camera_pos = (0.0, 0.0, 3.0)
    self.fov = 40.0
    self._jit_trace = None
    self._scene_dirty = True
    self._packed_scene = None

  def add_sphere(self, radius: float, position: Tuple[float, float, float],
                 emission: Tuple[float, float, float], color: Tuple[float, float, float],
                 material: int):
    self.scene.add_sphere(Sphere(radius, position, emission, color, material))
    self._scene_dirty = True

  def render(self, quiet: bool = False) -> Tensor:
    if not quiet:
      print(f"Rendering {self.width}x{self.height} with {self.samples_per_pixel} samples/pixel...")
    light_indices = self.scene.get_lights()
    if not quiet:
      print(f"  Found {len(light_indices)} light source(s)")
    if self._scene_dirty or self._packed_scene is None:
      self._packed_scene = pack_scene(self.scene)
      self._jit_trace = None
      self._scene_dirty = False
    if self._jit_trace is None:
      print("  Creating JIT-compiled trace function...")
      packed = self._packed_scene
      self._jit_trace = TinyJit(lambda sample_seed: self._render_samples_jit(
        sample_seed,
        packed.light_idx,
        packed.positions,
        packed.radii,
        packed.emissions,
        packed.colors,
        packed.materials,
      ))
    image = Tensor.zeros(self.height, self.width, 3)
    batch_size = min(self.batch_size, self.samples_per_pixel)
    for start in range(0, self.samples_per_pixel, batch_size):
      batch = min(batch_size, self.samples_per_pixel - start)
      sample_seed = Tensor.arange(start, start + batch).contiguous()
      image = (image + self._jit_trace(sample_seed)).realize()
    image = image / float(self.samples_per_pixel)
    image = image.clip(0, 1)
    image = image ** (1.0 / 2.2)
    return image.realize()

  def _render_samples_jit(self, sample_seed: Tensor, light_idx: int, sphere_pos: Tensor,
                          sphere_radius: Tensor, sphere_emission: Tensor,
                          sphere_color: Tensor, sphere_material: Tensor) -> Tensor:
    H, W = self.height, self.width
    ray_o, ray_d = generate_camera_rays_jit(self.width, self.height, self.fov, self.camera_pos, sample_seed)
    sample_count = sample_seed.shape[0]
    radiance = Tensor.zeros(sample_count, H, W, 3)
    throughput = Tensor.ones(sample_count, H, W, 3)
    active = Tensor.ones(sample_count, H, W)
    num_spheres = sphere_pos.shape[0]
    sphere_range = Tensor.arange(num_spheres).reshape((1,) * (ray_o.ndim - 1) + (num_spheres,))
    sphere_pos_b = sphere_pos.reshape((1,) * (ray_o.ndim - 1) + (num_spheres, 3))
    sphere_color_b = sphere_color.reshape((1,) * (ray_o.ndim - 1) + (num_spheres, 3))
    sphere_emission_b = sphere_emission.reshape((1,) * (ray_o.ndim - 1) + (num_spheres, 3))
    sphere_material_b = sphere_material.reshape((1,) * (ray_o.ndim - 1) + (num_spheres,))
    ones_rgb = Tensor.ones(*((1,) * (ray_o.ndim - 1) + (3,)))
    for depth in range(self.max_depth):
      hit_t, hit_idx = intersect_spheres(ray_o, ray_d, sphere_pos, sphere_radius)
      hit_mask = (hit_t < 1e10).float() * active
      active = active * hit_mask
      hit_t_clamped = hit_mask * hit_t
      hit_point = ray_o + ray_d * hit_t_clamped.unsqueeze(-1)
      hit_selector = (hit_idx.unsqueeze(-1) == sphere_range).float()
      sphere_mask = hit_selector * hit_mask.unsqueeze(-1)
      hit_center = (sphere_mask.unsqueeze(-1) * sphere_pos_b).sum(axis=-2)
      hit_emission = (sphere_mask.unsqueeze(-1) * sphere_emission_b).sum(axis=-2)
      hit_color = (sphere_mask.unsqueeze(-1) * sphere_color_b).sum(axis=-2)
      hit_material = (sphere_mask * sphere_material_b).sum(axis=-1)
      normal = compute_sphere_normal_center(hit_point, hit_center)
      radiance = radiance + hit_emission * throughput
      diffuse_mask = (hit_material == float(Material.DIFFUSE)).float() * hit_mask
      specular_mask = (hit_material == float(Material.SPECULAR)).float() * hit_mask
      refract_mask = (hit_material == float(Material.REFRACTIVE)).float() * hit_mask
      direct = sample_direct_lighting(hit_point, normal, sphere_pos, sphere_radius, sphere_emission, light_idx)
      radiance = radiance + throughput * hit_color * direct * diffuse_mask.unsqueeze(-1)
      dimension_base = depth * 1000
      rand_dir = sample_hemisphere_jit(normal, depth, dimension_base, sample_seed)
      ray_d = diffuse_mask.unsqueeze(-1).where(rand_dir, ray_d)
      throughput = throughput * diffuse_mask.unsqueeze(-1).where(hit_color, ones_rgb)
      survival_prob = 0.8 if depth < 2 else 0.5
      dimension = depth * 10000 + 999
      rr_random = sample_uniform_tensor(W, H, sample_seed, dimension)
      rr_survive = rr_random < survival_prob
      active = active * (1 - diffuse_mask) + diffuse_mask * rr_survive.float()
      rr_boost = rr_survive.unsqueeze(-1).where(Tensor([1.0 / survival_prob]), Tensor([1.0]))
      throughput = throughput * diffuse_mask.unsqueeze(-1).where(rr_boost, ones_rgb)
      reflect_d = reflect_ray(ray_d, normal)
      ray_d = specular_mask.unsqueeze(-1).where(reflect_d, ray_d)
      throughput = throughput * specular_mask.unsqueeze(-1).where(hit_color, ones_rgb)
      ray_dot_normal = (ray_d * normal).sum(axis=-1, keepdim=True)
      entering = (ray_dot_normal < 0).float()
      refract_d, tir = refract_ray(ray_d, normal, entering)
      reflect_d = reflect_ray(ray_d, normal)
      cos_i = ray_dot_normal.abs()
      r0 = ((1.5 - 1.0) / (1.5 + 1.0)) ** 2
      reflect_prob = r0 + (1.0 - r0) * (1.0 - cos_i) ** 5
      reflect_prob = tir.where(Tensor.ones(*reflect_prob.shape), reflect_prob)
      dimension = depth * 10000 + 321
      refl_rand = sample_uniform_tensor(W, H, sample_seed, dimension).unsqueeze(-1)
      choose_reflect = (refl_rand < reflect_prob).float()
      refractive_dir = choose_reflect.where(reflect_d, refract_d)
      ray_d = refract_mask.unsqueeze(-1).where(refractive_dir, ray_d)
      inv_reflect = 1.0 / (reflect_prob + 1e-6)
      inv_refract = 1.0 / ((1.0 - reflect_prob) + 1e-6)
      refract_scale = choose_reflect.where(inv_reflect, inv_refract)
      throughput = throughput * refract_mask.unsqueeze(-1).where(hit_color * refract_scale, ones_rgb)
      new_ray_o = hit_point + ray_d * 0.001
      ray_o = hit_mask.unsqueeze(-1).where(new_ray_o, ray_o)
    image = radiance.mean(axis=0)
    return image
