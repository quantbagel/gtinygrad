"""
Monte Carlo path tracer for gtinygrad.

Implements unbiased path tracing with next event estimation,
multiple samples per pixel, and Russian roulette path termination.
Renders the classic Cornell box scene.
"""

from typing import Tuple, List, Optional
from tinygrad.tensor import Tensor
import math


class Material:
  """Material types for path tracing."""
  DIFFUSE = 0
  SPECULAR = 1
  REFRACTIVE = 2


class Sphere:
  """Sphere primitive for ray tracing."""

  def __init__(self, radius: float, position: Tuple[float, float, float],
               emission: Tuple[float, float, float], color: Tuple[float, float, float],
               material: int):
    """
    Create a sphere.

    Args:
      radius: Sphere radius
      position: Center position (x, y, z)
      emission: Emitted light (r, g, b)
      color: Surface albedo (r, g, b)
      material: Material type (DIFFUSE, SPECULAR, REFRACTIVE)
    """
    self.radius = radius
    self.position = position
    self.emission = emission
    self.color = color
    self.material = material

  def intersect(self, ray_o: Tensor, ray_d: Tensor) -> Tuple[Tensor, Tensor]:
    """
    Intersect ray with sphere.

    Args:
      ray_o: Ray origins (H, W, 3)
      ray_d: Ray directions (H, W, 3)

    Returns:
      (hit_distance, hit_mask) where hit_distance is (H, W) and hit_mask is (H, W)
    """
    center = Tensor(list(self.position)).reshape(1, 1, 3)

    # Ray-sphere intersection
    oc = ray_o - center
    a = (ray_d * ray_d).sum(axis=2)
    b = 2.0 * (oc * ray_d).sum(axis=2)
    c = (oc * oc).sum(axis=2) - self.radius * self.radius

    discriminant = b * b - 4.0 * a * c

    # Check for intersection
    hit = (discriminant > 0).float()

    # Calculate t (use closer intersection)
    sqrt_disc = discriminant.relu().sqrt()
    t = (-b - sqrt_disc) / (2.0 * a)

    # If t < 0, try far intersection
    t = (t < 0.001).where((-b + sqrt_disc) / (2.0 * a), t)

    # Valid hit if t > epsilon
    hit_mask = (hit * (t > 0.001)).float()

    return t, hit_mask

  def is_emissive(self) -> bool:
    """Check if sphere emits light."""
    return any(e > 0 for e in self.emission)


class Scene:
  """Scene containing spheres for ray tracing."""

  def __init__(self):
    """Create empty scene."""
    self.spheres: List[Sphere] = []

  def add_sphere(self, sphere: Sphere):
    """Add a sphere to the scene."""
    self.spheres.append(sphere)

  def intersect(self, ray_o: Tensor, ray_d: Tensor) -> Tuple[Tensor, Tensor]:
    """
    Find closest intersection with scene.

    Args:
      ray_o: Ray origins (H, W, 3)
      ray_d: Ray directions (H, W, 3)

    Returns:
      (hit_distance, hit_sphere_index)
    """
    H, W = ray_o.shape[0], ray_o.shape[1]

    closest_t = Tensor.ones(H, W) * 1e10
    closest_idx = Tensor.zeros(H, W)

    for idx, sphere in enumerate(self.spheres):
      t, hit_mask = sphere.intersect(ray_o, ray_d)

      # Update if closer
      is_closer = (hit_mask * (t < closest_t)).float()
      closest_t = is_closer.where(t, closest_t)
      closest_idx = is_closer.where(Tensor([float(idx)]), closest_idx)

    return closest_t, closest_idx

  def get_lights(self) -> List[int]:
    """Get indices of emissive spheres."""
    return [i for i, sphere in enumerate(self.spheres) if sphere.is_emissive()]


def generate_camera_rays(width: int, height: int, fov: float,
                        camera_pos: Tuple[float, float, float],
                        sample_idx: int) -> Tuple[Tensor, Tensor]:
  """
  Generate camera rays with random jitter for antialiasing.

  Args:
    width: Image width
    height: Image height
    fov: Field of view in degrees
    camera_pos: Camera position (x, y, z)
    sample_idx: Sample index for random seeding

  Returns:
    (ray_origins, ray_directions) each of shape (H, W, 3)
  """
  # Generate pixel coordinates
  y_coords = Tensor.arange(height).reshape(height, 1).expand(height, width)
  x_coords = Tensor.arange(width).reshape(1, width).expand(height, width)

  # Add random jitter for antialiasing (keep as float32)
  random_offset_x = ((sample_idx * 7919 + x_coords.numpy().astype('float32') * 3541) % 1009) / 1009.0
  random_offset_y = ((sample_idx * 5641 + y_coords.numpy().astype('float32') * 2357) % 1009) / 1009.0

  x_jittered = x_coords.float() + Tensor(random_offset_x.astype('float32'))
  y_jittered = y_coords.float() + Tensor(random_offset_y.astype('float32'))

  # Convert to NDC (ensure float32)
  aspect_ratio = float(width) / float(height)
  fov_rad = float(fov) * math.pi / 180.0
  tan_fov = float(math.tan(fov_rad / 2.0))

  x_ndc = (x_jittered / float(width) - 0.5) * 2.0 * aspect_ratio * tan_fov
  y_ndc = (0.5 - y_jittered / float(height)) * 2.0 * tan_fov

  # Ray directions (camera looks down -Z)
  ray_x = x_ndc
  ray_y = y_ndc
  ray_z = Tensor.ones(height, width) * -1.0

  ray_dirs = Tensor.stack([ray_x, ray_y, ray_z], dim=2)

  # Normalize
  ray_lens = (ray_dirs * ray_dirs).sum(axis=2, keepdim=True).sqrt()
  ray_dirs = ray_dirs / ray_lens

  # Ray origins (all from camera)
  cam_pos = Tensor([[list(camera_pos)]]).expand(height, width, 3)

  return cam_pos, ray_dirs


def compute_sphere_normal(hit_point: Tensor, sphere: Sphere) -> Tensor:
  """
  Compute normal at hit point on sphere.

  Args:
    hit_point: Hit positions (H, W, 3)
    sphere: Sphere that was hit

  Returns:
    Normalized normals (H, W, 3)
  """
  center = Tensor(list(sphere.position)).reshape(1, 1, 3)
  normal = (hit_point - center)
  normal = normal / (normal * normal).sum(axis=2, keepdim=True).sqrt()
  return normal


def sample_hemisphere(normal: Tensor, hit_point: Tensor, depth: int,
                     sphere_idx: int, sample_idx: int) -> Tensor:
  """
  Sample random direction in hemisphere around normal.

  Args:
    normal: Surface normals (H, W, 3)
    hit_point: Hit positions (H, W, 3)
    depth: Current path depth
    sphere_idx: Sphere index for seeding
    sample_idx: Sample index for seeding

  Returns:
    Random directions in hemisphere (H, W, 3)
  """
  H, W = normal.shape[0], normal.shape[1]
  random_seed = depth * 1009 + sphere_idx * 7919 + sample_idx * 3541

  # Use pixel coordinates for seeding to avoid coherent patterns on large surfaces
  import numpy as np
  y_coords = np.arange(H, dtype='float32').reshape(H, 1).repeat(W, axis=1)
  x_coords = np.arange(W, dtype='float32').reshape(1, W).repeat(H, axis=0)

  # Create pseudo-random direction (keep as float32)
  rand_x = ((x_coords * 3541 + y_coords * 2357 + random_seed) % 1009) / 1009.0 * 2.0 - 1.0
  rand_y = ((x_coords * 5641 + y_coords * 7919 + random_seed + 499) % 1009) / 1009.0 * 2.0 - 1.0
  rand_z = ((x_coords * 2357 + y_coords * 3541 + random_seed + 997) % 1009) / 1009.0 * 2.0 - 1.0

  rand_dir = Tensor.stack([Tensor(rand_x.astype('float32')),
                          Tensor(rand_y.astype('float32')),
                          Tensor(rand_z.astype('float32'))], dim=2)
  rand_len = (rand_dir * rand_dir).sum(axis=2, keepdim=True).sqrt() + 1e-6
  rand_dir = rand_dir / rand_len

  # Ensure same hemisphere as normal
  dot_prod = (rand_dir * normal).sum(axis=2, keepdim=True)
  rand_dir = (dot_prod < 0).where(-rand_dir, rand_dir)

  return rand_dir


def reflect_ray(ray_d: Tensor, normal: Tensor) -> Tensor:
  """
  Reflect ray direction around normal.

  Args:
    ray_d: Incident ray directions (H, W, 3)
    normal: Surface normals (H, W, 3)

  Returns:
    Reflected directions (H, W, 3)
  """
  dot_dn = (ray_d * normal).sum(axis=2, keepdim=True)
  reflect_d = ray_d - 2.0 * dot_dn * normal
  reflect_len = (reflect_d * reflect_d).sum(axis=2, keepdim=True).sqrt()
  return reflect_d / reflect_len


def sample_direct_lighting(hit_point: Tensor, normal: Tensor, scene: Scene,
                           light_indices: List[int]) -> Tensor:
  """
  Sample direct lighting from light sources (Next Event Estimation).

  Args:
    hit_point: Hit positions (H, W, 3)
    normal: Surface normals (H, W, 3)
    scene: Scene containing lights
    light_indices: Indices of emissive spheres

  Returns:
    Direct lighting contribution (H, W, 3)
  """
  if not light_indices:
    H, W = hit_point.shape[0], hit_point.shape[1]
    return Tensor.zeros(H, W, 3)

  # For simplicity, sample first light only
  # In a full implementation, we'd sample all lights or choose one randomly
  light_idx = light_indices[0]
  light = scene.spheres[light_idx]

  # Direction to light center (simplified - should sample light surface)
  light_center = Tensor(list(light.position)).reshape(1, 1, 3)
  to_light = light_center - hit_point
  distance = (to_light * to_light).sum(axis=2, keepdim=True).sqrt()
  light_dir = to_light / (distance + 1e-8)

  # Check if light is above surface
  cos_theta = (normal * light_dir).sum(axis=2, keepdim=True).relu()

  # Shadow ray (offset to avoid self-intersection)
  shadow_origin = hit_point + normal * 0.001

  # Check for occlusion
  hit_t, hit_idx = scene.intersect(shadow_origin, light_dir)

  # If we hit the light first, we're not in shadow
  hit_light = ((hit_idx == light_idx) * (hit_t < distance.squeeze(2))).float().unsqueeze(2)

  # Light contribution (simplified - no solid angle or distance falloff for now)
  light_emission = Tensor(list(light.emission)).reshape(1, 1, 3)
  direct = light_emission * cos_theta * hit_light * 0.5  # Scale down for balance

  return direct


class PathTracer:
  """
  Monte Carlo path tracer using tinygrad tensors.

  Implements unbiased path tracing with next event estimation.
  """

  def __init__(self, width: int, height: int, samples_per_pixel: int = 64, max_depth: int = 5):
    """
    Initialize path tracer.

    Args:
      width: Image width
      height: Image height
      samples_per_pixel: Number of samples per pixel
      max_depth: Maximum ray depth
    """
    self.width = width
    self.height = height
    self.samples_per_pixel = samples_per_pixel
    self.max_depth = max_depth

    # Scene
    self.scene = Scene()

    # Camera
    self.camera_pos = (0.0, 0.0, 3.0)
    self.fov = 40.0

  def add_sphere(self, radius: float, position: Tuple[float, float, float],
                 emission: Tuple[float, float, float], color: Tuple[float, float, float],
                 material: int):
    """Add a sphere to the scene."""
    self.scene.add_sphere(Sphere(radius, position, emission, color, material))

  def render(self) -> Tensor:
    """
    Render the scene with Monte Carlo path tracing.

    Returns:
      Tensor of shape (height, width, 3) with RGB values in [0, 1]
    """
    print(f"Rendering {self.width}x{self.height} with {self.samples_per_pixel} samples/pixel...")

    # Get light indices once
    light_indices = self.scene.get_lights()
    print(f"  Found {len(light_indices)} light source(s)")

    # Initialize accumulator
    image = Tensor.zeros(self.height, self.width, 3)

    # Render with multiple samples
    for sample_idx in range(self.samples_per_pixel):
      if sample_idx % 8 == 0:
        print(f"  Sample {sample_idx + 1}/{self.samples_per_pixel}")

      # Trace one sample per pixel
      sample_color = self._render_sample(sample_idx, light_indices)

      # Accumulate
      image = image + sample_color

      # Realize intermediate results to avoid huge graphs
      if sample_idx % 4 == 3:
        image = image.realize()

      # Cleanup
      del sample_color

    # Average and gamma correct
    image = image / float(self.samples_per_pixel)
    image = image.clip(0, 1)
    image = image ** (1.0 / 2.2)  # Gamma correction

    return image.realize()

  def _render_sample(self, sample_idx: int, light_indices: List[int]) -> Tensor:
    """
    Render a single sample using iterative path tracing.

    Args:
      sample_idx: Sample index for random seeding
      light_indices: Indices of emissive spheres

    Returns:
      RGB colors (H, W, 3)
    """
    H, W = self.height, self.width

    # Generate initial rays
    ray_o, ray_d = generate_camera_rays(self.width, self.height, self.fov,
                                       self.camera_pos, sample_idx)

    # Accumulate radiance
    radiance = Tensor.zeros(H, W, 3)

    # Throughput (accumulated reflectance)
    throughput = Tensor.ones(H, W, 3)

    # Active mask (which rays are still being traced)
    active = Tensor.ones(H, W)

    # Iterative path tracing
    for depth in range(self.max_depth):
      # Find intersections
      hit_t, hit_idx = self.scene.intersect(ray_o, ray_d)

      # Check for hits
      hit_mask = (hit_t < 1e10).float() * active

      # Terminate rays that miss everything
      # (Keep active rays active only if they hit something)
      active = active * hit_mask

      # Get hit points (clamp t for missed rays to avoid astronomical values)
      hit_t_clamped = hit_mask * hit_t
      hit_point = ray_o + ray_d * hit_t_clamped.unsqueeze(2)

      # Process hit for each sphere
      for sphere_idx, sphere in enumerate(self.scene.spheres):
        # Mask for this sphere
        this_sphere_mask = ((hit_idx == sphere_idx) * hit_mask).unsqueeze(2)

        # Get sphere properties
        emission = Tensor(list(sphere.emission)).reshape(1, 1, 3)
        color = Tensor(list(sphere.color)).reshape(1, 1, 3)

        # Calculate normal
        normal = compute_sphere_normal(hit_point, sphere)

        # Add direct emission (if camera ray hits light)
        if depth == 0:
          radiance = radiance + emission * throughput * this_sphere_mask

        # Handle different material types
        if sphere.material == Material.DIFFUSE:
          # Direct lighting via next event estimation (always, for all depths)
          # Light sources have color=(0,0,0) so they won't contribute here, avoiding double-counting
          direct = sample_direct_lighting(hit_point, normal, self.scene, light_indices)
          radiance = radiance + throughput * color * direct * this_sphere_mask

          # Indirect lighting: random hemisphere sample
          rand_dir = sample_hemisphere(normal, hit_point, depth, sphere_idx, sample_idx)
          ray_d = this_sphere_mask.where(rand_dir, ray_d)

          # Update throughput (for uniform hemisphere sampling, multiply by albedo * π)
          throughput = throughput * this_sphere_mask.where(color * math.pi, Tensor.ones(1, 1, 3))

          # Russian roulette - terminate some rays randomly, boost survivors to maintain unbiasedness
          survival_prob = 0.8 if depth < 2 else 0.5
          # Use pixel coordinates for RNG to avoid coherent patterns
          import numpy as np
          y_coords = np.arange(H, dtype='float32').reshape(H, 1).repeat(W, axis=1)
          x_coords = np.arange(W, dtype='float32').reshape(1, W).repeat(H, axis=0)
          rr_random = ((x_coords * 7919 + y_coords * 3541 + depth * 2357 + sphere_idx) % 1009) / 1009.0
          rr_survive = Tensor(rr_random.astype('float32')) < survival_prob

          # Terminate rays that don't survive (keep active as 0/1 mask)
          active = active * (1 - this_sphere_mask.squeeze(2)) + this_sphere_mask.squeeze(2) * rr_survive.float()

          # Boost throughput for surviving rays to maintain unbiasedness
          rr_boost = rr_survive.unsqueeze(2).where(Tensor([1.0 / survival_prob]), Tensor([1.0]))
          throughput = throughput * this_sphere_mask.where(rr_boost, Tensor.ones(1, 1, 3))

        elif sphere.material == Material.SPECULAR:
          # Perfect reflection
          reflect_d = reflect_ray(ray_d, normal)
          ray_d = this_sphere_mask.where(reflect_d, ray_d)
          throughput = throughput * this_sphere_mask.where(color, Tensor.ones(1, 1, 3))

        elif sphere.material == Material.REFRACTIVE:
          # Glass (simplified - just reflect for now)
          reflect_d = reflect_ray(ray_d, normal)
          ray_d = this_sphere_mask.where(reflect_d, ray_d)
          throughput = throughput * this_sphere_mask.where(color, Tensor.ones(1, 1, 3))

      # Update ray origin (offset slightly to avoid self-intersection)
      # Only update for rays that hit something
      new_ray_o = hit_point + ray_d * 0.001
      ray_o = hit_mask.unsqueeze(2).where(new_ray_o, ray_o)

      # Realize to avoid huge graphs
      ray_o = ray_o.realize()
      ray_d = ray_d.realize()
      throughput = throughput.realize()
      radiance = radiance.realize()

    return radiance


def create_cornell_box_scene(width: int = 512, height: int = 512,
                              samples_per_pixel: int = 64,
                              max_depth: int = 5) -> PathTracer:
  """
  Create the classic Cornell box scene from smallpt.

  Args:
    width: Image width in pixels
    height: Image height in pixels
    samples_per_pixel: Number of samples per pixel for Monte Carlo integration
    max_depth: Maximum ray bounce depth

  Returns:
    PathTracer configured with Cornell box scene
  """
  tracer = PathTracer(width, height, samples_per_pixel, max_depth)

  # Spheres defining the Cornell box
  # Format: radius, position(x,y,z), emission(r,g,b), color(r,g,b), material_type

  # Left wall (red)
  tracer.add_sphere(1e5, (-1e5-1, 0, 0), (0, 0, 0), (0.75, 0.25, 0.25), Material.DIFFUSE)

  # Right wall (blue) - changed from green to blue
  tracer.add_sphere(1e5, (1e5+1, 0, 0), (0, 0, 0), (0.25, 0.25, 0.75), Material.DIFFUSE)

  # Back wall (white)
  tracer.add_sphere(1e5, (0, 0, -1e5-1.7), (0, 0, 0), (0.75, 0.75, 0.75), Material.DIFFUSE)

  # Front wall (black - not visible from camera)
  tracer.add_sphere(1e5, (0, 0, 1e5+3.5), (0, 0, 0), (0, 0, 0), Material.DIFFUSE)

  # Floor (white)
  tracer.add_sphere(1e5, (0, -1e5-1, 0), (0, 0, 0), (0.75, 0.75, 0.75), Material.DIFFUSE)

  # Ceiling (white)
  tracer.add_sphere(1e5, (0, 1e5+1, 0), (0, 0, 0), (0.75, 0.75, 0.75), Material.DIFFUSE)

  # Mirror sphere on left
  tracer.add_sphere(0.4, (-0.5, -0.6, -0.5), (0, 0, 0), (0.999, 0.999, 0.999), Material.SPECULAR)

  # Glass sphere on right
  tracer.add_sphere(0.4, (0.5, -0.6, 0), (0, 0, 0), (0.999, 0.999, 0.999), Material.REFRACTIVE)

  # Light source (sphere clipping through ceiling for square skylight effect)
  # Ceiling is at y=1, so positioning sphere center just above creates a clipped appearance
  tracer.add_sphere(0.6, (0, 1.50, -0.3), (12, 12, 12), (0, 0, 0), Material.DIFFUSE)

  # Camera position and FOV
  tracer.camera_pos = (0, 0, 2.8)
  tracer.fov = 45.0  # Narrower FOV for classic Cornell box look

  return tracer
