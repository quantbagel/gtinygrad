"""
Monte Carlo path tracer for gtinygrad.

Implements unbiased path tracing with next event estimation,
multiple samples per pixel, and Russian roulette path termination.
Renders the classic Cornell box scene.
"""

from typing import Tuple, List, Optional
from tinygrad.tensor import Tensor
from tinygrad.engine.jit import TinyJit
import math
import numpy as np
from gtinygrad import sampling


# Helper functions for hot paths (can be JIT-compiled with proper buffer management)
def compute_reservoir_acceptance(weight: Tensor, w_sum: Tensor, random: Tensor) -> Tensor:
  """Compute acceptance probability and test."""
  new_w_sum = w_sum + weight
  accept_prob = weight / (new_w_sum + 1e-8)
  accept = (random < accept_prob).float().unsqueeze(2)  # (H, W, 1)
  return accept, new_w_sum


def compute_ris_weights(w_sum: Tensor, M: Tensor, target_pdf: Tensor) -> Tensor:
  """Compute RIS weights."""
  W = (w_sum / (M + 1e-8)) / (target_pdf + 1e-8)
  return W.clip(0, 100)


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


class HashGrid:
  """World-space hash grid for storing guiding distributions."""

  def __init__(self, cell_size: float = 0.5):
    """
    Initialize hash grid.

    Args:
      cell_size: Size of each grid cell in world space
    """
    self.cell_size = cell_size
    # Dictionary mapping (grid_x, grid_y, grid_z) -> GuideData
    self.grid = {}

  def hash_position(self, position: Tensor) -> Tuple[int, int, int]:
    """
    Convert world position to grid cell coordinates.

    Args:
      position: World position tensor of shape (3,)

    Returns:
      Tuple of (cell_x, cell_y, cell_z)
    """
    pos_np = position.numpy()
    cell_x = int(math.floor(pos_np[0] / self.cell_size))
    cell_y = int(math.floor(pos_np[1] / self.cell_size))
    cell_z = int(math.floor(pos_np[2] / self.cell_size))
    return (cell_x, cell_y, cell_z)

  def insert(self, position: Tensor, direction: Tensor, weight: float):
    """
    Insert a guiding sample at world position.

    Args:
      position: World position tensor of shape (3,)
      direction: Direction tensor of shape (3,)
      weight: Sample weight
    """
    cell = self.hash_position(position)
    if cell not in self.grid:
      self.grid[cell] = {
        'directions': [],
        'weights': []
      }
    self.grid[cell]['directions'].append(direction.numpy())
    self.grid[cell]['weights'].append(weight)

  def query(self, position: Tensor) -> Tuple[Optional[List], Optional[List]]:
    """
    Query guiding distribution at world position.

    Args:
      position: World position tensor of shape (3,)

    Returns:
      Tuple of (directions, weights) or (None, None) if no data
    """
    cell = self.hash_position(position)
    if cell in self.grid:
      dirs = self.grid[cell]['directions']
      weights = self.grid[cell]['weights']
      return dirs, weights
    return None, None


class GuidingDistribution:
  """Density estimation over incident directions for path guiding."""

  def __init__(self, hash_grid: HashGrid):
    """
    Initialize guiding distribution.

    Args:
      hash_grid: HashGrid to use for spatial indexing
    """
    self.hash_grid = hash_grid

  def extract_from_reservoirs(self, reservoirs: 'Reservoir'):
    """
    Extract guiding distribution from finalized reservoirs.

    Args:
      reservoirs: Reservoir containing finalized samples
    """
    H, W = reservoirs.sample_dir.shape[0], reservoirs.sample_dir.shape[1]

    # Clear previous guide
    self.hash_grid.grid.clear()

    # For each pixel's reservoir
    for y in range(H):
      for x in range(W):
        # Get sample data
        direction = reservoirs.sample_dir[y, x]
        hit_point = reservoirs.sample_hit[y, x]
        weight = float(reservoirs.W[y, x].numpy())

        # Only add if significant weight
        if weight > 0.01:
          self.hash_grid.insert(hit_point, direction, weight)

  def sample_direction(self, position: Tensor, random_u: float,
                      random_v: float) -> Optional[Tensor]:
    """
    Sample a direction biased by guiding distribution at position.

    Args:
      position: World position tensor of shape (3,)
      random_u: Random value in [0, 1) for direction selection
      random_v: Random value in [0, 1) for perturbation

    Returns:
      Guided direction tensor of shape (3,) or None if no guidance available
    """
    dirs, weights = self.hash_grid.query(position)

    if dirs is None or len(dirs) == 0:
      # No guidance available - return None (use fallback)
      return None

    # Convert to numpy arrays
    dirs_np = np.array(dirs)
    weights_np = np.array(weights)

    # Normalize weights to probabilities
    weights_np = weights_np / (weights_np.sum() + 1e-8)

    # Sample direction based on weights
    cumsum = np.cumsum(weights_np)
    idx = np.searchsorted(cumsum, random_u)
    idx = min(idx, len(dirs_np) - 1)

    # Return selected direction with small perturbation
    base_dir = dirs_np[idx]

    # Add small random perturbation for exploration
    perturb = np.array([random_u - 0.5, random_v - 0.5,
                       (random_u + random_v) * 0.5 - 0.5]) * 0.2
    guided_dir = base_dir + perturb

    # Normalize
    guided_dir = guided_dir / (np.linalg.norm(guided_dir) + 1e-8)

    return Tensor(guided_dir.astype(np.float32))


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

  # Add random jitter for antialiasing using hash-based sampling
  random_offset_x = sampling.sample_uniform_1d_batch(width, height, sample_idx, 0)
  random_offset_y = sampling.sample_uniform_1d_batch(width, height, sample_idx, 1)

  x_jittered = x_coords.float() + Tensor(random_offset_x)
  y_jittered = y_coords.float() + Tensor(random_offset_y)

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
  Sample random direction in hemisphere around normal using hash-based sampling.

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

  # Dimension index combines depth and sphere_idx to ensure different random values
  dimension = depth * 1000 + sphere_idx * 100

  # Generate random directions using hash-based sampling
  rand_dir_np = sampling.sample_uniform_3d_batch(W, H, sample_idx, dimension)

  # Convert to [-1, 1] range and normalize
  rand_dir_np = rand_dir_np * 2.0 - 1.0

  rand_dir = Tensor(rand_dir_np)
  rand_len = (rand_dir * rand_dir).sum(axis=2, keepdim=True).sqrt() + 1e-6
  rand_dir = rand_dir / rand_len

  # Ensure same hemisphere as normal
  dot_prod = (rand_dir * normal).sum(axis=2, keepdim=True)
  rand_dir = (dot_prod < 0).where(-rand_dir, rand_dir)

  return rand_dir


def sample_hemisphere_jit(normal: Tensor, depth: int, dimension_base: int,
                         sample_seed: Tensor) -> Tensor:
  """
  Sample random directions in hemisphere using cosine-weighted sampling (tensor).

  Args:
    normal: Surface normals (H, W, 3)
    depth: Current path depth
    dimension_base: Base dimension index for sampling
    sample_seed: Tensor seed for random sampling

  Returns:
    Random directions in hemisphere (H, W, 3)
  """
  H, W = normal.shape[0], normal.shape[1]

  u1 = sampling.sample_uniform_tensor(W, H, sample_seed, dimension_base)
  u2 = sampling.sample_uniform_tensor(W, H, sample_seed, dimension_base + 1)

  r = u1.sqrt()
  theta = 2.0 * math.pi * u2

  x = r * theta.cos()
  y = r * theta.sin()
  z = (1.0 - u1).relu().sqrt()

  local_dir = Tensor.stack([x, y, z], dim=2)

  up = Tensor([0.0, 1.0, 0.0]).reshape(1, 1, 3).expand(H, W, 3)
  is_parallel = ((normal * up).sum(axis=2, keepdim=True).abs() > 0.99).float()
  up = is_parallel.where(Tensor([1.0, 0.0, 0.0]).reshape(1, 1, 3).expand(H, W, 3), up)

  tangent = up - (up * normal).sum(axis=2, keepdim=True) * normal
  tangent = tangent / ((tangent * tangent).sum(axis=2, keepdim=True).sqrt() + 1e-8)

  bitangent = Tensor.stack([
    normal[:, :, 1] * tangent[:, :, 2] - normal[:, :, 2] * tangent[:, :, 1],
    normal[:, :, 2] * tangent[:, :, 0] - normal[:, :, 0] * tangent[:, :, 2],
    normal[:, :, 0] * tangent[:, :, 1] - normal[:, :, 1] * tangent[:, :, 0]
  ], dim=2)

  world_dir = (local_dir[:, :, 0:1] * tangent +
               local_dir[:, :, 1:2] * bitangent +
               local_dir[:, :, 2:3] * normal)

  return world_dir


def generate_camera_rays_jit(width: int, height: int, fov: float,
                            camera_pos: Tuple[float, float, float],
                            sample_seed: Tensor) -> Tuple[Tensor, Tensor]:
  """
  Generate camera rays with tensor-based jitter for JIT.

  Args:
    width: Image width
    height: Image height
    fov: Field of view in degrees
    camera_pos: Camera position (x, y, z)
    sample_seed: Tensor seed for random jitter

  Returns:
    (ray_origins, ray_directions) each of shape (H, W, 3)
  """
  y_coords = Tensor.arange(height).reshape(height, 1).expand(height, width)
  x_coords = Tensor.arange(width).reshape(1, width).expand(height, width)

  random_offset_x = sampling.sample_uniform_tensor(width, height, sample_seed, 0)
  random_offset_y = sampling.sample_uniform_tensor(width, height, sample_seed, 1)

  x_jittered = x_coords.float() + random_offset_x
  y_jittered = y_coords.float() + random_offset_y

  aspect_ratio = float(width) / float(height)
  fov_rad = float(fov) * math.pi / 180.0
  tan_fov = float(math.tan(fov_rad / 2.0))

  x_ndc = (x_jittered / float(width) - 0.5) * 2.0 * aspect_ratio * tan_fov
  y_ndc = (0.5 - y_jittered / float(height)) * 2.0 * tan_fov

  ray_x = x_ndc
  ray_y = y_ndc
  ray_z = Tensor.ones(height, width) * -1.0

  ray_dirs = Tensor.stack([ray_x, ray_y, ray_z], dim=2)
  ray_lens = (ray_dirs * ray_dirs).sum(axis=2, keepdim=True).sqrt()
  ray_dirs = ray_dirs / ray_lens

  cam_pos = Tensor([[list(camera_pos)]]).expand(height, width, 3)

  return cam_pos, ray_dirs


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


def refract_ray(ray_d: Tensor, normal: Tensor, entering: Tensor, ior: float = 1.5) -> Tuple[Tensor, Tensor]:
  """
  Refract ray through surface using Snell's law.

  Args:
    ray_d: Incident ray directions (H, W, 3)
    normal: Surface normals (H, W, 3)
    entering: Whether ray is entering material (H, W, 1)
    ior: Index of refraction (glass = 1.5)

  Returns:
    (refracted_direction, is_total_internal_reflection)
  """
  eta = entering.where(Tensor([1.0 / ior]), Tensor([ior]))
  cos_i = -(ray_d * normal).sum(axis=2, keepdim=True)
  n = entering.where(normal, -normal)
  sin2_t = eta * eta * (1.0 - cos_i * cos_i)
  tir = (sin2_t > 1.0).float()

  cos_t = (1.0 - sin2_t).relu().sqrt()
  refract_d = eta * ray_d + (eta * cos_i - cos_t) * n
  refract_len = (refract_d * refract_d).sum(axis=2, keepdim=True).sqrt() + 1e-8
  refract_d = refract_d / refract_len

  return refract_d, tir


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
  inv_dist2 = 1.0 / (distance * distance + 1e-8)

  # Shadow ray (offset to avoid self-intersection)
  shadow_origin = hit_point + normal * 0.001

  # Check for occlusion
  hit_t, hit_idx = scene.intersect(shadow_origin, light_dir)

  # If we hit the light first, we're not in shadow
  hit_light = ((hit_idx == light_idx) * (hit_t < distance.squeeze(2))).float().unsqueeze(2)

  # Light contribution with distance falloff and lambertian BRDF
  light_emission = Tensor(list(light.emission)).reshape(1, 1, 3)
  direct = light_emission * cos_theta * inv_dist2 * hit_light * (1.0 / math.pi)

  return direct


class Reservoir:
  """Weighted reservoir for RIS-based sampling with path context (batched tensor version)."""

  def __init__(self, height: int, width: int):
    """
    Initialize reservoir with batched tensor storage.

    Args:
      height: Image height
      width: Image width
    """
    # Sample data - all pixels stored as tensors
    self.sample_dir = Tensor.zeros(height, width, 3)
    self.sample_radiance = Tensor.zeros(height, width, 3)
    self.sample_hit = Tensor.zeros(height, width, 3)  # World position

    # RIS state
    self.w_sum = Tensor.zeros(height, width)
    self.M = Tensor.zeros(height, width)
    self.W = Tensor.zeros(height, width)

  def update_batched(self, candidate_dir: Tensor, candidate_radiance: Tensor,
                     candidate_hit: Tensor, weight: Tensor, random: Tensor):
    """
    Update all reservoirs with weighted candidates (batched operation, uses JIT).

    Args:
      candidate_dir: Candidate directions (H, W, 3)
      candidate_radiance: Candidate radiance (H, W, 3)
      candidate_hit: Candidate hit positions (H, W, 3)
      weight: Candidate weights (H, W)
      random: Random values for acceptance (H, W)
    """
    # Use JIT-compiled acceptance computation
    accept, new_w_sum = compute_reservoir_acceptance(weight, self.w_sum, random)

    # Update samples where accepted
    self.sample_dir = accept.where(candidate_dir, self.sample_dir)
    self.sample_radiance = accept.where(candidate_radiance, self.sample_radiance)
    self.sample_hit = accept.where(candidate_hit, self.sample_hit)

    self.w_sum = new_w_sum
    self.M = self.M + 1.0

  def finalize_batched(self, target_pdf: Tensor):
    """
    Compute final unbiased RIS weights for all reservoirs (batched operation, uses JIT).

    Args:
      target_pdf: Target PDF values (H, W)
    """
    # Use JIT-compiled RIS weight computation
    self.W = compute_ris_weights(self.w_sum, self.M, target_pdf)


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

    # JIT state
    self._jit_trace = None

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

    # Create JIT function (compiles on first call)
    if self._jit_trace is None:
      print("  Creating JIT-compiled trace function...")
      self._jit_trace = TinyJit(lambda sample_seed: self._render_sample_jit(sample_seed, light_indices))

    # Initialize accumulator
    image = Tensor.zeros(self.height, self.width, 3)

    # Render with multiple samples
    for sample_idx in range(self.samples_per_pixel):
      if sample_idx % 8 == 0:
        print(f"  Sample {sample_idx + 1}/{self.samples_per_pixel}")

      sample_seed = Tensor([sample_idx])
      sample_color = self._jit_trace(sample_seed)

      # Accumulate
      image = image + sample_color

      # Realize intermediate results to avoid huge graphs
      if sample_idx % 4 == 3:
        image = image.realize()

    # Average and gamma correct
    image = image / float(self.samples_per_pixel)
    image = image.clip(0, 1)
    image = image ** (1.0 / 2.2)  # Gamma correction

    return image.realize()

  def _render_sample_jit(self, sample_seed: Tensor, light_indices: List[int]) -> Tensor:
    """
    Render a single sample using tensor-based sampling for JIT.

    Args:
      sample_seed: Tensor seed for random sampling
      light_indices: Indices of emissive spheres

    Returns:
      RGB colors (H, W, 3)
    """
    H, W = self.height, self.width

    # Generate initial rays
    ray_o, ray_d = generate_camera_rays_jit(self.width, self.height, self.fov,
                                           self.camera_pos, sample_seed)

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

        # Add emission at any depth (needed for reflections/refractions)
        radiance = radiance + emission * throughput * this_sphere_mask

        # Handle different material types
        if sphere.material == Material.DIFFUSE:
          # Direct lighting via next event estimation
          direct = sample_direct_lighting(hit_point, normal, self.scene, light_indices)
          radiance = radiance + throughput * color * direct * this_sphere_mask

          # Indirect lighting: random hemisphere sample
          dimension_base = depth * 1000 + sphere_idx * 100
          rand_dir = sample_hemisphere_jit(normal, depth, dimension_base, sample_seed)
          ray_d = this_sphere_mask.where(rand_dir, ray_d)

          # Update throughput (multiply by albedo only)
          throughput = throughput * this_sphere_mask.where(color, Tensor.ones(1, 1, 3))

          # Russian roulette
          survival_prob = 0.8 if depth < 2 else 0.5
          dimension = depth * 10000 + sphere_idx * 1000 + 999
          rr_random = sampling.sample_uniform_tensor(W, H, sample_seed, dimension)
          rr_survive = rr_random < survival_prob

          # Terminate rays that don't survive (keep active as 0/1 mask)
          active = active * (1 - this_sphere_mask.squeeze(2)) + this_sphere_mask.squeeze(2) * rr_survive.float()

          # Boost throughput for surviving rays
          rr_boost = rr_survive.unsqueeze(2).where(Tensor([1.0 / survival_prob]), Tensor([1.0]))
          throughput = throughput * this_sphere_mask.where(rr_boost, Tensor.ones(1, 1, 3))

        elif sphere.material == Material.SPECULAR:
          # Perfect reflection
          reflect_d = reflect_ray(ray_d, normal)
          ray_d = this_sphere_mask.where(reflect_d, ray_d)
          throughput = throughput * this_sphere_mask.where(color, Tensor.ones(1, 1, 3))

        elif sphere.material == Material.REFRACTIVE:
          # Glass with Fresnel reflection/refraction
          ray_dot_normal = (ray_d * normal).sum(axis=2, keepdim=True)
          entering = (ray_dot_normal < 0).float()
          refract_d, tir = refract_ray(ray_d, normal, entering)
          reflect_d = reflect_ray(ray_d, normal)

          cos_i = ray_dot_normal.abs()
          r0 = ((1.5 - 1.0) / (1.5 + 1.0)) ** 2
          reflect_prob = r0 + (1.0 - r0) * (1.0 - cos_i) ** 5
          reflect_prob = tir.where(Tensor.ones(1, 1, 1), reflect_prob)

          dimension = depth * 10000 + sphere_idx * 1000 + 321
          refl_rand = sampling.sample_uniform_tensor(W, H, sample_seed, dimension).unsqueeze(2)
          choose_reflect = (refl_rand < reflect_prob).float()

          refractive_dir = choose_reflect.where(reflect_d, refract_d)
          ray_d = this_sphere_mask.where(refractive_dir, ray_d)

          inv_reflect = 1.0 / (reflect_prob + 1e-6)
          inv_refract = 1.0 / ((1.0 - reflect_prob) + 1e-6)
          refract_scale = choose_reflect.where(inv_reflect, inv_refract)
          throughput = throughput * this_sphere_mask.where(color * refract_scale, Tensor.ones(1, 1, 3))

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

        # Add emission at any depth (needed for reflections/refractions)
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

          # Update throughput (multiply by albedo only - cosine term handled by hemisphere sampling)
          throughput = throughput * this_sphere_mask.where(color, Tensor.ones(1, 1, 3))

          # Russian roulette - terminate some rays randomly, boost survivors to maintain unbiasedness
          survival_prob = 0.8 if depth < 2 else 0.5
          # Use hash-based sampling to ensure independent random values per sample
          dimension = depth * 10000 + sphere_idx * 1000 + 999  # Offset to avoid collision with hemisphere
          rr_random_np = sampling.sample_uniform_1d_batch(W, H, sample_idx, dimension)
          rr_survive = Tensor(rr_random_np) < survival_prob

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
          # Glass with Fresnel reflection/refraction
          ray_dot_normal = (ray_d * normal).sum(axis=2, keepdim=True)
          entering = (ray_dot_normal < 0).float()
          refract_d, tir = refract_ray(ray_d, normal, entering)
          reflect_d = reflect_ray(ray_d, normal)

          cos_i = ray_dot_normal.abs()
          r0 = ((1.5 - 1.0) / (1.5 + 1.0)) ** 2
          reflect_prob = r0 + (1.0 - r0) * (1.0 - cos_i) ** 5
          reflect_prob = tir.where(Tensor.ones(1, 1, 1), reflect_prob)

          dimension = depth * 10000 + sphere_idx * 1000 + 321
          refl_rand = sampling.sample_uniform_tensor(W, H, sample_seed, dimension).unsqueeze(2)
          choose_reflect = (refl_rand < reflect_prob).float()

          refractive_dir = choose_reflect.where(reflect_d, refract_d)
          ray_d = this_sphere_mask.where(refractive_dir, ray_d)

          inv_reflect = 1.0 / (reflect_prob + 1e-6)
          inv_refract = 1.0 / ((1.0 - reflect_prob) + 1e-6)
          refract_scale = choose_reflect.where(inv_reflect, inv_refract)
          throughput = throughput * this_sphere_mask.where(color * refract_scale, Tensor.ones(1, 1, 3))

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


class ReSTIRPGRenderer:
  """ReSTIR PG renderer with path guiding (SIGGRAPH Asia 2025) - Optimized with batched tensor ops."""

  def __init__(self, width: int, height: int, num_candidates: int = 8,
               num_frames: int = 5, max_depth: int = 2):
    """
    Initialize ReSTIR PG renderer with batched tensor operations.

    Args:
      width: Image width
      height: Image height
      num_candidates: Number of candidates per pixel per frame
      num_frames: Number of frames to render and accumulate
      max_depth: Maximum ray bounce depth (1 = primary only, 2 = primary + 1 bounce, 3 = primary + 2 bounces, etc.)
    """
    self.width = width
    self.height = height
    self.num_candidates = num_candidates
    self.num_frames = num_frames
    self.max_depth = max_depth

    # Scene
    self.scene = Scene()

    # Camera
    self.camera_pos = (0.0, 0.0, 3.0)
    self.fov = 40.0

    # ReSTIR state - single batched reservoir for all pixels
    self.reservoir = Reservoir(height, width)
    self.prev_reservoir = None

    # Path guiding (not used in simplified version)
    self.hash_grid = HashGrid(cell_size=0.5)
    self.guiding_dist = None

  def add_sphere(self, radius: float, position: Tuple[float, float, float],
                emission: Tuple[float, float, float],
                color: Tuple[float, float, float], material: int):
    """Add a sphere to the scene."""
    self.scene.add_sphere(Sphere(radius, position, emission, color, material))

  def render(self) -> Tensor:
    """
    Render all frames with ReSTIR PG.

    Returns:
      Tensor of shape (height, width, 3) with RGB values in [0, 1]
    """
    print(f"Rendering {self.width}x{self.height} with ReSTIR PG...")
    print(f"  Candidates: {self.num_candidates}, Frames: {self.num_frames}")

    final_image = None

    for frame_idx in range(self.num_frames):
      print(f"  Frame {frame_idx + 1}/{self.num_frames}")

      # Render single frame
      frame_image = self._render_frame(frame_idx)

      # Accumulate (average across frames)
      if final_image is None:
        final_image = frame_image
      else:
        final_image = final_image + frame_image

    # Average
    final_image = final_image / float(self.num_frames)

    # Gamma correction
    final_image = final_image.clip(0, 1)
    final_image = final_image ** (1.0 / 2.2)

    return final_image.realize()

  def _render_frame(self, frame_idx: int) -> Tensor:
    """
    Render a single frame with ReSTIR PG pipeline (batched operations).

    Args:
      frame_idx: Current frame index

    Returns:
      Frame image (H, W, 3)
    """
    # Phase 1: Generate candidates (batched)
    self._generate_guided_candidates(frame_idx, self.guiding_dist)

    # Phase 2: Temporal reuse (batched)
    if self.prev_reservoir is not None:
      self._temporal_reuse()

    # Phase 3: Spatial reuse (batched)
    self._spatial_reuse()

    # Phase 4: Finalize reservoirs (batched)
    self._finalize_reservoirs()

    # Phase 5: Extract guiding distribution for next frame (skipped in simplified version)
    # self.guiding_dist = GuidingDistribution(self.hash_grid)
    # self.guiding_dist.extract_from_reservoirs(self.reservoir)

    # Phase 6: Output image (batched)
    image = self._compute_output_image()

    # Save for next frame
    self.prev_reservoir = self.reservoir
    self._reset_reservoirs()

    return image

  def _trace_path_batched(self, ray_o: Tensor, ray_d: Tensor, depth: int, throughput: Tensor) -> Tensor:
    """
    Trace paths for all pixels with multiple bounces (batched) with proper throughput tracking.

    Args:
      ray_o: Ray origins (H, W, 3)
      ray_d: Ray directions (H, W, 3)
      depth: Current recursion depth
      throughput: Accumulated path throughput (H, W, 3)

    Returns:
      Radiance for all rays (H, W, 3)
    """
    H, W = ray_o.shape[0], ray_o.shape[1]

    # Trace to first hit
    hit_t, hit_idx = self.scene.intersect(ray_o, ray_d)
    hit_mask = (hit_t < 1e10).float()  # (H, W)
    hit_point = ray_o + ray_d * hit_t.unsqueeze(2)  # (H, W, 3)

    # Initialize radiance
    radiance = Tensor.zeros(H, W, 3)

    # Get light indices
    light_indices = self.scene.get_lights()

    # Process each sphere's contributions
    for sphere_idx, sphere in enumerate(self.scene.spheres):
      # Mask for pixels that hit this sphere
      sphere_mask = ((hit_idx == sphere_idx) * hit_mask).float().unsqueeze(2)  # (H, W, 1)

      # Get sphere properties
      emission = Tensor(list(sphere.emission)).reshape(1, 1, 3)
      color = Tensor(list(sphere.color)).reshape(1, 1, 3)

      # Add emission (with throughput)
      radiance = radiance + sphere_mask * throughput * emission

      # Add direct lighting (next event estimation)
      if light_indices and sphere.material == Material.DIFFUSE:
        # Compute normals
        normal = compute_sphere_normal(hit_point, sphere)

        # Sample direct lighting
        direct = sample_direct_lighting(hit_point, normal, self.scene, light_indices)

        # Add diffuse contribution (with throughput)
        radiance = radiance + sphere_mask * throughput * color * direct

      # Indirect lighting (recursive if not at max depth)
      if depth < self.max_depth and sphere.material == Material.DIFFUSE:
        # Sample hemisphere direction for all pixels
        hemisphere_dirs = sampling.sample_hemisphere_direction(W, H, depth, sphere_idx)
        bounce_dir = Tensor(hemisphere_dirs)

        # Compute normals for orientation
        normal = compute_sphere_normal(hit_point, sphere)

        # Ensure same hemisphere as normal (batch operation)
        dot_prod = (bounce_dir * normal).sum(axis=2, keepdim=True)
        bounce_dir = (dot_prod < 0).where(-bounce_dir, bounce_dir)

        # Offset origin to avoid self-intersection
        bounce_origin = hit_point + normal * 0.001

        # Update throughput for indirect lighting (albedo * cos_theta * hemisphere PDF compensation)
        cos_theta = (bounce_dir * normal).sum(axis=2, keepdim=True).relu()
        new_throughput = throughput * sphere_mask * color * cos_theta * 2.0  # 2.0 compensates for hemisphere PDF (1/2π)

        # Recursively trace bounce with updated throughput
        # Note: This creates a large computation graph for deep paths
        bounce_radiance = self._trace_path_batched(bounce_origin, bounce_dir, depth + 1, new_throughput)

        # Add indirect contribution (throughput already applied in recursive call)
        radiance = radiance + sphere_mask * bounce_radiance

    return radiance

  def _generate_guided_candidates(self, frame_idx: int,
                                 guiding_dist: Optional[GuidingDistribution]) -> None:
    """
    Generate path candidates with batched tensor operations and multiple bounces.

    Args:
      frame_idx: Current frame index
      guiding_dist: Guiding distribution (unused in simplified version)
    """
    H, W = self.height, self.width

    # Luminance weights for computing sample weights
    lum_weights = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)

    for candidate_idx in range(self.num_candidates):
      # Generate camera rays for all pixels (batched)
      ray_o, ray_d = generate_camera_rays(W, H, self.fov,
                                         self.camera_pos, candidate_idx)

      # Initialize throughput (start with full throughput)
      initial_throughput = Tensor.ones(H, W, 3)

      # Trace paths with multiple bounces (batched)
      radiance_batch = self._trace_path_batched(ray_o, ray_d, depth=1, throughput=initial_throughput)

      # Compute hit point for reservoir storage
      hit_t, _ = self.scene.intersect(ray_o, ray_d)
      hit_point = ray_o + ray_d * hit_t.unsqueeze(2)

      # Compute weights (luminance) for all pixels
      weights = (radiance_batch * Tensor(lum_weights).reshape(1, 1, 3)).sum(axis=2)  # (H, W)

      # Generate random values for acceptance (batched)
      random_np = sampling.sample_uniform_1d_batch(W, H, candidate_idx, 3)
      random_batch = Tensor(random_np)

      # Update all reservoirs in one batched call
      self.reservoir.update_batched(
        candidate_dir=ray_d,
        candidate_radiance=radiance_batch,
        candidate_hit=hit_point,
        weight=weights,
        random=random_batch
      )

      # Realize to avoid huge graphs
      self.reservoir.sample_dir = self.reservoir.sample_dir.realize()
      self.reservoir.sample_radiance = self.reservoir.sample_radiance.realize()
      self.reservoir.sample_hit = self.reservoir.sample_hit.realize()
      self.reservoir.w_sum = self.reservoir.w_sum.realize()
      self.reservoir.M = self.reservoir.M.realize()

  def _temporal_reuse(self):
    """Reuse samples from previous frame (batched operation)."""
    H, W = self.height, self.width

    # Compute weights for all pixels at once
    lum_weights = Tensor([0.2126, 0.7152, 0.0722]).reshape(1, 1, 3)
    weights = (self.prev_reservoir.sample_radiance * lum_weights).sum(axis=2)  # (H, W)

    # Generate random values for all pixels
    random_np = sampling.sample_uniform_1d_batch(W, H, 999, 0)
    random_batch = Tensor(random_np)

    # Update all reservoirs with previous frame's samples (batched)
    self.reservoir.update_batched(
      candidate_dir=self.prev_reservoir.sample_dir,
      candidate_radiance=self.prev_reservoir.sample_radiance,
      candidate_hit=self.prev_reservoir.sample_hit,
      weight=weights,
      random=random_batch
    )

  def _spatial_reuse(self, num_neighbors: int = 3):
    """
    Share samples between neighboring pixels (batched operation).

    Args:
      num_neighbors: Number of neighbors to reuse from
    """
    H, W = self.height, self.width
    offsets = [(0, 1), (1, 0), (0, -1), (-1, 0)]
    lum_weights = Tensor([0.2126, 0.7152, 0.0722]).reshape(1, 1, 3)

    for neighbor_idx, (dy, dx) in enumerate(offsets[:num_neighbors]):
      # Shift reservoir data by offset (with padding)
      # Create shifted versions using slicing
      if dy == 0 and dx == 1:  # Right neighbor
        neighbor_dir = Tensor.cat(self.reservoir.sample_dir[:, :-1], self.reservoir.sample_dir[:, -1:], dim=1)
        neighbor_rad = Tensor.cat(self.reservoir.sample_radiance[:, :-1], self.reservoir.sample_radiance[:, -1:], dim=1)
        neighbor_hit = Tensor.cat(self.reservoir.sample_hit[:, :-1], self.reservoir.sample_hit[:, -1:], dim=1)
      elif dy == 1 and dx == 0:  # Bottom neighbor
        neighbor_dir = Tensor.cat(self.reservoir.sample_dir[:-1, :], self.reservoir.sample_dir[-1:, :], dim=0)
        neighbor_rad = Tensor.cat(self.reservoir.sample_radiance[:-1, :], self.reservoir.sample_radiance[-1:, :], dim=0)
        neighbor_hit = Tensor.cat(self.reservoir.sample_hit[:-1, :], self.reservoir.sample_hit[-1:, :], dim=0)
      elif dy == 0 and dx == -1:  # Left neighbor
        neighbor_dir = Tensor.cat(self.reservoir.sample_dir[:, :1], self.reservoir.sample_dir[:, 1:], dim=1)
        neighbor_rad = Tensor.cat(self.reservoir.sample_radiance[:, :1], self.reservoir.sample_radiance[:, 1:], dim=1)
        neighbor_hit = Tensor.cat(self.reservoir.sample_hit[:, :1], self.reservoir.sample_hit[:, 1:], dim=1)
      elif dy == -1 and dx == 0:  # Top neighbor
        neighbor_dir = Tensor.cat(self.reservoir.sample_dir[:1, :], self.reservoir.sample_dir[1:, :], dim=0)
        neighbor_rad = Tensor.cat(self.reservoir.sample_radiance[:1, :], self.reservoir.sample_radiance[1:, :], dim=0)
        neighbor_hit = Tensor.cat(self.reservoir.sample_hit[:1, :], self.reservoir.sample_hit[1:, :], dim=0)

      # Compute weights for all pixels
      weights = (neighbor_rad * lum_weights).sum(axis=2)

      # Generate random values for all pixels
      random_np = sampling.sample_uniform_1d_batch(W, H, neighbor_idx + 1000, 0)
      random_batch = Tensor(random_np)

      # Update all reservoirs with neighbor samples (batched)
      self.reservoir.update_batched(
        candidate_dir=neighbor_dir,
        candidate_radiance=neighbor_rad,
        candidate_hit=neighbor_hit,
        weight=weights,
        random=random_batch
      )

  def _finalize_reservoirs(self):
    """Finalize all reservoirs with target PDFs (batched operation)."""
    # Compute target PDF for all pixels at once
    lum_weights = Tensor([0.2126, 0.7152, 0.0722]).reshape(1, 1, 3)
    target_pdf = (self.reservoir.sample_radiance * lum_weights).sum(axis=2)  # (H, W)

    # Finalize all reservoirs (batched)
    self.reservoir.finalize_batched(target_pdf)

  def _compute_output_image(self) -> Tensor:
    """
    Compute final output image from reservoirs (batched operation).

    Returns:
      Image tensor (H, W, 3)
    """
    # Compute weighted radiance for all pixels at once
    image = self.reservoir.sample_radiance * self.reservoir.W.unsqueeze(2)
    return image

  def _reservoirs_to_tensor(self) -> Reservoir:
    """
    Return current reservoir (already in tensor format).

    Returns:
      Reservoir with tensors of shape (H, W, ...)
    """
    return self.reservoir

  def _reset_reservoirs(self):
    """Reset reservoir for next frame."""
    H, W = self.height, self.width
    self.reservoir = Reservoir(H, W)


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


def create_cornell_box_restir_scene(width: int = 256, height: int = 256,
                                    num_candidates: int = 16,
                                    num_frames: int = 5,
                                    max_depth: int = 2) -> ReSTIRPGRenderer:
  """
  Create Cornell box scene with ReSTIR PG renderer.

  Args:
    width: Image width in pixels
    height: Image height in pixels
    num_candidates: Number of candidates per pixel per frame
    num_frames: Number of frames to render
    max_depth: Maximum ray bounce depth (1 = primary only, 2 = primary + 1 bounce, 3 = primary + 2 bounces, etc.)

  Returns:
    ReSTIRPGRenderer configured with Cornell box scene
  """
  renderer = ReSTIRPGRenderer(width, height, num_candidates, num_frames, max_depth)

  # Spheres defining the Cornell box (same as PathTracer version)

  # Left wall (red)
  renderer.add_sphere(1e5, (-1e5-1, 0, 0), (0, 0, 0), (0.75, 0.25, 0.25), Material.DIFFUSE)

  # Right wall (blue)
  renderer.add_sphere(1e5, (1e5+1, 0, 0), (0, 0, 0), (0.25, 0.25, 0.75), Material.DIFFUSE)

  # Back wall (white)
  renderer.add_sphere(1e5, (0, 0, -1e5-1.7), (0, 0, 0), (0.75, 0.75, 0.75), Material.DIFFUSE)

  # Front wall (black - not visible from camera)
  renderer.add_sphere(1e5, (0, 0, 1e5+3.5), (0, 0, 0), (0, 0, 0), Material.DIFFUSE)

  # Floor (white)
  renderer.add_sphere(1e5, (0, -1e5-1, 0), (0, 0, 0), (0.75, 0.75, 0.75), Material.DIFFUSE)

  # Ceiling (white)
  renderer.add_sphere(1e5, (0, 1e5+1, 0), (0, 0, 0), (0.75, 0.75, 0.75), Material.DIFFUSE)

  # Mirror sphere on left
  renderer.add_sphere(0.4, (-0.5, -0.6, -0.5), (0, 0, 0), (0.999, 0.999, 0.999), Material.SPECULAR)

  # Glass sphere on right
  renderer.add_sphere(0.4, (0.5, -0.6, 0), (0, 0, 0), (0.999, 0.999, 0.999), Material.REFRACTIVE)

  # Light source
  renderer.add_sphere(0.6, (0, 1.50, -0.3), (12, 12, 12), (0, 0, 0), Material.DIFFUSE)

  # Camera position and FOV
  renderer.camera_pos = (0, 0, 2.8)
  renderer.fov = 45.0

  return renderer
