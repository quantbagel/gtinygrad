"""
Continuous Gaussian Photon Fields for Photon Mapping.

Implements the technique from "From Particles to Fields: Reframing Photon
Mapping with Continuous Gaussian Photon Fields" which represents photons as
3D Gaussian primitives rather than discrete particles. This enables:
- Efficient multi-view rendering (photon field is view-independent)
- Better handling of caustics and specular-diffuse interactions
- Smoother radiance estimates with continuous reconstruction

Based on: arXiv:2512.12459 (Dec 2025)
"""

from typing import Tuple, List, Optional
from tinygrad.tensor import Tensor
import math
import numpy as np


class GaussianPhoton:
  """
  A single Gaussian photon primitive.

  Represents a photon's contribution as a 3D Gaussian with:
  - Position (mean)
  - Covariance matrix (spread/orientation)
  - Flux (radiance contribution)
  - Direction (for directional effects)
  """

  def __init__(self, position: Tuple[float, float, float],
               flux: Tuple[float, float, float],
               direction: Tuple[float, float, float],
               radius: float = 0.1):
    """
    Create a Gaussian photon.

    Args:
      position: 3D position (mean of Gaussian)
      flux: RGB flux/radiance
      direction: Incident direction
      radius: Gaussian spread (isotropic for simplicity)
    """
    self.position = position
    self.flux = flux
    self.direction = direction
    self.radius = radius

  def evaluate(self, query_pos: Tensor, query_normal: Tensor) -> Tensor:
    """
    Evaluate Gaussian photon contribution at query point.

    Args:
      query_pos: Query positions (H, W, 3)
      query_normal: Surface normals at query points (H, W, 3)

    Returns:
      Radiance contribution (H, W, 3)
    """
    # Distance from photon to query point
    photon_pos = Tensor(list(self.position)).reshape(1, 1, 3)
    delta = query_pos - photon_pos
    dist_sq = (delta * delta).sum(axis=2, keepdim=True)

    # Gaussian weight: exp(-dist^2 / (2*sigma^2))
    sigma_sq = self.radius * self.radius
    weight = (-dist_sq / (2.0 * sigma_sq)).exp()

    # Directional term: cos(angle between photon direction and surface normal)
    photon_dir = Tensor(list(self.direction)).reshape(1, 1, 3)
    cos_theta = -(photon_dir * query_normal).sum(axis=2, keepdim=True).relu()

    # Flux contribution
    flux = Tensor(list(self.flux)).reshape(1, 1, 3)

    # Radiance = weight * flux * cos_theta / (pi * sigma^2)
    # Use less aggressive normalization for more visible photons
    normalization = 1.0 / math.pi  # Simplified normalization
    radiance = flux * weight * cos_theta * normalization

    return radiance


class PhotonField:
  """
  Collection of Gaussian photons forming a continuous radiance field.

  The photon field is built via light tracing from light sources
  and can be queried to estimate indirect illumination.
  """

  def __init__(self):
    """Create empty photon field."""
    self.photons: List[GaussianPhoton] = []

  def add_photon(self, photon: GaussianPhoton):
    """Add a Gaussian photon to the field."""
    self.photons.append(photon)

  def query(self, position: Tensor, normal: Tensor, max_photons: int = 50) -> Tensor:
    """
    Query photon field for radiance at given position.

    Args:
      position: Query positions (H, W, 3)
      normal: Surface normals (H, W, 3)
      max_photons: Maximum photons to consider (for performance)

    Returns:
      Estimated radiance (H, W, 3)
    """
    H, W = position.shape[0], position.shape[1]
    radiance = Tensor.zeros(H, W, 3)

    # Accumulate contributions from nearby photons
    num_photons = min(len(self.photons), max_photons)
    for i in range(num_photons):
      photon = self.photons[i]
      contribution = photon.evaluate(position, normal)
      radiance = radiance + contribution

    return radiance

  def build_from_light_tracing(self, scene, light_indices: List[int],
                                num_photons: int, photon_radius: float):
    """
    Build photon field by tracing photons from light sources.

    Args:
      scene: Scene to trace photons in
      light_indices: Indices of light sources
      num_photons: Total photons to emit
      photon_radius: Radius for Gaussian photons
    """
    if not light_indices:
      return

    photons_per_light = num_photons // len(light_indices)

    for light_idx in light_indices:
      light = scene.spheres[light_idx]

      # Emit photons from light surface
      for photon_idx in range(photons_per_light):
        # Generate random direction from light
        # Simple uniform sphere sampling (can be improved)
        seed = light_idx * 7919 + photon_idx * 3541

        # Random direction (simplified - uniform sphere)
        theta = ((seed * 2357) % 1009) / 1009.0 * 2.0 * math.pi
        phi = ((seed * 5641) % 1009) / 1009.0 * math.pi

        dir_x = math.sin(phi) * math.cos(theta)
        dir_y = math.sin(phi) * math.sin(theta)
        dir_z = math.cos(phi)

        direction = (dir_x, dir_y, dir_z)

        # Initial photon position (on light surface)
        light_pos = light.position
        photon_pos = (
          light_pos[0] + dir_x * light.radius,
          light_pos[1] + dir_y * light.radius,
          light_pos[2] + dir_z * light.radius
        )

        # Initial flux (scaled by emission and number of photons)
        # Use less aggressive scaling to make photons more visible
        flux_scale = 100.0 / float(photons_per_light)
        flux = tuple(e * flux_scale for e in light.emission)

        # Trace photon through scene
        self._trace_photon(scene, photon_pos, direction, flux,
                          photon_radius, max_bounces=3)

  def _trace_photon(self, scene, position: Tuple[float, float, float],
                    direction: Tuple[float, float, float],
                    flux: Tuple[float, float, float],
                    radius: float, max_bounces: int):
    """
    Trace a single photon through the scene.

    Args:
      scene: Scene to trace in
      position: Current photon position
      direction: Current photon direction
      flux: Current photon flux
      radius: Gaussian radius for deposited photons
      max_bounces: Maximum number of bounces
    """
    current_pos = position
    current_dir = direction
    current_flux = flux

    for bounce in range(max_bounces):
      # Create ray tensors for intersection testing
      ray_o = Tensor(list(current_pos)).reshape(1, 1, 3)
      ray_d = Tensor(list(current_dir)).reshape(1, 1, 3)

      # Find intersection
      hit_t, hit_idx = scene.intersect(ray_o, ray_d)

      # Check if hit
      if hit_t.numpy()[0, 0] >= 1e10:
        break  # No hit

      sphere_idx = int(hit_idx.numpy()[0, 0])
      sphere = scene.spheres[sphere_idx]

      # Don't deposit photons on lights
      if sphere.is_emissive():
        break

      # Compute hit point
      t = float(hit_t.numpy()[0, 0])
      hit_pos = (
        current_pos[0] + current_dir[0] * t,
        current_pos[1] + current_dir[1] * t,
        current_pos[2] + current_dir[2] * t
      )

      # Compute normal
      normal = (
        hit_pos[0] - sphere.position[0],
        hit_pos[1] - sphere.position[1],
        hit_pos[2] - sphere.position[2]
      )
      normal_len = math.sqrt(sum(n*n for n in normal))
      normal = tuple(n / normal_len for n in normal)

      # Only deposit on diffuse surfaces (where photon mapping is most useful)
      from gtinygrad.raytrace import Material
      if sphere.material == Material.DIFFUSE:
        # Deposit Gaussian photon at this location
        photon = GaussianPhoton(hit_pos, current_flux, current_dir, radius)
        self.add_photon(photon)

        # Russian roulette termination
        max_flux = max(current_flux)
        if max_flux < 0.1 or bounce >= max_bounces - 1:
          break

        # Continue tracing (simplified - random hemisphere bounce)
        # In production, we'd importance sample based on BRDF
        seed = bounce * 1009 + int(hit_pos[0] * 1000) % 7919

        rand_theta = ((seed * 2357) % 1009) / 1009.0 * 2.0 * math.pi
        rand_phi = ((seed * 5641) % 1009) / 1009.0 * 0.5 * math.pi

        rand_dir = (
          math.sin(rand_phi) * math.cos(rand_theta),
          math.sin(rand_phi) * math.sin(rand_theta),
          math.cos(rand_phi)
        )

        # Ensure same hemisphere as normal
        dot = sum(rand_dir[i] * normal[i] for i in range(3))
        if dot < 0:
          rand_dir = tuple(-d for d in rand_dir)

        # Update for next bounce
        current_pos = tuple(hit_pos[i] + normal[i] * 0.001 for i in range(3))
        current_dir = rand_dir
        current_flux = tuple(f * sphere.color[i] for i, f in enumerate(current_flux))

      else:
        # For specular/refractive surfaces, continue tracing but don't deposit
        # (Photon mapping excels at caustics, which form on diffuse surfaces)
        from gtinygrad.raytrace import Material
        if sphere.material == Material.SPECULAR:
          # Reflect
          dot = sum(current_dir[i] * normal[i] for i in range(3))
          reflect_dir = tuple(current_dir[i] - 2.0 * dot * normal[i] for i in range(3))

          current_pos = tuple(hit_pos[i] + normal[i] * 0.001 for i in range(3))
          current_dir = reflect_dir
          current_flux = tuple(f * sphere.color[i] for i, f in enumerate(current_flux))

        elif sphere.material == Material.REFRACTIVE:
          # Glass - simplified refraction (just pass through with slight refraction)
          # For caustics demo, we approximate refraction
          dot = sum(current_dir[i] * normal[i] for i in range(3))

          # Approximate refraction (simplified Snell's law)
          # For glass n ≈ 1.5, but we'll use simple pass-through with slight bend
          if dot < 0:  # Entering glass
            # Bend ray slightly toward normal
            refract_dir = tuple(current_dir[i] - 0.3 * normal[i] for i in range(3))
          else:  # Exiting glass
            # Bend ray slightly away from normal
            refract_dir = tuple(current_dir[i] + 0.3 * normal[i] for i in range(3))

          # Normalize
          refract_len = math.sqrt(sum(d*d for d in refract_dir))
          refract_dir = tuple(d / refract_len for d in refract_dir)

          # Move ray inside/outside glass
          current_pos = tuple(hit_pos[i] + current_dir[i] * 0.001 for i in range(3))
          current_dir = refract_dir
          current_flux = tuple(f * sphere.color[i] for i, f in enumerate(current_flux))

        else:
          break  # Unsupported material


class PhotonFieldRenderer:
  """
  Path tracer enhanced with Gaussian photon field for indirect illumination.

  Combines:
  - Direct lighting via path tracing
  - Indirect lighting via photon field query
  - Particularly effective for caustics (light through glass onto diffuse surfaces)
  """

  def __init__(self, width: int, height: int,
               num_photons: int = 10000,
               photon_radius: float = 0.15,
               samples_per_pixel: int = 16,
               max_depth: int = 3):
    """
    Initialize photon field renderer.

    Args:
      width: Image width
      height: Image height
      num_photons: Number of photons to emit during light tracing
      photon_radius: Radius for Gaussian photons
      samples_per_pixel: Samples per pixel for final gather
      max_depth: Maximum path depth
    """
    self.width = width
    self.height = height
    self.num_photons = num_photons
    self.photon_radius = photon_radius
    self.samples_per_pixel = samples_per_pixel
    self.max_depth = max_depth

    # Import from raytrace module
    from gtinygrad.raytrace import Scene, Material, generate_camera_rays
    from gtinygrad.raytrace import compute_sphere_normal, reflect_ray

    self.Scene = Scene
    self.Material = Material
    self.generate_camera_rays = generate_camera_rays
    self.compute_sphere_normal = compute_sphere_normal
    self.reflect_ray = reflect_ray

    # Scene
    self.scene = Scene()

    # Camera
    self.camera_pos = (0.0, 0.0, 3.0)
    self.fov = 40.0

    # Photon field (built during preprocessing)
    self.photon_field = PhotonField()

  def add_sphere(self, radius: float, position: Tuple[float, float, float],
                 emission: Tuple[float, float, float],
                 color: Tuple[float, float, float],
                 material: int):
    """Add a sphere to the scene."""
    from gtinygrad.raytrace import Sphere
    self.scene.add_sphere(Sphere(radius, position, emission, color, material))

  def build_photon_field(self):
    """Build photon field via light tracing (preprocessing step)."""
    print(f"Building photon field with {self.num_photons} photons...")

    light_indices = self.scene.get_lights()
    print(f"  Found {len(light_indices)} light source(s)")

    if not light_indices:
      print("  Warning: No lights found, photon field will be empty")
      return

    self.photon_field.build_from_light_tracing(
      self.scene, light_indices, self.num_photons, self.photon_radius
    )

    print(f"  Photon field built with {len(self.photon_field.photons)} photons")

  def render(self) -> Tensor:
    """
    Render scene using photon field for indirect illumination.

    Returns:
      RGB image tensor (H, W, 3)
    """
    print(f"Rendering {self.width}x{self.height} with photon field...")
    print(f"  Samples per pixel: {self.samples_per_pixel}")

    # Accumulate samples
    image = Tensor.zeros(self.height, self.width, 3)

    for sample_idx in range(self.samples_per_pixel):
      if sample_idx % 4 == 0:
        print(f"  Sample {sample_idx + 1}/{self.samples_per_pixel}")

      # Render one sample
      sample = self._render_sample(sample_idx)
      image = image + sample

      # Realize periodically
      if sample_idx % 4 == 3:
        image = image.realize()

      del sample

    # Average and gamma correct
    image = image / float(self.samples_per_pixel)
    image = image.clip(0, 5)  # Higher clamp for bright caustics
    image = image ** (1.0 / 2.2)

    return image.realize()

  def _render_sample(self, sample_idx: int) -> Tensor:
    """
    Render a single sample.

    Args:
      sample_idx: Sample index for random seeding

    Returns:
      RGB colors (H, W, 3)
    """
    H, W = self.height, self.width

    # Generate camera rays
    ray_o, ray_d = self.generate_camera_rays(
      self.width, self.height, self.fov,
      self.camera_pos, sample_idx
    )

    # Trace paths
    radiance = Tensor.zeros(H, W, 3)
    throughput = Tensor.ones(H, W, 3)
    active = Tensor.ones(H, W)

    for depth in range(self.max_depth):
      # Find intersections
      hit_t, hit_idx = self.scene.intersect(ray_o, ray_d)
      hit_mask = (hit_t < 1e10).float() * active

      if hit_mask.sum().numpy() < 0.1:
        break  # No active rays

      active = active * hit_mask
      hit_t_clamped = hit_mask * hit_t
      hit_point = ray_o + ray_d * hit_t_clamped.unsqueeze(2)

      # Process each sphere
      for sphere_idx, sphere in enumerate(self.scene.spheres):
        this_sphere_mask = ((hit_idx == sphere_idx) * hit_mask).unsqueeze(2)

        if this_sphere_mask.sum().numpy() < 0.1:
          continue

        emission = Tensor(list(sphere.emission)).reshape(1, 1, 3)
        color = Tensor(list(sphere.color)).reshape(1, 1, 3)
        normal = self.compute_sphere_normal(hit_point, sphere)

        # Direct emission
        if depth == 0:
          radiance = radiance + emission * throughput * this_sphere_mask

        # Handle materials
        if sphere.material == self.Material.DIFFUSE:
          # Add ambient lighting so we can see the geometry
          ambient = Tensor([0.1, 0.1, 0.1]).reshape(1, 1, 3)
          radiance = radiance + throughput * color * ambient * this_sphere_mask

          # Add photon field contribution (indirect lighting)
          # This is where Gaussian photon fields shine: smooth, continuous
          # radiance estimation, especially good for caustics
          indirect = self.photon_field.query(hit_point, normal, max_photons=100)
          # Amplify photon contribution to make caustics visible
          photon_contribution = indirect * 5.0  # Boost factor for visibility
          radiance = radiance + throughput * color * photon_contribution * this_sphere_mask

          # Direct lighting (simplified - no NEE for brevity)
          # In production, combine with next event estimation

          # Continue path with diffuse bounce
          # (For caustics demo, we primarily rely on photon field)
          # Terminate to keep it simple
          active = active * (1 - this_sphere_mask.squeeze(2))

        elif sphere.material == self.Material.SPECULAR:
          # Perfect reflection
          reflect_d = self.reflect_ray(ray_d, normal)
          ray_d = this_sphere_mask.where(reflect_d, ray_d)
          throughput = throughput * this_sphere_mask.where(color, Tensor.ones(1, 1, 3))

          # Update ray origin
          new_ray_o = hit_point + normal * 0.001
          ray_o = this_sphere_mask.where(new_ray_o, ray_o)

        elif sphere.material == self.Material.REFRACTIVE:
          # Glass - simplified (just reflect)
          reflect_d = self.reflect_ray(ray_d, normal)
          ray_d = this_sphere_mask.where(reflect_d, ray_d)
          throughput = throughput * this_sphere_mask.where(color, Tensor.ones(1, 1, 3))

          new_ray_o = hit_point + normal * 0.001
          ray_o = this_sphere_mask.where(new_ray_o, ray_o)

      # Realize to avoid huge graphs
      ray_o = ray_o.realize()
      ray_d = ray_d.realize()
      throughput = throughput.realize()
      radiance = radiance.realize()

    return radiance


def create_caustics_scene(width: int = 256, height: int = 256,
                          num_photons: int = 10000,
                          samples_per_pixel: int = 16) -> PhotonFieldRenderer:
  """
  Create a scene showcasing caustics via Gaussian photon fields.

  This scene demonstrates how photon fields excel at rendering caustics
  (focused light patterns from specular/refractive objects).

  Args:
    width: Image width
    height: Image height
    num_photons: Photons for field building
    samples_per_pixel: Samples for final gather

  Returns:
    PhotonFieldRenderer with caustics scene
  """
  from gtinygrad.raytrace import Material

  renderer = PhotonFieldRenderer(
    width, height,
    num_photons=num_photons,
    photon_radius=0.15,  # Medium radius for visible but defined photons
    samples_per_pixel=samples_per_pixel,
    max_depth=4  # Need extra depth for glass entry/exit
  )

  # Simpler scene focused on caustics
  # Floor (bright white diffuse - will show caustics clearly)
  renderer.add_sphere(1e5, (0, -1e5-0.5, 0), (0, 0, 0), (0.9, 0.9, 0.9), Material.DIFFUSE)

  # Back wall (white)
  renderer.add_sphere(1e5, (0, 0, -1e5-3), (0, 0, 0), (0.8, 0.8, 0.8), Material.DIFFUSE)

  # Glass sphere (creates caustics) - positioned to focus light on floor
  renderer.add_sphere(0.6, (0, 0.1, -0.5), (0, 0, 0), (0.999, 0.999, 0.999), Material.REFRACTIVE)

  # Very bright point light directly above glass sphere
  # This will create focused caustics on the floor below
  renderer.add_sphere(0.4, (0, 1.5, -0.5), (150, 150, 150), (0, 0, 0), Material.DIFFUSE)

  # Camera looking down at floor to see caustics
  renderer.camera_pos = (0, 1.2, 1.5)
  renderer.fov = 50.0

  return renderer
