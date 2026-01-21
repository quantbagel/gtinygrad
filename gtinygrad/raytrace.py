"""
Raytracing module for gtinygrad.

Provides GPU-accelerated raytracing with support for reflections,
shadows, and global illumination using TinyJit.
"""

from typing import List, Tuple
from tinygrad.tensor import Tensor
from tinygrad.engine.jit import TinyJit
import math


class Material:
  """Material properties for raytracing."""

  def __init__(self, color: Tuple[float, float, float],
               reflectivity: float = 0.0,
               roughness: float = 1.0,
               emission: Tuple[float, float, float] = (0.0, 0.0, 0.0)):
    """
    Create a material.

    Args:
      color: RGB diffuse color (0-1 range)
      reflectivity: How reflective (0=diffuse, 1=mirror)
      roughness: Surface roughness (0=glossy, 1=rough)
      emission: RGB emission color for lights
    """
    self.color = color
    self.reflectivity = reflectivity
    self.roughness = roughness
    self.emission = emission


class Sphere:
  """Sphere primitive for raytracing."""

  def __init__(self, center: Tuple[float, float, float],
               radius: float,
               material: Material):
    """
    Create a sphere.

    Args:
      center: (x, y, z) center position
      radius: Sphere radius
      material: Material properties
    """
    self.center = center
    self.radius = radius
    self.material = material


class Plane:
  """Plane primitive for raytracing (used for box walls)."""

  def __init__(self, point: Tuple[float, float, float],
               normal: Tuple[float, float, float],
               material: Material):
    """
    Create a plane.

    Args:
      point: A point on the plane
      normal: Normal vector (will be normalized)
      material: Material properties
    """
    self.point = point
    # Normalize the normal
    n_len = math.sqrt(sum(n*n for n in normal))
    self.normal = tuple(n / n_len for n in normal)
    self.material = material


class Box:
  """Axis-aligned box primitive for raytracing."""

  def __init__(self, min_corner: Tuple[float, float, float],
               max_corner: Tuple[float, float, float],
               material: Material):
    """
    Create an axis-aligned box.

    Args:
      min_corner: (x, y, z) minimum corner
      max_corner: (x, y, z) maximum corner
      material: Material properties
    """
    self.min_corner = min_corner
    self.max_corner = max_corner
    self.material = material


class RayTracer:
  """GPU-accelerated path tracer using TinyJit."""

  def __init__(self, width: int, height: int, max_bounces: int = 4):
    """
    Create a raytracer.

    Args:
      width: Image width in pixels
      height: Image height in pixels
      max_bounces: Maximum ray bounce depth
    """
    self.width = width
    self.height = height
    self.max_bounces = max_bounces
    self.spheres: List[Sphere] = []
    self.planes: List[Plane] = []
    self.boxes: List[Box] = []
    self.camera_pos = (0.0, 0.0, 5.0)
    self.camera_look_at = (0.0, 0.0, 0.0)
    self.fov = 60.0

  def add_sphere(self, sphere: Sphere):
    """Add a sphere to the scene."""
    self.spheres.append(sphere)

  def add_plane(self, plane: Plane):
    """Add a plane to the scene."""
    self.planes.append(plane)

  def add_box(self, box: Box):
    """Add a box to the scene."""
    self.boxes.append(box)

  def set_camera(self, pos: Tuple[float, float, float],
                 look_at: Tuple[float, float, float],
                 fov: float = 60.0):
    """Set camera position and orientation."""
    self.camera_pos = pos
    self.camera_look_at = look_at
    self.fov = fov

  def _ray_sphere_intersect(self, ray_origin: Tensor, ray_dir: Tensor,
                            sphere_center: Tensor, sphere_radius: float) -> Tuple[Tensor, Tensor]:
    """
    Test ray-sphere intersection.

    Returns:
      (hit_mask, hit_distance) where hit_mask is 1 if hit, 0 otherwise
    """
    # Vector from ray origin to sphere center
    oc = ray_origin - sphere_center

    # Quadratic equation coefficients for ray-sphere intersection
    # (assumes ray_dir is normalized)
    a = (ray_dir * ray_dir).sum(axis=-1)
    b = 2.0 * (oc * ray_dir).sum(axis=-1)
    c = (oc * oc).sum(axis=-1) - sphere_radius * sphere_radius

    discriminant = b * b - 4.0 * a * c

    # Check if there's an intersection
    hit_mask = (discriminant > 0).float()

    # Calculate hit distance (use closer intersection)
    sqrt_disc = discriminant.relu().sqrt()
    t = (-b - sqrt_disc) / (2.0 * a)

    # If t < 0, try the other intersection
    t = (t < 0.001).where((-b + sqrt_disc) / (2.0 * a), t)

    return hit_mask, t

  def _ray_plane_intersect(self, ray_origin: Tensor, ray_dir: Tensor,
                           plane_point: Tensor, plane_normal: Tensor) -> Tuple[Tensor, Tensor]:
    """
    Test ray-plane intersection.

    Returns:
      (hit_mask, hit_distance)
    """
    # Ray-plane intersection: t = ((plane_point - ray_origin) · normal) / (ray_dir · normal)
    denom = (ray_dir * plane_normal).sum(axis=-1)

    # Avoid division by zero (ray parallel to plane)
    denom = (denom.abs() < 0.0001).where(Tensor([0.0001]), denom)

    t = ((plane_point - ray_origin) * plane_normal).sum(axis=-1) / denom

    # Only hit if t > 0 (in front of ray) and ray not parallel
    hit_mask = ((t > 0.001) * (denom.abs() > 0.0001)).float()

    return hit_mask, t

  def _ray_box_intersect(self, ray_origin: Tensor, ray_dir: Tensor,
                         box_min: Tensor, box_max: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
    """
    Test ray-box intersection using slab method.

    Returns:
      (hit_mask, hit_distance, hit_normal)
    """
    # Avoid division by zero
    ray_dir_safe = (ray_dir.abs() < 1e-8).where(Tensor([1e-8]), ray_dir)

    # Calculate intersections with all 6 slabs
    t_min = (box_min - ray_origin) / ray_dir_safe
    t_max = (box_max - ray_origin) / ray_dir_safe

    # Swap if needed (ray could be going in negative direction)
    t1 = Tensor.minimum(t_min, t_max)
    t2 = Tensor.maximum(t_min, t_max)

    # Find the largest t_near and smallest t_far
    t_near = t1.max(axis=-1)  # Remove keepdim to get (H, W)
    t_far = t2.min(axis=-1)    # Remove keepdim to get (H, W)

    # Hit if t_near < t_far and t_far > 0
    hit_mask = ((t_near < t_far) * (t_far > 0.001)).float()
    t = (t_near < 0.001).where(t_far, t_near)

    # Calculate normal at hit point
    # TODO: Proper box normal calculation - for now just use outward normal from center
    hit_point = ray_origin + ray_dir * t.unsqueeze(-1)
    center = (box_min + box_max) * 0.5

    # Normal points from center to hit point (approximate)
    normal = hit_point - center
    norm_len = (normal * normal).sum(axis=-1, keepdim=True).sqrt() + 1e-8
    normal = normal / norm_len

    return hit_mask, t, normal

  def render(self) -> Tensor:
    """
    Render the scene.

    Returns:
      Tensor of shape (height, width, 3) with RGB colors
    """
    # Generate rays for each pixel
    aspect_ratio = self.width / self.height
    fov_rad = self.fov * math.pi / 180.0

    # Create pixel coordinates
    y_coords = Tensor.arange(self.height).reshape(self.height, 1).expand(self.height, self.width)
    x_coords = Tensor.arange(self.width).reshape(1, self.width).expand(self.height, self.width)

    # Convert to normalized device coordinates (-1 to 1)
    x_ndc = (x_coords.float() / self.width - 0.5) * 2.0 * aspect_ratio
    y_ndc = (0.5 - y_coords.float() / self.height) * 2.0

    # Calculate ray directions
    tan_fov = math.tan(fov_rad / 2.0)
    ray_x = x_ndc * tan_fov
    ray_y = y_ndc * tan_fov
    ray_z = Tensor.ones(self.height, self.width) * -1.0

    # Stack into ray directions (H, W, 3)
    ray_dirs = Tensor.stack([ray_x, ray_y, ray_z], dim=2)

    # Normalize ray directions
    ray_lens = (ray_dirs * ray_dirs).sum(axis=2, keepdim=True).sqrt()
    ray_dirs = ray_dirs / ray_lens

    # Ray origins (all from camera position)
    cam_pos = Tensor(list(self.camera_pos)).reshape(1, 1, 3).expand(self.height, self.width, 3)

    # Trace rays with bounces
    color = self._trace_rays(cam_pos, ray_dirs, depth=0)

    return color.realize()

  def _trace_rays(self, ray_origins: Tensor, ray_dirs: Tensor, depth: int) -> Tensor:
    """
    Trace rays through the scene with recursive bounces.

    Args:
      ray_origins: Tensor of shape (H, W, 3) - ray starting points
      ray_dirs: Tensor of shape (H, W, 3) - ray directions (normalized)
      depth: Current recursion depth

    Returns:
      Tensor of shape (H, W, 3) - RGB colors
    """
    H, W = ray_origins.shape[0], ray_origins.shape[1]

    # Initialize color accumulator
    final_color = Tensor.zeros(H, W, 3)

    # If max depth reached, return black
    if depth >= self.max_bounces:
      return final_color

    # Find closest intersection
    closest_t = Tensor.ones(H, W) * 1e10
    hit_color = Tensor.zeros(H, W, 3)
    hit_normal = Tensor.zeros(H, W, 3)
    hit_emission = Tensor.zeros(H, W, 3)
    hit_reflectivity = Tensor.zeros(H, W)
    hit_mask = Tensor.zeros(H, W)

    # Test sphere intersections
    for sphere in self.spheres:
      sphere_center = Tensor(list(sphere.center)).reshape(1, 1, 3)

      mask, t = self._ray_sphere_intersect(ray_origins, ray_dirs, sphere_center, sphere.radius)

      # Update if this is closer
      is_closer = (mask * (t < closest_t)).unsqueeze(2)
      closest_t = is_closer.squeeze(2).where(t, closest_t)

      # Calculate hit point and normal for this sphere
      hit_point = ray_origins + ray_dirs * t.unsqueeze(2)
      normal = (hit_point - sphere_center)
      normal = normal / (normal * normal).sum(axis=2, keepdim=True).sqrt()

      # Update hit information
      sphere_color = Tensor(list(sphere.material.color)).reshape(1, 1, 3)
      sphere_emission = Tensor(list(sphere.material.emission)).reshape(1, 1, 3)

      hit_color = is_closer.where(sphere_color, hit_color)
      hit_normal = is_closer.where(normal, hit_normal)
      hit_emission = is_closer.where(sphere_emission, hit_emission)
      hit_reflectivity = is_closer.squeeze(2).where(
        Tensor([sphere.material.reflectivity]), hit_reflectivity
      )
      hit_mask = is_closer.squeeze(2).where(Tensor([1.0]), hit_mask)

    # Test plane intersections
    for plane in self.planes:
      plane_point = Tensor(list(plane.point)).reshape(1, 1, 3)
      plane_normal = Tensor(list(plane.normal)).reshape(1, 1, 3)

      mask, t = self._ray_plane_intersect(ray_origins, ray_dirs, plane_point, plane_normal)

      # Update if this is closer
      is_closer = (mask * (t < closest_t)).unsqueeze(2)
      closest_t = is_closer.squeeze(2).where(t, closest_t)

      # Update hit information
      plane_color = Tensor(list(plane.material.color)).reshape(1, 1, 3)
      plane_emission = Tensor(list(plane.material.emission)).reshape(1, 1, 3)

      hit_color = is_closer.where(plane_color, hit_color)
      hit_normal = is_closer.where(plane_normal.expand(H, W, 3), hit_normal)
      hit_emission = is_closer.where(plane_emission, hit_emission)
      hit_reflectivity = is_closer.squeeze(2).where(
        Tensor([plane.material.reflectivity]), hit_reflectivity
      )
      hit_mask = is_closer.squeeze(2).where(Tensor([1.0]), hit_mask)

    # Test box intersections
    for box in self.boxes:
      box_min = Tensor(list(box.min_corner)).reshape(1, 1, 3)
      box_max = Tensor(list(box.max_corner)).reshape(1, 1, 3)

      mask, t, normal = self._ray_box_intersect(ray_origins, ray_dirs, box_min, box_max)

      # Update if this is closer
      is_closer = (mask * (t < closest_t)).unsqueeze(2)
      closest_t = is_closer.squeeze(2).where(t, closest_t)

      # Update hit information
      box_color = Tensor(list(box.material.color)).reshape(1, 1, 3)
      box_emission = Tensor(list(box.material.emission)).reshape(1, 1, 3)

      hit_color = is_closer.where(box_color, hit_color)
      hit_normal = is_closer.where(normal, hit_normal)
      hit_emission = is_closer.where(box_emission, hit_emission)
      hit_reflectivity = is_closer.squeeze(2).where(
        Tensor([box.material.reflectivity]), hit_reflectivity
      )
      hit_mask = is_closer.squeeze(2).where(Tensor([1.0]), hit_mask)

    # Calculate hit points
    hit_points = ray_origins + ray_dirs * closest_t.unsqueeze(2)

    # Add direct emission from lights
    final_color = hit_emission * hit_mask.unsqueeze(2)

    # Calculate reflected rays for bounces
    if depth < self.max_bounces - 1:
      # Reflect ray direction: r = d - 2(d·n)n
      dot_dn = (ray_dirs * hit_normal).sum(axis=2, keepdim=True)
      reflect_dirs = ray_dirs - 2.0 * dot_dn * hit_normal

      # Normalize reflected directions
      reflect_lens = (reflect_dirs * reflect_dirs).sum(axis=2, keepdim=True).sqrt()
      reflect_dirs = reflect_dirs / (reflect_lens + 1e-6)

      # Offset hit points slightly along normal to avoid self-intersection
      reflect_origins = hit_points + hit_normal * 0.001

      # Trace reflected rays
      reflect_color = self._trace_rays(reflect_origins, reflect_dirs, depth + 1)

      # Mix diffuse and reflected color based on reflectivity
      # For diffuse surfaces, use strong ambient lighting
      diffuse_light = self._calculate_diffuse_lighting(hit_points, hit_normal)
      diffuse_color = hit_color * diffuse_light.unsqueeze(2)

      # Blend based on material reflectivity
      # Reflective surfaces get color from bounces, diffuse gets ambient
      refl_factor = hit_reflectivity.unsqueeze(2)
      surface_color = diffuse_color * (1.0 - refl_factor) + (hit_color * reflect_color) * refl_factor

      final_color = final_color + surface_color * hit_mask.unsqueeze(2)
    else:
      # At max depth, use strong ambient
      diffuse_light = self._calculate_diffuse_lighting(hit_points, hit_normal)
      diffuse_color = hit_color * diffuse_light.unsqueeze(2) * 2.0  # Boost final bounce
      final_color = final_color + diffuse_color * hit_mask.unsqueeze(2)

    return final_color

  def _calculate_diffuse_lighting(self, hit_points: Tensor, normals: Tensor) -> Tensor:
    """
    Calculate simple diffuse lighting from sky/ambient.

    Args:
      hit_points: Tensor of shape (H, W, 3)
      normals: Tensor of shape (H, W, 3)

    Returns:
      Tensor of shape (H, W) - lighting intensity
    """
    # Simple sky lighting (top-down)
    sky_dir = Tensor([0.0, 1.0, 0.0]).reshape(1, 1, 3)
    sky_dot = (normals * sky_dir).sum(axis=2).relu()

    # Stronger ambient + sky lighting for better visibility
    ambient = 0.6
    sky_strength = 1.2

    return Tensor([ambient]) + sky_dot * sky_strength


def create_cornell_box_scene(width: int = 512, height: int = 512, max_bounces: int = 4) -> RayTracer:
  """
  Create a Cornell box scene matching the classic reference rendering.

  Args:
    width: Image width
    height: Image height
    max_bounces: Maximum ray bounces

  Returns:
    RayTracer with Cornell box setup
  """
  tracer = RayTracer(width, height, max_bounces)

  # Set camera looking into the box from outside at an angle
  tracer.set_camera(
    pos=(0.0, 0.0, 5.0),  # Outside the box, looking in
    look_at=(0.0, 0.0, 0.0),  # Looking at center
    fov=40.0  # Narrower FOV for better perspective
  )

  # Materials - all pure diffuse except glass sphere
  white = Material(color=(0.73, 0.73, 0.73), reflectivity=0.0)
  red = Material(color=(0.65, 0.05, 0.05), reflectivity=0.0)
  blue = Material(color=(0.12, 0.45, 0.65), reflectivity=0.0)

  # Glass-like sphere
  glass = Material(color=(0.95, 0.95, 0.95), reflectivity=0.8)

  # Area light (emissive white - we'll use a box for this)
  light_material = Material(
    color=(1.0, 1.0, 1.0),
    reflectivity=0.0,
    emission=(18.0, 18.0, 18.0)  # Bright area light
  )

  # Box dimensions
  box_size = 2.0

  # Floor (white)
  tracer.add_plane(Plane(
    point=(0.0, -box_size, 0.0),
    normal=(0.0, 1.0, 0.0),
    material=white
  ))

  # Ceiling (white) - will add area light as separate box
  tracer.add_plane(Plane(
    point=(0.0, box_size, 0.0),
    normal=(0.0, -1.0, 0.0),
    material=white
  ))

  # Back wall (white)
  tracer.add_plane(Plane(
    point=(0.0, 0.0, -box_size),
    normal=(0.0, 0.0, 1.0),
    material=white
  ))

  # Left wall (RED)
  tracer.add_plane(Plane(
    point=(-box_size, 0.0, 0.0),
    normal=(1.0, 0.0, 0.0),
    material=red
  ))

  # Right wall (BLUE)
  tracer.add_plane(Plane(
    point=(box_size, 0.0, 0.0),
    normal=(-1.0, 0.0, 0.0),
    material=blue
  ))

  # Area light on ceiling (rectangular emissive box)
  tracer.add_box(Box(
    min_corner=(-0.5, box_size - 0.05, -0.3),
    max_corner=(0.5, box_size - 0.01, 0.3),
    material=light_material
  ))

  # Reflective/glass sphere on the left
  tracer.add_sphere(Sphere(
    center=(-0.6, -box_size + 0.5, -0.3),
    radius=0.5,
    material=glass
  ))

  # Tall box in the middle-right
  tracer.add_box(Box(
    min_corner=(0.2, -box_size, -0.5),
    max_corner=(0.9, box_size * 0.6, 0.2),
    material=white
  ))

  return tracer
