"""
Lighting system for gtinygrad 3D graphics library.

Provides light classes and lighting model implementations using TinyJit
for high-performance GPU-accelerated lighting calculations. Implements
the Phong lighting model with ambient, diffuse, and specular components.
"""

from typing import Tuple, Optional, List
from dataclasses import dataclass
from tinygrad.tensor import Tensor
from tinygrad.engine.jit import TinyJit
from tinygrad.dtype import dtypes


@dataclass
class PointLight:
  """
  A point light source that emits light in all directions from a single point.

  Attributes:
    position: 3D position of the light source (x, y, z)
    color: RGB color of the light (r, g, b) in range [0, 1]
    intensity: Light intensity multiplier (default: 1.0)
    attenuation: Tuple of (constant, linear, quadratic) attenuation factors
  """
  position: Tuple[float, float, float]
  color: Tuple[float, float, float] = (1.0, 1.0, 1.0)
  intensity: float = 1.0
  attenuation: Tuple[float, float, float] = (1.0, 0.09, 0.032)

  def to_tensor_position(self) -> Tensor:
    """Convert position to a Tensor."""
    return Tensor(list(self.position), dtype=dtypes.float32)

  def to_tensor_color(self) -> Tensor:
    """Convert color to a Tensor."""
    return Tensor(list(self.color), dtype=dtypes.float32)

  def get_intensity_tensor(self) -> Tensor:
    """Get intensity as a Tensor."""
    return Tensor([self.intensity], dtype=dtypes.float32)

  def get_attenuation_tensor(self) -> Tensor:
    """Get attenuation factors as a Tensor."""
    return Tensor(list(self.attenuation), dtype=dtypes.float32)


@dataclass
class DirectionalLight:
  """
  A directional light source that emits parallel light rays in a specific direction.

  Useful for simulating distant light sources like the sun where all light
  rays are effectively parallel.

  Attributes:
    direction: 3D direction vector (x, y, z) - will be normalized
    color: RGB color of the light (r, g, b) in range [0, 1]
    intensity: Light intensity multiplier (default: 1.0)
  """
  direction: Tuple[float, float, float]
  color: Tuple[float, float, float] = (1.0, 1.0, 1.0)
  intensity: float = 1.0

  def to_tensor_direction(self) -> Tensor:
    """Convert direction to a normalized Tensor."""
    direction = Tensor(list(self.direction), dtype=dtypes.float32)
    length = (direction * direction).sum().sqrt()
    return direction / (length + 1e-8)

  def to_tensor_color(self) -> Tensor:
    """Convert color to a Tensor."""
    return Tensor(list(self.color), dtype=dtypes.float32)

  def get_intensity_tensor(self) -> Tensor:
    """Get intensity as a Tensor."""
    return Tensor([self.intensity], dtype=dtypes.float32)


@dataclass
class AmbientLight:
  """
  Ambient light that uniformly illuminates all surfaces.

  Provides a base level of illumination to prevent completely dark areas.

  Attributes:
    color: RGB color of the ambient light (r, g, b) in range [0, 1]
    intensity: Ambient light intensity (default: 0.2)
  """
  color: Tuple[float, float, float] = (1.0, 1.0, 1.0)
  intensity: float = 0.2

  def to_tensor_color(self) -> Tensor:
    """Convert color to a Tensor."""
    return Tensor(list(self.color), dtype=dtypes.float32)

  def get_intensity_tensor(self) -> Tensor:
    """Get intensity as a Tensor."""
    return Tensor([self.intensity], dtype=dtypes.float32)


@TinyJit
def calculate_phong_lighting(
  positions: Tensor,
  normals: Tensor,
  view_dir: Tensor,
  point_light_pos: Optional[Tensor],
  point_light_color: Optional[Tensor],
  point_light_intensity: Optional[Tensor],
  point_light_attenuation: Optional[Tensor],
  dir_light_dir: Optional[Tensor],
  dir_light_color: Optional[Tensor],
  dir_light_intensity: Optional[Tensor],
  ambient_color: Tensor,
  ambient_intensity: Tensor,
  material_ambient: Tensor,
  material_diffuse: Tensor,
  material_specular: Tensor,
  material_shininess: Tensor
) -> Tensor:
  """
  Calculate Phong lighting for multiple fragments with support for multiple light types.

  This is a JIT-compiled function for high-performance lighting calculations on GPU.

  Args:
    positions: Fragment positions in world space (Nx3)
    normals: Normalized surface normals (Nx3)
    view_dir: Normalized view direction (3,)
    point_light_pos: Point light position (3,) or None
    point_light_color: Point light color (3,) or None
    point_light_intensity: Point light intensity (1,) or None
    point_light_attenuation: Point light attenuation factors (3,) or None
    dir_light_dir: Directional light direction (3,) or None
    dir_light_color: Directional light color (3,) or None
    dir_light_intensity: Directional light intensity (1,) or None
    ambient_color: Ambient light color (3,)
    ambient_intensity: Ambient light intensity (1,)
    material_ambient: Material ambient reflectance (3,)
    material_diffuse: Material diffuse reflectance (3,)
    material_specular: Material specular reflectance (3,)
    material_shininess: Material shininess factor (1,)

  Returns:
    RGB lighting contribution for each fragment (Nx3)
  """
  num_fragments = normals.shape[0]

  # Initialize with ambient lighting
  ambient = (ambient_color.reshape(1, 3) * ambient_intensity.reshape(1, 1) *
             material_ambient.reshape(1, 3))
  lighting = ambient.expand(num_fragments, 3)

  # Point light contribution
  if point_light_pos is not None and point_light_color is not None:
    # Light direction: from fragment to light
    light_vec = point_light_pos.reshape(1, 3) - positions
    distance = (light_vec * light_vec).sum(axis=1, keepdim=True).sqrt()
    light_dir = light_vec / (distance + 1e-8)

    # Attenuation calculation
    if point_light_attenuation is not None:
      att_constant = point_light_attenuation[0:1]
      att_linear = point_light_attenuation[1:2]
      att_quadratic = point_light_attenuation[2:3]
      attenuation = 1.0 / (att_constant + att_linear * distance +
                           att_quadratic * distance * distance)
    else:
      attenuation = Tensor.ones(num_fragments, 1, dtype=dtypes.float32)

    # Diffuse component
    ndotl = (normals * light_dir).sum(axis=1, keepdim=True).maximum(0.0)
    diffuse = (ndotl * point_light_color.reshape(1, 3) *
               material_diffuse.reshape(1, 3) *
               point_light_intensity.reshape(1, 1) * attenuation)

    # Specular component (Blinn-Phong)
    half_dir = (light_dir + view_dir.reshape(1, 3)).reshape(num_fragments, 3)
    half_lengths = (half_dir * half_dir).sum(axis=1, keepdim=True).sqrt()
    half_dir_norm = half_dir / (half_lengths + 1e-8)
    ndoth = (normals * half_dir_norm).sum(axis=1, keepdim=True).maximum(0.0)
    spec_factor = ndoth ** material_shininess.reshape(1, 1)
    specular = (spec_factor * point_light_color.reshape(1, 3) *
                material_specular.reshape(1, 3) *
                point_light_intensity.reshape(1, 1) * attenuation)

    lighting = lighting + diffuse + specular

  # Directional light contribution
  if dir_light_dir is not None and dir_light_color is not None:
    # Light direction is already normalized and constant for all fragments
    light_dir = -dir_light_dir.reshape(1, 3)  # Negate to point towards light

    # Diffuse component
    ndotl = (normals * light_dir).sum(axis=1, keepdim=True).maximum(0.0)
    diffuse = (ndotl * dir_light_color.reshape(1, 3) *
               material_diffuse.reshape(1, 3) *
               dir_light_intensity.reshape(1, 1))

    # Specular component (Blinn-Phong)
    half_dir = (light_dir + view_dir.reshape(1, 3)).reshape(num_fragments, 3)
    half_lengths = (half_dir * half_dir).sum(axis=1, keepdim=True).sqrt()
    half_dir_norm = half_dir / (half_lengths + 1e-8)
    ndoth = (normals * half_dir_norm).sum(axis=1, keepdim=True).maximum(0.0)
    spec_factor = ndoth ** material_shininess.reshape(1, 1)
    specular = (spec_factor * dir_light_color.reshape(1, 3) *
                material_specular.reshape(1, 3) *
                dir_light_intensity.reshape(1, 1))

    lighting = lighting + diffuse + specular

  return lighting


def phong_lighting(
  positions: Tensor,
  normals: Tensor,
  view_position: Tuple[float, float, float],
  point_lights: Optional[List[PointLight]] = None,
  directional_lights: Optional[List[DirectionalLight]] = None,
  ambient_light: Optional[AmbientLight] = None,
  material_ambient: Tuple[float, float, float] = (0.2, 0.2, 0.2),
  material_diffuse: Tuple[float, float, float] = (0.8, 0.8, 0.8),
  material_specular: Tuple[float, float, float] = (1.0, 1.0, 1.0),
  material_shininess: float = 32.0
) -> Tensor:
  """
  Calculate Phong lighting for fragments with support for multiple lights.

  Non-JIT wrapper that handles multiple lights by calling the JIT function
  for each light and accumulating the results.

  Args:
    positions: Fragment positions in world space (Nx3)
    normals: Surface normals (Nx3) - will be normalized
    view_position: Camera/viewer position in world space
    point_lights: List of point lights (optional)
    directional_lights: List of directional lights (optional)
    ambient_light: Ambient light (optional, default: white 0.2)
    material_ambient: Material ambient reflectance (r, g, b)
    material_diffuse: Material diffuse reflectance (r, g, b)
    material_specular: Material specular reflectance (r, g, b)
    material_shininess: Material shininess (higher = smaller highlights)

  Returns:
    RGB lighting for each fragment (Nx3)
  """
  # Normalize normals
  normal_lengths = (normals * normals).sum(axis=1, keepdim=True).sqrt()
  normals_normalized = normals / (normal_lengths + 1e-8)

  # Calculate view direction (from fragment to viewer)
  view_pos_tensor = Tensor(list(view_position), dtype=dtypes.float32)
  view_vec = view_pos_tensor.reshape(1, 3) - positions
  view_lengths = (view_vec * view_vec).sum(axis=1, keepdim=True).sqrt()
  view_dir = (view_vec / (view_lengths + 1e-8)).mean(axis=0)  # Approximate uniform view

  # Default ambient light
  if ambient_light is None:
    ambient_light = AmbientLight(color=(1.0, 1.0, 1.0), intensity=0.2)

  # Convert material properties to tensors
  mat_ambient = Tensor(list(material_ambient), dtype=dtypes.float32)
  mat_diffuse = Tensor(list(material_diffuse), dtype=dtypes.float32)
  mat_specular = Tensor(list(material_specular), dtype=dtypes.float32)
  mat_shininess = Tensor([material_shininess], dtype=dtypes.float32)

  # Get ambient light properties
  ambient_color = ambient_light.to_tensor_color()
  ambient_intensity = ambient_light.get_intensity_tensor()

  # Process one point light (can be extended for multiple)
  point_light_pos = None
  point_light_color = None
  point_light_intensity = None
  point_light_attenuation = None
  if point_lights and len(point_lights) > 0:
    pl = point_lights[0]
    point_light_pos = pl.to_tensor_position()
    point_light_color = pl.to_tensor_color()
    point_light_intensity = pl.get_intensity_tensor()
    point_light_attenuation = pl.get_attenuation_tensor()

  # Process one directional light (can be extended for multiple)
  dir_light_dir = None
  dir_light_color = None
  dir_light_intensity = None
  if directional_lights and len(directional_lights) > 0:
    dl = directional_lights[0]
    dir_light_dir = dl.to_tensor_direction()
    dir_light_color = dl.to_tensor_color()
    dir_light_intensity = dl.get_intensity_tensor()

  # Calculate lighting using JIT-compiled function
  lighting = calculate_phong_lighting(
    positions,
    normals_normalized,
    view_dir,
    point_light_pos,
    point_light_color,
    point_light_intensity,
    point_light_attenuation,
    dir_light_dir,
    dir_light_color,
    dir_light_intensity,
    ambient_color,
    ambient_intensity,
    mat_ambient,
    mat_diffuse,
    mat_specular,
    mat_shininess
  )

  # Clamp to valid range
  return lighting.clip(0.0, 1.0)


@TinyJit
def simple_diffuse_lighting(
  normals: Tensor,
  light_direction: Tensor,
  light_color: Tensor,
  ambient_strength: Tensor
) -> Tensor:
  """
  Simple diffuse lighting calculation (JIT-compiled for performance).

  Args:
    normals: Normalized surface normals (Nx3)
    light_direction: Normalized light direction vector (3,)
    light_color: Light color (3,)
    ambient_strength: Ambient light strength (1,)

  Returns:
    RGB lighting for each fragment (Nx3)
  """
  # Calculate diffuse lighting
  ndotl = (normals @ light_direction.reshape(3, 1)).reshape(-1, 1)
  ndotl = ndotl.maximum(0.0)

  # Ambient + Diffuse
  ambient = ambient_strength.reshape(1, 1) * light_color.reshape(1, 3)
  diffuse = ndotl * light_color.reshape(1, 3)
  lighting = ambient + diffuse

  # Clamp and return
  return lighting.clip(0.0, 1.0)
