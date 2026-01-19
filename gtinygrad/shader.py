"""
Shader pipeline for gtinygrad 3D graphics library.

Provides vertex and fragment shader functions wrapped in TinyJit for
high-performance GPU-accelerated rendering. The shader pipeline transforms
vertices from model space to clip space and computes pixel colors from
interpolated vertex data.
"""

from typing import Tuple, Optional, List
from tinygrad.tensor import Tensor
from tinygrad.engine.jit import TinyJit
from tinygrad.dtype import dtypes

from gtinygrad.lighting import PointLight, DirectionalLight, AmbientLight, phong_lighting


class ShaderPipeline:
  """
  A shader pipeline that coordinates vertex and fragment shader stages.

  The pipeline processes vertices through the vertex shader to transform
  them into clip space, then uses the fragment shader to compute final
  pixel colors from interpolated vertex attributes with lighting.
  """

  def __init__(self, use_jit=False):
    """
    Initialize the shader pipeline.

    Args:
      use_jit: If True, use TinyJit for shader compilation. Note that this requires
               all meshes to have the same vertex count. Set to False for variable-sized meshes.
    """
    self.use_jit = use_jit
    if use_jit:
      self._vertex_shader_jit = TinyJit(self._vertex_shader_impl)
      self._fragment_shader_jit = TinyJit(self._fragment_shader_impl)
      self._fragment_shader_lit_jit = TinyJit(self._fragment_shader_lit_impl)
    else:
      self._vertex_shader_jit = self._vertex_shader_impl
      self._fragment_shader_jit = self._fragment_shader_impl
      self._fragment_shader_lit_jit = self._fragment_shader_lit_impl

  def _vertex_shader_impl(
    self,
    vertices: Tensor,
    mvp_matrix: Tensor
  ) -> Tuple[Tensor, Tensor]:
    """
    Vertex shader implementation: transform vertices from model to clip space.

    Args:
      vertices: Input vertex positions (Nx8 format: [x, y, z, nx, ny, nz, u, v])
      mvp_matrix: 4x4 Model-View-Projection transformation matrix

    Returns:
      Tuple of (clip_space_positions, vertex_attributes)
        - clip_space_positions: Transformed positions in clip space (Nx4)
        - vertex_attributes: Pass-through attributes for interpolation (Nx5: normal + texcoord)
    """
    # Extract position (first 3 components)
    positions = vertices[:, :3]

    # Extract attributes (normals and texcoords)
    normals = vertices[:, 3:6]
    texcoords = vertices[:, 6:8]

    # Add homogeneous coordinate (w=1) to positions
    num_verts = positions.shape[0]
    ones = Tensor.ones(num_verts, 1, dtype=positions.dtype)
    positions_homogeneous = Tensor.cat(positions, ones, dim=1)

    # Transform positions to clip space: MVP * vertex
    # Note: vertices are in rows, so we need to transpose for proper multiplication
    clip_space_positions = (mvp_matrix @ positions_homogeneous.T).T

    # Combine attributes for passing to fragment shader
    vertex_attributes = Tensor.cat(normals, texcoords, dim=1)

    return clip_space_positions, vertex_attributes

  def _fragment_shader_impl(
    self,
    interpolated_attributes: Tensor,
    light_direction: Optional[Tensor] = None
  ) -> Tensor:
    """
    Fragment shader implementation: compute pixel colors from interpolated data.

    Args:
      interpolated_attributes: Interpolated vertex attributes (Nx5: normal + texcoord)
      light_direction: Optional directional light direction (3D vector)

    Returns:
      RGBA color for each fragment (Nx4)
    """
    # Extract interpolated normals and texcoords
    normals = interpolated_attributes[:, :3]
    texcoords = interpolated_attributes[:, 3:5]

    # Normalize the normals (they may have been unnormalized during interpolation)
    normal_lengths = (normals * normals).sum(axis=1, keepdim=True).sqrt()
    normals_normalized = normals / (normal_lengths + 1e-8)

    # Simple diffuse lighting calculation
    if light_direction is None:
      # Default light direction (from above and front)
      light_dir = Tensor([0.0, -0.707, 0.707], dtype=dtypes.float32)
    else:
      light_dir = light_direction

    # Compute dot product for diffuse lighting (NdotL)
    # Note: light_dir should point FROM the surface TO the light
    ndotl = (normals_normalized @ light_dir.reshape(3, 1)).reshape(-1, 1)
    # Clamp to [0, 1]
    ndotl = ndotl.maximum(0.0)

    # Ambient + Diffuse lighting
    ambient = 0.3
    diffuse_strength = 0.7
    lighting = ambient + diffuse_strength * ndotl

    # Base color (could be from texture in a more advanced implementation)
    # For now, use a simple gradient based on texture coordinates
    base_color_r = texcoords[:, 0:1] * 0.5 + 0.5  # Map [0,1] to [0.5, 1.0]
    base_color_g = texcoords[:, 1:2] * 0.5 + 0.3  # Map [0,1] to [0.3, 0.8]
    base_color_b = Tensor.ones(texcoords.shape[0], 1, dtype=dtypes.float32) * 0.7

    # Apply lighting to base color
    lit_color_r = base_color_r * lighting
    lit_color_g = base_color_g * lighting
    lit_color_b = base_color_b * lighting

    # Alpha channel (fully opaque)
    alpha = Tensor.ones(texcoords.shape[0], 1, dtype=dtypes.float32)

    # Combine channels
    color = Tensor.cat(lit_color_r, lit_color_g, lit_color_b, alpha, dim=1)

    # Clamp colors to [0, 1]
    color = color.clip(0.0, 1.0)

    return color

  def vertex_shader(
    self,
    vertices: Tensor,
    mvp_matrix: Tensor
  ) -> Tuple[Tensor, Tensor]:
    """
    JIT-compiled vertex shader: transform vertices to clip space.

    Args:
      vertices: Input vertex data (Nx8 format)
      mvp_matrix: Model-View-Projection matrix (4x4)

    Returns:
      Tuple of (clip_space_positions, vertex_attributes)
    """
    return self._vertex_shader_jit(vertices, mvp_matrix)

  def _fragment_shader_lit_impl(
    self,
    positions: Tensor,
    interpolated_attributes: Tensor,
    view_position: Tensor,
    point_light_pos: Optional[Tensor],
    point_light_color: Optional[Tensor],
    point_light_intensity: Optional[Tensor],
    point_light_attenuation: Optional[Tensor],
    dir_light_dir: Optional[Tensor],
    dir_light_color: Optional[Tensor],
    dir_light_intensity: Optional[Tensor],
    ambient_color: Tensor,
    ambient_intensity: Tensor,
    base_color: Tensor
  ) -> Tensor:
    """
    Fragment shader with Phong lighting support (JIT-compiled implementation).

    Args:
      positions: Fragment positions in world space (Nx3)
      interpolated_attributes: Interpolated vertex attributes (Nx5: normal + texcoord)
      view_position: Camera position (3,)
      point_light_pos: Point light position (3,) or None
      point_light_color: Point light color (3,) or None
      point_light_intensity: Point light intensity (1,) or None
      point_light_attenuation: Point light attenuation (3,) or None
      dir_light_dir: Directional light direction (3,) or None
      dir_light_color: Directional light color (3,) or None
      dir_light_intensity: Directional light intensity (1,) or None
      ambient_color: Ambient light color (3,)
      ambient_intensity: Ambient light intensity (1,)
      base_color: Base material color (3,)

    Returns:
      RGBA colors (Nx4)
    """
    # Extract interpolated normals and texcoords
    normals = interpolated_attributes[:, :3]
    texcoords = interpolated_attributes[:, 3:5]
    num_fragments = normals.shape[0]

    # Normalize the normals
    normal_lengths = (normals * normals).sum(axis=1, keepdim=True).sqrt()
    normals_normalized = normals / (normal_lengths + 1e-8)

    # Material properties
    material_ambient = base_color * 0.3
    material_diffuse = base_color
    material_shininess = 32.0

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

      # Attenuation
      if point_light_attenuation is not None:
        att_constant = point_light_attenuation[0:1]
        att_linear = point_light_attenuation[1:2]
        att_quadratic = point_light_attenuation[2:3]
        attenuation = 1.0 / (att_constant + att_linear * distance +
                             att_quadratic * distance * distance)
      else:
        attenuation = Tensor.ones(num_fragments, 1, dtype=dtypes.float32)

      # Diffuse component
      ndotl = (normals_normalized * light_dir).sum(axis=1, keepdim=True).maximum(0.0)
      diffuse = (ndotl * point_light_color.reshape(1, 3) *
                 material_diffuse.reshape(1, 3) *
                 point_light_intensity.reshape(1, 1) * attenuation)

      # Specular component (Blinn-Phong)
      view_vec = view_position.reshape(1, 3) - positions
      view_vec_norm = view_vec / ((view_vec * view_vec).sum(axis=1, keepdim=True).sqrt() + 1e-8)
      half_dir = (light_dir + view_vec_norm).reshape(num_fragments, 3)
      half_lengths = (half_dir * half_dir).sum(axis=1, keepdim=True).sqrt()
      half_dir_norm = half_dir / (half_lengths + 1e-8)
      ndoth = (normals_normalized * half_dir_norm).sum(axis=1, keepdim=True).maximum(0.0)
      spec_factor = ndoth ** material_shininess
      specular = (spec_factor * point_light_color.reshape(1, 3) *
                  point_light_intensity.reshape(1, 1) * attenuation)

      lighting = lighting + diffuse + specular

    # Directional light contribution
    if dir_light_dir is not None and dir_light_color is not None:
      # Light direction (negated to point towards light)
      light_dir = -dir_light_dir.reshape(1, 3)

      # Diffuse component
      ndotl = (normals_normalized * light_dir).sum(axis=1, keepdim=True).maximum(0.0)
      diffuse = (ndotl * dir_light_color.reshape(1, 3) *
                 material_diffuse.reshape(1, 3) *
                 dir_light_intensity.reshape(1, 1))

      # Specular component
      view_vec = view_position.reshape(1, 3) - positions
      view_vec_norm = view_vec / ((view_vec * view_vec).sum(axis=1, keepdim=True).sqrt() + 1e-8)
      half_dir = (light_dir + view_vec_norm).reshape(num_fragments, 3)
      half_lengths = (half_dir * half_dir).sum(axis=1, keepdim=True).sqrt()
      half_dir_norm = half_dir / (half_lengths + 1e-8)
      ndoth = (normals_normalized * half_dir_norm).sum(axis=1, keepdim=True).maximum(0.0)
      spec_factor = ndoth ** material_shininess
      specular = (spec_factor * dir_light_color.reshape(1, 3) *
                  dir_light_intensity.reshape(1, 1))

      lighting = lighting + diffuse + specular

    # Combine with texture coordinates for color variation
    color_mod = texcoords[:, 0:1] * 0.2 + 0.9  # Subtle variation
    final_color = lighting * color_mod

    # Add alpha channel
    alpha = Tensor.ones(num_fragments, 1, dtype=dtypes.float32)
    color = Tensor.cat(final_color, alpha, dim=1)

    return color.clip(0.0, 1.0)

  def fragment_shader(
    self,
    interpolated_attributes: Tensor,
    light_direction: Optional[Tensor] = None
  ) -> Tensor:
    """
    JIT-compiled fragment shader: compute pixel colors.

    Args:
      interpolated_attributes: Interpolated vertex attributes
      light_direction: Optional light direction vector

    Returns:
      RGBA colors (Nx4)
    """
    return self._fragment_shader_jit(interpolated_attributes, light_direction)

  def fragment_shader_with_lighting(
    self,
    positions: Tensor,
    interpolated_attributes: Tensor,
    view_position: Tuple[float, float, float],
    point_lights: Optional[List[PointLight]] = None,
    directional_lights: Optional[List[DirectionalLight]] = None,
    ambient_light: Optional[AmbientLight] = None,
    base_color: Tuple[float, float, float] = (0.8, 0.8, 0.8)
  ) -> Tensor:
    """
    Fragment shader with full Phong lighting support.

    Args:
      positions: Fragment positions in world space (Nx3)
      interpolated_attributes: Interpolated vertex attributes (Nx5)
      view_position: Camera position (x, y, z)
      point_lights: List of point lights
      directional_lights: List of directional lights
      ambient_light: Ambient light
      base_color: Base material color (r, g, b)

    Returns:
      RGBA colors (Nx4)
    """
    # Default ambient light
    if ambient_light is None:
      ambient_light = AmbientLight(color=(1.0, 1.0, 1.0), intensity=0.2)

    # Convert to tensors
    view_pos = Tensor(list(view_position), dtype=dtypes.float32)
    base_col = Tensor(list(base_color), dtype=dtypes.float32)
    ambient_color = ambient_light.to_tensor_color()
    ambient_intensity = ambient_light.get_intensity_tensor()

    # Process first point light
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

    # Process first directional light
    dir_light_dir = None
    dir_light_color = None
    dir_light_intensity = None
    if directional_lights and len(directional_lights) > 0:
      dl = directional_lights[0]
      dir_light_dir = dl.to_tensor_direction()
      dir_light_color = dl.to_tensor_color()
      dir_light_intensity = dl.get_intensity_tensor()

    # Call JIT-compiled shader
    return self._fragment_shader_lit_jit(
      positions,
      interpolated_attributes,
      view_pos,
      point_light_pos,
      point_light_color,
      point_light_intensity,
      point_light_attenuation,
      dir_light_dir,
      dir_light_color,
      dir_light_intensity,
      ambient_color,
      ambient_intensity,
      base_col
    )


@TinyJit
def vertex_shader(
  vertices: Tensor,
  mvp_matrix: Tensor
) -> Tuple[Tensor, Tensor]:
  """
  Standalone JIT-compiled vertex shader function.

  Transforms vertices from model space to clip space using the MVP matrix.

  Args:
    vertices: Input vertex positions (Nx8 format: [x, y, z, nx, ny, nz, u, v])
    mvp_matrix: 4x4 Model-View-Projection transformation matrix

  Returns:
    Tuple of (clip_space_positions, vertex_attributes)
      - clip_space_positions: Transformed positions in clip space (Nx4)
      - vertex_attributes: Pass-through attributes for interpolation (Nx5)
  """
  # Extract position (first 3 components)
  positions = vertices[:, :3]

  # Extract attributes (normals and texcoords)
  normals = vertices[:, 3:6]
  texcoords = vertices[:, 6:8]

  # Add homogeneous coordinate (w=1) to positions
  num_verts = positions.shape[0]
  ones = Tensor.ones(num_verts, 1, dtype=positions.dtype)
  positions_homogeneous = Tensor.cat(positions, ones, dim=1)

  # Transform positions to clip space
  clip_space_positions = (mvp_matrix @ positions_homogeneous.T).T

  # Combine attributes for fragment shader
  vertex_attributes = Tensor.cat(normals, texcoords, dim=1)

  return clip_space_positions, vertex_attributes


@TinyJit
def fragment_shader(
  interpolated_attributes: Tensor,
  light_direction: Optional[Tensor] = None
) -> Tensor:
  """
  Standalone JIT-compiled fragment shader function.

  Computes pixel colors from interpolated vertex attributes using
  simple diffuse lighting.

  Args:
    interpolated_attributes: Interpolated vertex attributes (Nx5: normal + texcoord)
    light_direction: Optional directional light direction (3D vector)

  Returns:
    RGBA color for each fragment (Nx4)
  """
  # Extract interpolated normals and texcoords
  normals = interpolated_attributes[:, :3]
  texcoords = interpolated_attributes[:, 3:5]

  # Normalize the normals
  normal_lengths = (normals * normals).sum(axis=1, keepdim=True).sqrt()
  normals_normalized = normals / (normal_lengths + 1e-8)

  # Default light direction if not provided
  if light_direction is None:
    light_dir = Tensor([0.0, -0.707, 0.707], dtype=dtypes.float32)
  else:
    light_dir = light_direction

  # Diffuse lighting
  ndotl = (normals_normalized @ light_dir.reshape(3, 1)).reshape(-1, 1)
  ndotl = ndotl.maximum(0.0)

  # Lighting model
  ambient = 0.3
  diffuse_strength = 0.7
  lighting = ambient + diffuse_strength * ndotl

  # Base color from texture coordinates
  base_color_r = texcoords[:, 0:1] * 0.5 + 0.5
  base_color_g = texcoords[:, 1:2] * 0.5 + 0.3
  base_color_b = Tensor.ones(texcoords.shape[0], 1, dtype=dtypes.float32) * 0.7

  # Apply lighting
  lit_color_r = base_color_r * lighting
  lit_color_g = base_color_g * lighting
  lit_color_b = base_color_b * lighting

  # Alpha channel
  alpha = Tensor.ones(texcoords.shape[0], 1, dtype=dtypes.float32)

  # Combine and clamp
  color = Tensor.cat(lit_color_r, lit_color_g, lit_color_b, alpha, dim=1)
  color = color.clip(0.0, 1.0)

  return color


def create_shader_pipeline(use_jit=False) -> ShaderPipeline:
  """
  Create a new shader pipeline instance.

  Args:
    use_jit: If True, use TinyJit for shader compilation. Note that this requires
             all meshes to have the same vertex count. Set to False for variable-sized meshes.

  Returns:
    A configured ShaderPipeline object
  """
  return ShaderPipeline(use_jit=use_jit)
