"""
Shader pipeline for gtinygrad 3D graphics library.

Provides vertex and fragment shader functions wrapped in TinyJit for
high-performance GPU-accelerated rendering. The shader pipeline transforms
vertices from model space to clip space and computes pixel colors from
interpolated vertex data.
"""

from typing import Tuple, Optional
from tinygrad.tensor import Tensor
from tinygrad.engine.jit import TinyJit
from tinygrad.dtype import dtypes


class ShaderPipeline:
  """
  A shader pipeline that coordinates vertex and fragment shader stages.

  The pipeline processes vertices through the vertex shader to transform
  them into clip space, then uses the fragment shader to compute final
  pixel colors from interpolated vertex attributes.
  """

  def __init__(self):
    """Initialize the shader pipeline."""
    self._vertex_shader_jit = TinyJit(self._vertex_shader_impl)
    self._fragment_shader_jit = TinyJit(self._fragment_shader_impl)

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


def create_shader_pipeline() -> ShaderPipeline:
  """
  Create a new shader pipeline instance.

  Returns:
    A configured ShaderPipeline object
  """
  return ShaderPipeline()
