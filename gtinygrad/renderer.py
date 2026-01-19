"""
Renderer for gtinygrad 3D graphics library.

Provides rendering capabilities using TinyJit for high-performance
compilation of rendering operations.
"""

from typing import Optional
from tinygrad.tensor import Tensor
from tinygrad.engine.jit import TinyJit
from tinygrad.dtype import dtypes

from gtinygrad.types import Mesh, RenderTarget, Buffer
from gtinygrad.shader import ShaderPipeline, create_shader_pipeline


class Renderer:
  """
  A 3D renderer using TinyJit for optimized rendering.

  The renderer compiles rendering operations using TinyJit to achieve
  high performance on various hardware backends.
  """

  def __init__(self, width: int = 800, height: int = 600):
    """
    Initialize the renderer.

    Args:
      width: Width of the render target in pixels
      height: Height of the render target in pixels
    """
    self.width = width
    self.height = height
    self.render_target = RenderTarget(width, height)
    self._projection_matrix = self._create_default_projection()
    self._view_matrix = self._create_default_view()
    self._shader_pipeline = create_shader_pipeline()
    self._light_direction = Tensor([0.0, -0.707, 0.707], dtype=dtypes.float32)

  def _create_default_projection(self) -> Tensor:
    """Create a default perspective projection matrix."""
    # Simple identity matrix for now
    return Tensor.eye(4, dtype=dtypes.float32)

  def _create_default_view(self) -> Tensor:
    """Create a default view matrix."""
    # Simple identity matrix for now
    return Tensor.eye(4, dtype=dtypes.float32)

  def set_projection(self, matrix: Tensor):
    """
    Set the projection matrix.

    Args:
      matrix: 4x4 projection matrix as a Tensor
    """
    if matrix.shape != (4, 4):
      raise ValueError("Projection matrix must be 4x4")
    self._projection_matrix = matrix

  def set_view(self, matrix: Tensor):
    """
    Set the view matrix.

    Args:
      matrix: 4x4 view matrix as a Tensor
    """
    if matrix.shape != (4, 4):
      raise ValueError("View matrix must be 4x4")
    self._view_matrix = matrix

  def set_light_direction(self, direction: Tensor):
    """
    Set the directional light direction.

    Args:
      direction: 3D vector indicating light direction
    """
    if direction.shape != (3,):
      raise ValueError("Light direction must be a 3D vector")
    # Normalize the light direction
    length = (direction * direction).sum().sqrt()
    self._light_direction = direction / (length + 1e-8)

  def clear(self, color: tuple = (0.0, 0.0, 0.0, 1.0)):
    """
    Clear the render target.

    Args:
      color: RGBA color tuple for clearing
    """
    self.render_target.clear(color)

  @TinyJit
  def _transform_vertices(self, vertices: Tensor, model_matrix: Tensor) -> Tensor:
    """
    Transform vertices using model, view, and projection matrices.

    Args:
      vertices: Vertex positions (Nx3 or Nx4)
      model_matrix: 4x4 model transformation matrix

    Returns:
      Transformed vertices
    """
    # MVP transformation: projection * view * model * vertex
    mvp = self._projection_matrix @ self._view_matrix @ model_matrix

    # Add homogeneous coordinate if needed
    if vertices.shape[-1] == 3:
      ones = Tensor.ones(vertices.shape[0], 1, dtype=vertices.dtype)
      vertices = Tensor.cat(vertices, ones, dim=1)

    # Transform vertices
    transformed = (mvp @ vertices.T).T
    return transformed

  def render_mesh(self, mesh: Mesh, model_matrix: Optional[Tensor] = None):
    """
    Render a mesh to the render target using the shader pipeline.

    Args:
      mesh: The mesh to render
      model_matrix: Optional 4x4 model transformation matrix
    """
    if model_matrix is None:
      model_matrix = Tensor.eye(4, dtype=dtypes.float32)

    # Compute MVP matrix
    mvp = self._projection_matrix @ self._view_matrix @ model_matrix

    # Run vertex shader
    clip_space_positions, vertex_attributes = self._shader_pipeline.vertex_shader(
      mesh.vertex_buffer, mvp
    )

    # For now, we'll process all vertices as fragments (no rasterization yet)
    # In a full implementation, this would involve:
    # 1. Clipping triangles to view frustum
    # 2. Perspective division (divide by w)
    # 3. Viewport transformation
    # 4. Rasterization (scan conversion)
    # 5. Interpolation of vertex attributes per fragment

    # Simplified: treat vertex attributes as fragment attributes
    colors = self._shader_pipeline.fragment_shader(
      vertex_attributes, self._light_direction
    )

    # Store the result (simplified - in real rendering this would write to framebuffer)
    # For now, we realize the tensors to ensure computation happens
    clip_space_positions.realize()
    colors.realize()

    return clip_space_positions, colors

  def resize(self, width: int, height: int):
    """
    Resize the render target.

    Args:
      width: New width in pixels
      height: New height in pixels
    """
    self.width = width
    self.height = height
    self.render_target.resize(width, height)

  def get_output(self) -> Tensor:
    """
    Get the rendered output.

    Returns:
      The color buffer as a Tensor
    """
    return self.render_target.get_color_data()

  def get_depth(self) -> Optional[Tensor]:
    """
    Get the depth buffer.

    Returns:
      The depth buffer as a Tensor, or None if no depth buffer
    """
    return self.render_target.get_depth_data()
