"""
Renderer for gtinygrad 3D graphics library.

Provides rendering capabilities using TinyJit for high-performance
compilation of rendering operations.
"""

from typing import Optional, List
from tinygrad.tensor import Tensor
from tinygrad.engine.jit import TinyJit
from tinygrad.dtype import dtypes

from gtinygrad.types import Mesh, RenderTarget, Buffer
from gtinygrad.shader import ShaderPipeline, create_shader_pipeline
from gtinygrad.lighting import PointLight, DirectionalLight, AmbientLight


class Renderer:
  """
  A 3D renderer using TinyJit for optimized rendering.

  The renderer compiles rendering operations using TinyJit to achieve
  high performance on various hardware backends.
  """

  def __init__(self, width: int = 800, height: int = 600, use_jit: bool = False):
    """
    Initialize the renderer.

    Args:
      width: Width of the render target in pixels
      height: Height of the render target in pixels
      use_jit: If True, use TinyJit for shader compilation (requires all meshes to have same vertex count)
    """
    self.width = width
    self.height = height
    self.render_target = RenderTarget(width, height)
    self._projection_matrix = self._create_default_projection()
    self._view_matrix = self._create_default_view()
    self._shader_pipeline = create_shader_pipeline(use_jit=use_jit)
    self._light_direction = Tensor([0.0, -0.707, 0.707], dtype=dtypes.float32)

    # Lighting system
    self._point_lights: List[PointLight] = []
    self._directional_lights: List[DirectionalLight] = []
    self._ambient_light = AmbientLight(color=(1.0, 1.0, 1.0), intensity=0.2)
    self._camera_position = (0.0, 0.0, 5.0)  # Default camera position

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
    Set the directional light direction (legacy method).

    Args:
      direction: 3D vector indicating light direction
    """
    if direction.shape != (3,):
      raise ValueError("Light direction must be a 3D vector")
    # Normalize the light direction
    length = (direction * direction).sum().sqrt()
    self._light_direction = direction / (length + 1e-8)

  def add_point_light(self, light: PointLight):
    """
    Add a point light to the scene.

    Args:
      light: PointLight to add
    """
    self._point_lights.append(light)

  def add_directional_light(self, light: DirectionalLight):
    """
    Add a directional light to the scene.

    Args:
      light: DirectionalLight to add
    """
    self._directional_lights.append(light)

  def set_ambient_light(self, light: AmbientLight):
    """
    Set the ambient light for the scene.

    Args:
      light: AmbientLight to use
    """
    self._ambient_light = light

  def clear_lights(self):
    """Remove all lights from the scene."""
    self._point_lights.clear()
    self._directional_lights.clear()

  def set_camera_position(self, position: tuple):
    """
    Set the camera position for lighting calculations.

    Args:
      position: Camera position (x, y, z)
    """
    self._camera_position = position

  def get_point_lights(self) -> List[PointLight]:
    """Get all point lights in the scene."""
    return self._point_lights.copy()

  def get_directional_lights(self) -> List[DirectionalLight]:
    """Get all directional lights in the scene."""
    return self._directional_lights.copy()

  def get_ambient_light(self) -> AmbientLight:
    """Get the ambient light."""
    return self._ambient_light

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

  def render_mesh_with_lighting(
    self,
    mesh: Mesh,
    model_matrix: Optional[Tensor] = None,
    base_color: tuple = (0.8, 0.8, 0.8)
  ):
    """
    Render a mesh with full Phong lighting support.

    Args:
      mesh: The mesh to render
      model_matrix: Optional 4x4 model transformation matrix
      base_color: Base material color (r, g, b)

    Returns:
      Tuple of (clip_space_positions, colors)
    """
    if model_matrix is None:
      model_matrix = Tensor.eye(4, dtype=dtypes.float32)

    # Compute MVP matrix
    mvp = self._projection_matrix @ self._view_matrix @ model_matrix

    # Run vertex shader
    clip_space_positions, vertex_attributes = self._shader_pipeline.vertex_shader(
      mesh.vertex_buffer, mvp
    )

    # Transform vertex positions to world space for lighting calculations
    positions = mesh.vertex_buffer[:, :3]
    num_verts = positions.shape[0]
    ones = Tensor.ones(num_verts, 1, dtype=positions.dtype)
    positions_homogeneous = Tensor.cat(positions, ones, dim=1)
    world_positions = (model_matrix @ positions_homogeneous.T).T[:, :3]

    # Run fragment shader with lighting
    colors = self._shader_pipeline.fragment_shader_with_lighting(
      world_positions,
      vertex_attributes,
      self._camera_position,
      self._point_lights,
      self._directional_lights,
      self._ambient_light,
      base_color
    )

    # Realize tensors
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
