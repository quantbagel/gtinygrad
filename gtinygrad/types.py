"""
Core types for gtinygrad 3D graphics library.

Defines fundamental data structures for 3D rendering including vertices,
triangles, meshes, buffers, and render targets.
"""

from typing import Optional, List, Tuple
from dataclasses import dataclass
from tinygrad.tensor import Tensor
from tinygrad.dtype import dtypes


@dataclass
class Vertex:
  """
  A 3D vertex with position, normal, and texture coordinates.

  Attributes:
    position: 3D position (x, y, z) as Tensor or tuple
    normal: 3D normal vector (x, y, z) as Tensor or tuple
    texcoord: 2D texture coordinates (u, v) as Tensor or tuple
    color: Optional RGBA color (r, g, b, a) as Tensor or tuple
  """
  position: Tensor | Tuple[float, float, float]
  normal: Tensor | Tuple[float, float, float]
  texcoord: Tensor | Tuple[float, float]
  color: Optional[Tensor | Tuple[float, float, float, float]] = None

  def to_tensor(self) -> Tensor:
    """Convert vertex data to a single flattened tensor."""
    pos = Tensor(self.position) if not isinstance(self.position, Tensor) else self.position
    norm = Tensor(self.normal) if not isinstance(self.normal, Tensor) else self.normal
    tex = Tensor(self.texcoord) if not isinstance(self.texcoord, Tensor) else self.texcoord

    if self.color is not None:
      col = Tensor(self.color) if not isinstance(self.color, Tensor) else self.color
      return Tensor.cat(pos, norm, tex, col)
    return Tensor.cat(pos, norm, tex)


@dataclass
class Triangle:
  """
  A triangle defined by three vertex indices.

  Attributes:
    v0: Index of first vertex
    v1: Index of second vertex
    v2: Index of third vertex
  """
  v0: int
  v1: int
  v2: int

  def to_tensor(self) -> Tensor:
    """Convert triangle indices to a tensor."""
    return Tensor([self.v0, self.v1, self.v2], dtype=dtypes.int32)


class Mesh:
  """
  A 3D mesh composed of vertices and triangles.

  Attributes:
    vertices: List of Vertex objects or a Tensor of vertex data
    triangles: List of Triangle objects or a Tensor of triangle indices
    name: Optional name for the mesh
  """

  def __init__(
    self,
    vertices: List[Vertex] | Tensor,
    triangles: List[Triangle] | Tensor,
    name: Optional[str] = None
  ):
    self.name = name or "Mesh"

    if isinstance(vertices, Tensor):
      self.vertex_buffer = vertices
    else:
      # Convert list of vertices to a single tensor
      vertex_tensors = [v.to_tensor() for v in vertices]
      self.vertex_buffer = Tensor.stack(*vertex_tensors) if vertex_tensors else Tensor([])

    if isinstance(triangles, Tensor):
      self.index_buffer = triangles
    else:
      # Convert list of triangles to a single tensor
      triangle_tensors = [t.to_tensor() for t in triangles]
      self.index_buffer = Tensor.stack(*triangle_tensors) if triangle_tensors else Tensor([])

  def num_vertices(self) -> int:
    """Return the number of vertices in the mesh."""
    return self.vertex_buffer.shape[0] if self.vertex_buffer.shape else 0

  def num_triangles(self) -> int:
    """Return the number of triangles in the mesh."""
    return self.index_buffer.shape[0] if self.index_buffer.shape else 0


class Buffer:
  """
  A GPU buffer for storing data.

  Attributes:
    data: The tensor data stored in this buffer
    dtype: Data type of the buffer
    readonly: Whether the buffer is read-only
  """

  def __init__(self, data: Tensor, readonly: bool = False):
    self.data = data
    self.dtype = data.dtype
    self.readonly = readonly
    self._realized = False

  def realize(self):
    """Realize the buffer on the GPU."""
    if not self._realized:
      self.data.realize()
      self._realized = True
    return self

  def update(self, new_data: Tensor):
    """Update the buffer with new data."""
    if self.readonly:
      raise ValueError("Cannot update a read-only buffer")
    self.data = new_data
    self._realized = False

  def size(self) -> int:
    """Return the size of the buffer in elements."""
    return self.data.numel()


class RenderTarget:
  """
  A render target for rendering operations.

  Attributes:
    width: Width of the render target in pixels
    height: Height of the render target in pixels
    color_buffer: Tensor for storing color data
    depth_buffer: Optional tensor for storing depth data
  """

  def __init__(self, width: int, height: int, has_depth: bool = True):
    self.width = width
    self.height = height
    self.color_buffer = Tensor.zeros(height, width, 4, dtype=dtypes.float32)  # RGBA
    self.depth_buffer = Tensor.zeros(height, width, dtype=dtypes.float32) if has_depth else None

  def clear(self, color: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)):
    """Clear the render target with the specified color."""
    self.color_buffer = Tensor.ones(self.height, self.width, 4, dtype=dtypes.float32) * Tensor(color)
    if self.depth_buffer is not None:
      self.depth_buffer = Tensor.ones(self.height, self.width, dtype=dtypes.float32) * float('inf')

  def resize(self, width: int, height: int):
    """Resize the render target."""
    self.width = width
    self.height = height
    self.color_buffer = Tensor.zeros(height, width, 4, dtype=dtypes.float32)
    if self.depth_buffer is not None:
      self.depth_buffer = Tensor.zeros(height, width, dtype=dtypes.float32)

  def get_color_data(self) -> Tensor:
    """Get the color buffer data."""
    return self.color_buffer

  def get_depth_data(self) -> Optional[Tensor]:
    """Get the depth buffer data."""
    return self.depth_buffer
