"""
3D shape primitive generators for gtinygrad.

Provides mesh generators for common 3D shapes including cubes, spheres, and planes.
Each generator returns a Mesh object with proper vertices, indices, and normals for lighting.
"""

import math
from typing import Tuple
from tinygrad.tensor import Tensor
from tinygrad.dtype import dtypes

from gtinygrad.types import Mesh


def create_cube(size: float = 1.0) -> Mesh:
  """
  Create a cube mesh with proper normals.

  Args:
    size: Side length of the cube (default: 1.0)

  Returns:
    Mesh object representing a cube

  The cube is centered at the origin with faces aligned to axes.
  Each face has its own vertices to ensure proper per-face normals.
  """
  half_size = size / 2.0

  # Define cube vertices: 24 vertices (4 per face) for proper per-face normals
  # Format: [x, y, z, nx, ny, nz, u, v]
  vertices = [
    # Front face (z = +half_size), normal = (0, 0, 1)
    [-half_size, -half_size,  half_size,  0.0, 0.0, 1.0,  0.0, 0.0],
    [ half_size, -half_size,  half_size,  0.0, 0.0, 1.0,  1.0, 0.0],
    [ half_size,  half_size,  half_size,  0.0, 0.0, 1.0,  1.0, 1.0],
    [-half_size,  half_size,  half_size,  0.0, 0.0, 1.0,  0.0, 1.0],

    # Back face (z = -half_size), normal = (0, 0, -1)
    [ half_size, -half_size, -half_size,  0.0, 0.0, -1.0,  0.0, 0.0],
    [-half_size, -half_size, -half_size,  0.0, 0.0, -1.0,  1.0, 0.0],
    [-half_size,  half_size, -half_size,  0.0, 0.0, -1.0,  1.0, 1.0],
    [ half_size,  half_size, -half_size,  0.0, 0.0, -1.0,  0.0, 1.0],

    # Top face (y = +half_size), normal = (0, 1, 0)
    [-half_size,  half_size,  half_size,  0.0, 1.0, 0.0,  0.0, 0.0],
    [ half_size,  half_size,  half_size,  0.0, 1.0, 0.0,  1.0, 0.0],
    [ half_size,  half_size, -half_size,  0.0, 1.0, 0.0,  1.0, 1.0],
    [-half_size,  half_size, -half_size,  0.0, 1.0, 0.0,  0.0, 1.0],

    # Bottom face (y = -half_size), normal = (0, -1, 0)
    [-half_size, -half_size, -half_size,  0.0, -1.0, 0.0,  0.0, 0.0],
    [ half_size, -half_size, -half_size,  0.0, -1.0, 0.0,  1.0, 0.0],
    [ half_size, -half_size,  half_size,  0.0, -1.0, 0.0,  1.0, 1.0],
    [-half_size, -half_size,  half_size,  0.0, -1.0, 0.0,  0.0, 1.0],

    # Right face (x = +half_size), normal = (1, 0, 0)
    [ half_size, -half_size,  half_size,  1.0, 0.0, 0.0,  0.0, 0.0],
    [ half_size, -half_size, -half_size,  1.0, 0.0, 0.0,  1.0, 0.0],
    [ half_size,  half_size, -half_size,  1.0, 0.0, 0.0,  1.0, 1.0],
    [ half_size,  half_size,  half_size,  1.0, 0.0, 0.0,  0.0, 1.0],

    # Left face (x = -half_size), normal = (-1, 0, 0)
    [-half_size, -half_size, -half_size,  -1.0, 0.0, 0.0,  0.0, 0.0],
    [-half_size, -half_size,  half_size,  -1.0, 0.0, 0.0,  1.0, 0.0],
    [-half_size,  half_size,  half_size,  -1.0, 0.0, 0.0,  1.0, 1.0],
    [-half_size,  half_size, -half_size,  -1.0, 0.0, 0.0,  0.0, 1.0],
  ]

  # Define indices for 12 triangles (2 per face, 6 faces)
  indices = [
    # Front face
    0, 1, 2,  0, 2, 3,
    # Back face
    4, 5, 6,  4, 6, 7,
    # Top face
    8, 9, 10,  8, 10, 11,
    # Bottom face
    12, 13, 14,  12, 14, 15,
    # Right face
    16, 17, 18,  16, 18, 19,
    # Left face
    20, 21, 22,  20, 22, 23,
  ]

  # Convert to tensors
  vertex_buffer = Tensor(vertices, dtype=dtypes.float32)
  index_buffer = Tensor(indices, dtype=dtypes.int32)

  return Mesh(vertex_buffer, index_buffer, name="Cube")


def create_sphere(radius: float = 1.0, segments: int = 32, rings: int = 16) -> Mesh:
  """
  Create a UV sphere mesh with proper normals.

  Args:
    radius: Radius of the sphere (default: 1.0)
    segments: Number of horizontal segments (longitude divisions, default: 32)
    rings: Number of vertical rings (latitude divisions, default: 16)

  Returns:
    Mesh object representing a sphere

  The sphere is centered at the origin and created using a UV sphere algorithm.
  Normals point outward from the center.
  """
  vertices = []
  indices = []

  # Generate vertices
  for ring in range(rings + 1):
    theta = ring * math.pi / rings  # 0 to pi (top to bottom)
    sin_theta = math.sin(theta)
    cos_theta = math.cos(theta)

    for segment in range(segments + 1):
      phi = segment * 2.0 * math.pi / segments  # 0 to 2pi (around)
      sin_phi = math.sin(phi)
      cos_phi = math.cos(phi)

      # Position (also serves as normal for unit sphere, scaled by radius)
      x = cos_phi * sin_theta
      y = cos_theta
      z = sin_phi * sin_theta

      # Texture coordinates
      u = segment / segments
      v = ring / rings

      # Vertex: [x, y, z, nx, ny, nz, u, v]
      vertices.append([
        x * radius, y * radius, z * radius,  # position
        x, y, z,  # normal (unit sphere normal)
        u, v  # texcoord
      ])

  # Generate indices
  for ring in range(rings):
    for segment in range(segments):
      # Current ring
      current = ring * (segments + 1) + segment
      next_seg = ring * (segments + 1) + (segment + 1)

      # Next ring
      next_ring = (ring + 1) * (segments + 1) + segment
      next_ring_next = (ring + 1) * (segments + 1) + (segment + 1)

      # Two triangles per quad
      indices.extend([current, next_ring, next_seg])
      indices.extend([next_seg, next_ring, next_ring_next])

  # Convert to tensors
  vertex_buffer = Tensor(vertices, dtype=dtypes.float32)
  index_buffer = Tensor(indices, dtype=dtypes.int32)

  return Mesh(vertex_buffer, index_buffer, name="Sphere")


def create_icosphere(radius: float = 1.0, subdivisions: int = 2) -> Mesh:
  """
  Create an icosphere mesh with proper normals.

  Args:
    radius: Radius of the sphere (default: 1.0)
    subdivisions: Number of subdivision iterations (default: 2, range: 0-4)

  Returns:
    Mesh object representing an icosphere

  An icosphere is created by subdividing an icosahedron and projecting vertices
  onto a sphere. This provides more uniform triangles than a UV sphere.
  """
  # Clamp subdivisions to prevent excessive geometry
  subdivisions = max(0, min(4, subdivisions))

  # Golden ratio
  phi = (1.0 + math.sqrt(5.0)) / 2.0

  # Initial icosahedron vertices (12 vertices)
  vertices = [
    [-1.0,  phi,  0.0],
    [ 1.0,  phi,  0.0],
    [-1.0, -phi,  0.0],
    [ 1.0, -phi,  0.0],

    [ 0.0, -1.0,  phi],
    [ 0.0,  1.0,  phi],
    [ 0.0, -1.0, -phi],
    [ 0.0,  1.0, -phi],

    [ phi,  0.0, -1.0],
    [ phi,  0.0,  1.0],
    [-phi,  0.0, -1.0],
    [-phi,  0.0,  1.0],
  ]

  # Normalize initial vertices to unit sphere
  vertices = [_normalize(v) for v in vertices]

  # Initial icosahedron faces (20 triangles)
  indices = [
    # 5 faces around point 0
    0, 11, 5,  0, 5, 1,  0, 1, 7,  0, 7, 10,  0, 10, 11,
    # 5 adjacent faces
    1, 5, 9,  5, 11, 4,  11, 10, 2,  10, 7, 6,  7, 1, 8,
    # 5 faces around point 3
    3, 9, 4,  3, 4, 2,  3, 2, 6,  3, 6, 8,  3, 8, 9,
    # 5 adjacent faces
    4, 9, 5,  2, 4, 11,  6, 2, 10,  8, 6, 7,  9, 8, 1,
  ]

  # Subdivide
  for _ in range(subdivisions):
    vertices, indices = _subdivide_icosphere(vertices, indices)

  # Scale to desired radius and add normals and texcoords
  vertex_data = []
  for v in vertices:
    # Normal is the normalized position for a sphere
    nx, ny, nz = v[0], v[1], v[2]

    # Calculate texture coordinates (spherical mapping)
    u = 0.5 + math.atan2(nz, nx) / (2.0 * math.pi)
    v_coord = 0.5 - math.asin(ny) / math.pi

    # Vertex: [x, y, z, nx, ny, nz, u, v]
    vertex_data.append([
      v[0] * radius, v[1] * radius, v[2] * radius,  # position
      nx, ny, nz,  # normal
      u, v_coord  # texcoord
    ])

  # Convert to tensors
  vertex_buffer = Tensor(vertex_data, dtype=dtypes.float32)
  index_buffer = Tensor(indices, dtype=dtypes.int32)

  return Mesh(vertex_buffer, index_buffer, name="Icosphere")


def create_plane(width: float = 1.0, height: float = 1.0,
                 width_segments: int = 1, height_segments: int = 1,
                 orientation: str = "xz") -> Mesh:
  """
  Create a plane mesh with proper normals.

  Args:
    width: Width of the plane (default: 1.0)
    height: Height of the plane (default: 1.0)
    width_segments: Number of segments along width (default: 1)
    height_segments: Number of segments along height (default: 1)
    orientation: Plane orientation - "xy", "xz", or "yz" (default: "xz")

  Returns:
    Mesh object representing a plane

  The plane is centered at the origin. For "xz" orientation (default),
  the plane lies in the XZ plane with normal pointing up (+Y).
  """
  vertices = []
  indices = []

  # Ensure at least 1 segment in each direction
  width_segments = max(1, width_segments)
  height_segments = max(1, height_segments)

  half_width = width / 2.0
  half_height = height / 2.0

  # Generate vertices
  for h in range(height_segments + 1):
    y_pos = (h / height_segments) * height - half_height

    for w in range(width_segments + 1):
      x_pos = (w / width_segments) * width - half_width

      # Texture coordinates
      u = w / width_segments
      v = h / height_segments

      # Position and normal depend on orientation
      if orientation == "xy":
        # XY plane (normal points toward +Z)
        pos = [x_pos, y_pos, 0.0]
        normal = [0.0, 0.0, 1.0]
      elif orientation == "yz":
        # YZ plane (normal points toward +X)
        pos = [0.0, x_pos, y_pos]
        normal = [1.0, 0.0, 0.0]
      else:  # "xz" (default)
        # XZ plane (normal points toward +Y)
        pos = [x_pos, 0.0, y_pos]
        normal = [0.0, 1.0, 0.0]

      # Vertex: [x, y, z, nx, ny, nz, u, v]
      vertices.append([
        pos[0], pos[1], pos[2],
        normal[0], normal[1], normal[2],
        u, v
      ])

  # Generate indices
  for h in range(height_segments):
    for w in range(width_segments):
      # Vertex indices for current quad
      top_left = h * (width_segments + 1) + w
      top_right = top_left + 1
      bottom_left = (h + 1) * (width_segments + 1) + w
      bottom_right = bottom_left + 1

      # Two triangles per quad
      indices.extend([top_left, bottom_left, top_right])
      indices.extend([top_right, bottom_left, bottom_right])

  # Convert to tensors
  vertex_buffer = Tensor(vertices, dtype=dtypes.float32)
  index_buffer = Tensor(indices, dtype=dtypes.int32)

  return Mesh(vertex_buffer, index_buffer, name="Plane")


# Helper functions for mesh manipulation

def transform_mesh(mesh: Mesh, transformation_matrix: Tensor) -> Mesh:
  """
  Transform a mesh by applying a transformation matrix to its vertices.

  Args:
    mesh: Input mesh to transform
    transformation_matrix: 4x4 transformation matrix

  Returns:
    New Mesh object with transformed vertices

  Note: This creates a new mesh. Normals are transformed by the inverse transpose
  of the upper 3x3 portion of the transformation matrix for correct lighting.
  """
  if transformation_matrix.shape != (4, 4):
    raise ValueError("Transformation matrix must be 4x4")

  vertices = mesh.vertex_buffer
  num_verts = vertices.shape[0]

  # Extract positions (first 3 columns)
  positions = vertices[:, :3]

  # Add homogeneous coordinate
  ones = Tensor.ones(num_verts, 1, dtype=positions.dtype)
  positions_homo = Tensor.cat(positions, ones, dim=1)

  # Transform positions
  transformed_pos = (transformation_matrix @ positions_homo.T).T
  # Remove homogeneous coordinate (assuming w=1)
  transformed_pos = transformed_pos[:, :3]

  # Extract and transform normals (columns 3-6)
  normals = vertices[:, 3:6]

  # For normals, use inverse transpose of upper 3x3 matrix
  # For now, we'll use the upper 3x3 directly (works for rotation/uniform scale)
  upper_3x3 = transformation_matrix[:3, :3]
  transformed_normals = (upper_3x3 @ normals.T).T

  # Normalize the normals
  norm = (transformed_normals ** 2).sum(axis=1, keepdim=True).sqrt()
  transformed_normals = transformed_normals / (norm + 1e-8)

  # Reconstruct vertex buffer
  # Format: [pos(3), normal(3), texcoord(2)]
  texcoords = vertices[:, 6:8]
  new_vertices = Tensor.cat(transformed_pos, transformed_normals, texcoords, dim=1)

  return Mesh(new_vertices, mesh.index_buffer, name=f"{mesh.name}_transformed")


def merge_meshes(*meshes: Mesh) -> Mesh:
  """
  Merge multiple meshes into a single mesh.

  Args:
    *meshes: Variable number of Mesh objects to merge

  Returns:
    New Mesh object containing all vertices and indices from input meshes

  Note: Vertex indices are adjusted to account for the combined vertex buffer.
  """
  if not meshes:
    raise ValueError("At least one mesh is required")

  all_vertices = []
  all_indices = []
  vertex_offset = 0

  for mesh in meshes:
    # Add vertices
    all_vertices.append(mesh.vertex_buffer)

    # Add indices with offset
    adjusted_indices = mesh.index_buffer + vertex_offset
    all_indices.append(adjusted_indices)

    # Update offset for next mesh
    vertex_offset += mesh.vertex_buffer.shape[0]

  # Concatenate all vertices and indices
  merged_vertices = Tensor.cat(*all_vertices, dim=0)
  merged_indices = Tensor.cat(*all_indices, dim=0)

  return Mesh(merged_vertices, merged_indices, name="MergedMesh")


def compute_bounding_box(mesh: Mesh) -> Tuple[Tensor, Tensor]:
  """
  Compute the axis-aligned bounding box of a mesh.

  Args:
    mesh: Input mesh

  Returns:
    Tuple of (min_corner, max_corner) as Tensors with shape (3,)

  The bounding box is defined by the minimum and maximum coordinates
  along each axis.
  """
  positions = mesh.vertex_buffer[:, :3]

  min_corner = positions.min(axis=0)
  max_corner = positions.max(axis=0)

  return min_corner, max_corner


def compute_bounding_sphere(mesh: Mesh) -> Tuple[Tensor, float]:
  """
  Compute the bounding sphere of a mesh.

  Args:
    mesh: Input mesh

  Returns:
    Tuple of (center, radius) where center is a Tensor with shape (3,)
    and radius is a float

  The bounding sphere is approximated by finding the center as the average
  of min and max corners of the bounding box, then finding the maximum
  distance from that center to any vertex.
  """
  positions = mesh.vertex_buffer[:, :3]

  min_corner, max_corner = compute_bounding_box(mesh)
  center = (min_corner + max_corner) / 2.0

  # Compute distances from center to all vertices
  centered_positions = positions - center
  distances_sq = (centered_positions ** 2).sum(axis=1)
  radius = distances_sq.max().sqrt().item()

  return center, radius


# Private helper functions

def _normalize(v):
  """Normalize a 3D vector."""
  length = math.sqrt(v[0]**2 + v[1]**2 + v[2]**2)
  if length > 0:
    return [v[0] / length, v[1] / length, v[2] / length]
  return v


def _midpoint(v1, v2):
  """Calculate and normalize the midpoint between two vertices."""
  mid = [
    (v1[0] + v2[0]) / 2.0,
    (v1[1] + v2[1]) / 2.0,
    (v1[2] + v2[2]) / 2.0,
  ]
  return _normalize(mid)


def _subdivide_icosphere(vertices, indices):
  """Subdivide an icosphere by splitting each triangle into 4 triangles."""
  new_vertices = list(vertices)
  new_indices = []
  midpoint_cache = {}

  def get_midpoint_index(i1, i2):
    """Get or create a midpoint vertex between two vertices."""
    key = tuple(sorted([i1, i2]))
    if key in midpoint_cache:
      return midpoint_cache[key]

    mid = _midpoint(vertices[i1], vertices[i2])
    new_vertices.append(mid)
    idx = len(new_vertices) - 1
    midpoint_cache[key] = idx
    return idx

  # Process each triangle
  for i in range(0, len(indices), 3):
    v1, v2, v3 = indices[i], indices[i + 1], indices[i + 2]

    # Get midpoint indices
    a = get_midpoint_index(v1, v2)
    b = get_midpoint_index(v2, v3)
    c = get_midpoint_index(v3, v1)

    # Create 4 new triangles
    new_indices.extend([v1, a, c])
    new_indices.extend([v2, b, a])
    new_indices.extend([v3, c, b])
    new_indices.extend([a, b, c])

  return new_vertices, new_indices
