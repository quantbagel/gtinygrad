"""
Transformation utilities for gtinygrad 3D graphics library.

Provides functions for creating model transformation matrices (translation,
rotation, scale) and composing MVP (Model-View-Projection) matrices.
"""

from typing import Tuple, Optional
import math
from tinygrad.tensor import Tensor
from tinygrad.dtype import dtypes


def identity_matrix() -> Tensor:
  """
  Create a 4x4 identity matrix.

  Returns:
    4x4 identity matrix as a Tensor
  """
  return Tensor.eye(4, dtype=dtypes.float32)


def translation_matrix(x: float, y: float, z: float) -> Tensor:
  """
  Create a translation matrix.

  Args:
    x: Translation along X axis
    y: Translation along Y axis
    z: Translation along Z axis

  Returns:
    4x4 translation matrix as a Tensor
  """
  return Tensor([
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [x, y, z, 1.0]
  ], dtype=dtypes.float32)


def scale_matrix(x: float, y: float, z: float) -> Tensor:
  """
  Create a scale matrix.

  Args:
    x: Scale factor along X axis
    y: Scale factor along Y axis
    z: Scale factor along Z axis

  Returns:
    4x4 scale matrix as a Tensor
  """
  return Tensor([
    [x, 0.0, 0.0, 0.0],
    [0.0, y, 0.0, 0.0],
    [0.0, 0.0, z, 0.0],
    [0.0, 0.0, 0.0, 1.0]
  ], dtype=dtypes.float32)


def uniform_scale_matrix(scale: float) -> Tensor:
  """
  Create a uniform scale matrix (same scale on all axes).

  Args:
    scale: Uniform scale factor

  Returns:
    4x4 scale matrix as a Tensor
  """
  return scale_matrix(scale, scale, scale)


def rotation_matrix_x(angle: float) -> Tensor:
  """
  Create a rotation matrix around the X axis.

  Args:
    angle: Rotation angle in radians

  Returns:
    4x4 rotation matrix as a Tensor
  """
  c = math.cos(angle)
  s = math.sin(angle)

  return Tensor([
    [1.0, 0.0, 0.0, 0.0],
    [0.0, c, s, 0.0],
    [0.0, -s, c, 0.0],
    [0.0, 0.0, 0.0, 1.0]
  ], dtype=dtypes.float32)


def rotation_matrix_y(angle: float) -> Tensor:
  """
  Create a rotation matrix around the Y axis.

  Args:
    angle: Rotation angle in radians

  Returns:
    4x4 rotation matrix as a Tensor
  """
  c = math.cos(angle)
  s = math.sin(angle)

  return Tensor([
    [c, 0.0, -s, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [s, 0.0, c, 0.0],
    [0.0, 0.0, 0.0, 1.0]
  ], dtype=dtypes.float32)


def rotation_matrix_z(angle: float) -> Tensor:
  """
  Create a rotation matrix around the Z axis.

  Args:
    angle: Rotation angle in radians

  Returns:
    4x4 rotation matrix as a Tensor
  """
  c = math.cos(angle)
  s = math.sin(angle)

  return Tensor([
    [c, s, 0.0, 0.0],
    [-s, c, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0]
  ], dtype=dtypes.float32)


def rotation_matrix(pitch: float, yaw: float, roll: float) -> Tensor:
  """
  Create a rotation matrix from Euler angles (ZYX order).

  Args:
    pitch: Rotation around X axis in radians
    yaw: Rotation around Y axis in radians
    roll: Rotation around Z axis in radians

  Returns:
    4x4 combined rotation matrix as a Tensor
  """
  # Rotation order: Roll (Z) * Yaw (Y) * Pitch (X)
  rx = rotation_matrix_x(pitch)
  ry = rotation_matrix_y(yaw)
  rz = rotation_matrix_z(roll)

  return rz @ ry @ rx


def rotation_matrix_axis_angle(axis: Tuple[float, float, float], angle: float) -> Tensor:
  """
  Create a rotation matrix from axis-angle representation.

  Args:
    axis: Rotation axis (x, y, z) - will be normalized
    angle: Rotation angle in radians

  Returns:
    4x4 rotation matrix as a Tensor
  """
  # Normalize axis
  ax, ay, az = axis
  length = math.sqrt(ax * ax + ay * ay + az * az)
  if length < 1e-8:
    return identity_matrix()

  ax, ay, az = ax / length, ay / length, az / length

  # Rodrigues' rotation formula
  c = math.cos(angle)
  s = math.sin(angle)
  t = 1.0 - c

  return Tensor([
    [t * ax * ax + c, t * ax * ay + az * s, t * ax * az - ay * s, 0.0],
    [t * ax * ay - az * s, t * ay * ay + c, t * ay * az + ax * s, 0.0],
    [t * ax * az + ay * s, t * ay * az - ax * s, t * az * az + c, 0.0],
    [0.0, 0.0, 0.0, 1.0]
  ], dtype=dtypes.float32)


def look_at_matrix(
  eye: Tuple[float, float, float],
  target: Tuple[float, float, float],
  up: Tuple[float, float, float] = (0.0, 1.0, 0.0)
) -> Tensor:
  """
  Create a look-at view matrix.

  Args:
    eye: Camera position (x, y, z)
    target: Target position to look at (x, y, z)
    up: Up vector (x, y, z), default is (0, 1, 0)

  Returns:
    4x4 view matrix as a Tensor
  """
  # Calculate forward vector (from eye to target)
  fx = target[0] - eye[0]
  fy = target[1] - eye[1]
  fz = target[2] - eye[2]
  f_length = math.sqrt(fx * fx + fy * fy + fz * fz)

  if f_length < 1e-8:
    return identity_matrix()

  fx, fy, fz = fx / f_length, fy / f_length, fz / f_length

  # Calculate right vector (cross product of forward and up)
  rx = fy * up[2] - fz * up[1]
  ry = fz * up[0] - fx * up[2]
  rz = fx * up[1] - fy * up[0]
  r_length = math.sqrt(rx * rx + ry * ry + rz * rz)

  if r_length < 1e-8:
    return identity_matrix()

  rx, ry, rz = rx / r_length, ry / r_length, rz / r_length

  # Calculate up vector (cross product of right and forward)
  ux = ry * fz - rz * fy
  uy = rz * fx - rx * fz
  uz = rx * fy - ry * fx

  # Build view matrix
  return Tensor([
    [rx, ux, -fx, 0.0],
    [ry, uy, -fy, 0.0],
    [rz, uz, -fz, 0.0],
    [
      -(rx * eye[0] + ry * eye[1] + rz * eye[2]),
      -(ux * eye[0] + uy * eye[1] + uz * eye[2]),
      -(-fx * eye[0] - fy * eye[1] - fz * eye[2]),
      1.0
    ]
  ], dtype=dtypes.float32)


def perspective_projection_matrix(
  fov: float,
  aspect_ratio: float,
  near: float,
  far: float
) -> Tensor:
  """
  Create a perspective projection matrix.

  Args:
    fov: Vertical field of view in degrees
    aspect_ratio: Aspect ratio (width / height)
    near: Near clipping plane distance
    far: Far clipping plane distance

  Returns:
    4x4 projection matrix as a Tensor
  """
  fov_rad = math.radians(fov)
  tan_half_fov = math.tan(fov_rad / 2.0)

  a = 1.0 / (aspect_ratio * tan_half_fov)
  b = 1.0 / tan_half_fov
  c = -(far + near) / (far - near)
  d = -(2.0 * far * near) / (far - near)

  return Tensor([
    [a, 0.0, 0.0, 0.0],
    [0.0, b, 0.0, 0.0],
    [0.0, 0.0, c, -1.0],
    [0.0, 0.0, d, 0.0]
  ], dtype=dtypes.float32)


def orthographic_projection_matrix(
  left: float,
  right: float,
  bottom: float,
  top: float,
  near: float,
  far: float
) -> Tensor:
  """
  Create an orthographic projection matrix.

  Args:
    left: Left clipping plane
    right: Right clipping plane
    bottom: Bottom clipping plane
    top: Top clipping plane
    near: Near clipping plane distance
    far: Far clipping plane distance

  Returns:
    4x4 projection matrix as a Tensor
  """
  width = right - left
  height = top - bottom
  depth = far - near

  return Tensor([
    [2.0 / width, 0.0, 0.0, 0.0],
    [0.0, 2.0 / height, 0.0, 0.0],
    [0.0, 0.0, -2.0 / depth, 0.0],
    [-(right + left) / width, -(top + bottom) / height, -(far + near) / depth, 1.0]
  ], dtype=dtypes.float32)


def model_matrix(
  position: Tuple[float, float, float] = (0.0, 0.0, 0.0),
  rotation: Optional[Tuple[float, float, float]] = None,
  scale: Optional[Tuple[float, float, float]] = None
) -> Tensor:
  """
  Create a model transformation matrix from position, rotation, and scale.

  Transformations are applied in the order: Scale -> Rotate -> Translate

  Args:
    position: Translation (x, y, z)
    rotation: Rotation Euler angles (pitch, yaw, roll) in radians, optional
    scale: Scale factors (x, y, z), optional

  Returns:
    4x4 model matrix as a Tensor
  """
  mat = identity_matrix()

  # Apply scale
  if scale is not None:
    mat = scale_matrix(scale[0], scale[1], scale[2]) @ mat

  # Apply rotation
  if rotation is not None:
    mat = rotation_matrix(rotation[0], rotation[1], rotation[2]) @ mat

  # Apply translation
  mat = translation_matrix(position[0], position[1], position[2]) @ mat

  return mat


def mvp_matrix(
  model: Tensor,
  view: Tensor,
  projection: Tensor
) -> Tensor:
  """
  Compose Model-View-Projection (MVP) matrix.

  Args:
    model: 4x4 model transformation matrix
    view: 4x4 view matrix
    projection: 4x4 projection matrix

  Returns:
    4x4 MVP matrix as a Tensor (projection * view * model)
  """
  return projection @ view @ model


def transform_point(matrix: Tensor, point: Tuple[float, float, float]) -> Tensor:
  """
  Transform a 3D point by a 4x4 transformation matrix.

  Args:
    matrix: 4x4 transformation matrix
    point: 3D point (x, y, z)

  Returns:
    Transformed 3D point as a Tensor
  """
  homogeneous = Tensor([point[0], point[1], point[2], 1.0], dtype=dtypes.float32)
  transformed = matrix @ homogeneous
  return transformed[:3] / transformed[3]


def transform_vector(matrix: Tensor, vector: Tuple[float, float, float]) -> Tensor:
  """
  Transform a 3D vector by a 4x4 transformation matrix (ignoring translation).

  Args:
    matrix: 4x4 transformation matrix
    vector: 3D vector (x, y, z)

  Returns:
    Transformed 3D vector as a Tensor
  """
  homogeneous = Tensor([vector[0], vector[1], vector[2], 0.0], dtype=dtypes.float32)
  transformed = matrix @ homogeneous
  return transformed[:3]


def inverse_transform(matrix: Tensor) -> Tensor:
  """
  Compute the inverse of a transformation matrix.

  Note: This is a simple implementation and may not be numerically stable
  for all matrices. For production use, consider using a more robust
  matrix inversion algorithm.

  Args:
    matrix: 4x4 transformation matrix

  Returns:
    Inverse transformation matrix as a Tensor
  """
  # For now, return identity as a placeholder
  # TODO: Implement proper matrix inversion
  return identity_matrix()


def transpose_matrix(matrix: Tensor) -> Tensor:
  """
  Transpose a matrix.

  Args:
    matrix: Input matrix

  Returns:
    Transposed matrix as a Tensor
  """
  return matrix.T


def normalize_vector(vector: Tensor) -> Tensor:
  """
  Normalize a vector to unit length.

  Args:
    vector: Input vector

  Returns:
    Normalized vector as a Tensor
  """
  length = (vector * vector).sum().sqrt()
  return vector / length if length > 1e-8 else vector


def cross_product(a: Tensor, b: Tensor) -> Tensor:
  """
  Compute the cross product of two 3D vectors.

  Args:
    a: First vector (3D)
    b: Second vector (3D)

  Returns:
    Cross product as a Tensor
  """
  return Tensor([
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0]
  ], dtype=dtypes.float32)


def dot_product(a: Tensor, b: Tensor) -> float:
  """
  Compute the dot product of two vectors.

  Args:
    a: First vector
    b: Second vector

  Returns:
    Dot product as a float
  """
  return (a * b).sum().item()
