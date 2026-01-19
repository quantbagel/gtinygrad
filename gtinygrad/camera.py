"""
Camera system for gtinygrad 3D graphics library.

Provides Camera class with position, rotation, FOV, and matrix generation
for view and projection transformations.
"""

from typing import Tuple
import math
from tinygrad.tensor import Tensor
from tinygrad.dtype import dtypes


class Camera:
  """
  A 3D camera with position, rotation, and field of view.

  The camera can generate view and projection matrices for rendering.

  Attributes:
    position: Camera position in world space (x, y, z)
    rotation: Camera rotation in Euler angles (pitch, yaw, roll) in radians
    fov: Field of view in degrees
    aspect_ratio: Aspect ratio (width / height)
    near: Near clipping plane distance
    far: Far clipping plane distance
  """

  def __init__(
    self,
    position: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    rotation: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    fov: float = 45.0,
    aspect_ratio: float = 16.0 / 9.0,
    near: float = 0.1,
    far: float = 100.0
  ):
    """
    Initialize a camera.

    Args:
      position: Camera position (x, y, z) in world space
      rotation: Camera rotation (pitch, yaw, roll) in radians
      fov: Vertical field of view in degrees
      aspect_ratio: Aspect ratio (width / height)
      near: Near clipping plane distance
      far: Far clipping plane distance
    """
    self.position = Tensor(position, dtype=dtypes.float32)
    self.rotation = Tensor(rotation, dtype=dtypes.float32)
    self.fov = fov
    self.aspect_ratio = aspect_ratio
    self.near = near
    self.far = far

  def set_position(self, x: float, y: float, z: float):
    """
    Set the camera position.

    Args:
      x: X coordinate
      y: Y coordinate
      z: Z coordinate
    """
    self.position = Tensor([x, y, z], dtype=dtypes.float32)

  def set_rotation(self, pitch: float, yaw: float, roll: float):
    """
    Set the camera rotation using Euler angles.

    Args:
      pitch: Rotation around X axis (radians)
      yaw: Rotation around Y axis (radians)
      roll: Rotation around Z axis (radians)
    """
    self.rotation = Tensor([pitch, yaw, roll], dtype=dtypes.float32)

  def set_fov(self, fov: float):
    """
    Set the field of view.

    Args:
      fov: Vertical field of view in degrees
    """
    self.fov = fov

  def set_aspect_ratio(self, aspect_ratio: float):
    """
    Set the aspect ratio.

    Args:
      aspect_ratio: Width / height ratio
    """
    self.aspect_ratio = aspect_ratio

  def get_forward_vector(self) -> Tensor:
    """
    Get the camera's forward direction vector.

    Returns:
      Forward vector (normalized)
    """
    pitch, yaw, roll = self.rotation[0].item(), self.rotation[1].item(), self.rotation[2].item()

    forward_x = math.cos(yaw) * math.cos(pitch)
    forward_y = math.sin(pitch)
    forward_z = math.sin(yaw) * math.cos(pitch)

    return Tensor([forward_x, forward_y, forward_z], dtype=dtypes.float32)

  def get_right_vector(self) -> Tensor:
    """
    Get the camera's right direction vector.

    Returns:
      Right vector (normalized)
    """
    yaw = self.rotation[1].item()

    right_x = math.cos(yaw + math.pi / 2)
    right_y = 0.0
    right_z = math.sin(yaw + math.pi / 2)

    return Tensor([right_x, right_y, right_z], dtype=dtypes.float32)

  def get_up_vector(self) -> Tensor:
    """
    Get the camera's up direction vector.

    Returns:
      Up vector (normalized)
    """
    forward = self.get_forward_vector()
    right = self.get_right_vector()

    # Cross product: up = right × forward
    up_x = right[1] * forward[2] - right[2] * forward[1]
    up_y = right[2] * forward[0] - right[0] * forward[2]
    up_z = right[0] * forward[1] - right[1] * forward[0]

    return Tensor([up_x, up_y, up_z], dtype=dtypes.float32)

  def look_at(self, target: Tuple[float, float, float]):
    """
    Point the camera at a target position.

    Args:
      target: Target position (x, y, z) to look at
    """
    target_tensor = Tensor(target, dtype=dtypes.float32)

    # Calculate direction vector
    direction = target_tensor - self.position

    # Calculate yaw and pitch
    dx = direction[0].item()
    dy = direction[1].item()
    dz = direction[2].item()

    yaw = math.atan2(dz, dx)
    pitch = math.atan2(dy, math.sqrt(dx * dx + dz * dz))

    self.rotation = Tensor([pitch, yaw, 0.0], dtype=dtypes.float32)

  def get_view_matrix(self) -> Tensor:
    """
    Generate the view matrix for this camera.

    The view matrix transforms world space coordinates to camera space.
    Uses the look-at matrix construction.

    Returns:
      4x4 view matrix as a Tensor
    """
    # Get camera basis vectors
    forward = self.get_forward_vector()
    right = self.get_right_vector()
    up = self.get_up_vector()

    # Extract position
    px = self.position[0].item()
    py = self.position[1].item()
    pz = self.position[2].item()

    # Build view matrix (inverse of camera transform)
    # This is essentially the camera-to-world matrix inverted
    rx, ry, rz = right[0].item(), right[1].item(), right[2].item()
    ux, uy, uz = up[0].item(), up[1].item(), up[2].item()
    fx, fy, fz = -forward[0].item(), -forward[1].item(), -forward[2].item()

    view_matrix = Tensor([
      [rx, ux, fx, 0.0],
      [ry, uy, fy, 0.0],
      [rz, uz, fz, 0.0],
      [
        -(rx * px + ry * py + rz * pz),
        -(ux * px + uy * py + uz * pz),
        -(fx * px + fy * py + fz * pz),
        1.0
      ]
    ], dtype=dtypes.float32)

    return view_matrix

  def get_projection_matrix(self) -> Tensor:
    """
    Generate the perspective projection matrix for this camera.

    Uses the standard perspective projection formula.

    Returns:
      4x4 projection matrix as a Tensor
    """
    fov_rad = math.radians(self.fov)
    tan_half_fov = math.tan(fov_rad / 2.0)

    # Standard perspective projection matrix
    a = 1.0 / (self.aspect_ratio * tan_half_fov)
    b = 1.0 / tan_half_fov
    c = -(self.far + self.near) / (self.far - self.near)
    d = -(2.0 * self.far * self.near) / (self.far - self.near)

    projection_matrix = Tensor([
      [a, 0.0, 0.0, 0.0],
      [0.0, b, 0.0, 0.0],
      [0.0, 0.0, c, -1.0],
      [0.0, 0.0, d, 0.0]
    ], dtype=dtypes.float32)

    return projection_matrix

  def get_view_projection_matrix(self) -> Tensor:
    """
    Generate the combined view-projection matrix.

    Returns:
      4x4 view-projection matrix as a Tensor
    """
    view = self.get_view_matrix()
    projection = self.get_projection_matrix()
    return projection @ view

  def move(self, dx: float = 0.0, dy: float = 0.0, dz: float = 0.0):
    """
    Move the camera by a relative offset in world space.

    Args:
      dx: X axis offset
      dy: Y axis offset
      dz: Z axis offset
    """
    offset = Tensor([dx, dy, dz], dtype=dtypes.float32)
    self.position = self.position + offset

  def move_forward(self, distance: float):
    """
    Move the camera forward/backward along its forward vector.

    Args:
      distance: Distance to move (positive = forward, negative = backward)
    """
    forward = self.get_forward_vector()
    self.position = self.position + forward * distance

  def move_right(self, distance: float):
    """
    Move the camera left/right along its right vector.

    Args:
      distance: Distance to move (positive = right, negative = left)
    """
    right = self.get_right_vector()
    self.position = self.position + right * distance

  def move_up(self, distance: float):
    """
    Move the camera up/down along its up vector.

    Args:
      distance: Distance to move (positive = up, negative = down)
    """
    up = self.get_up_vector()
    self.position = self.position + up * distance

  def rotate(self, dpitch: float = 0.0, dyaw: float = 0.0, droll: float = 0.0):
    """
    Rotate the camera by a relative offset in radians.

    Args:
      dpitch: Pitch rotation offset (radians)
      dyaw: Yaw rotation offset (radians)
      droll: Roll rotation offset (radians)
    """
    offset = Tensor([dpitch, dyaw, droll], dtype=dtypes.float32)
    self.rotation = self.rotation + offset
