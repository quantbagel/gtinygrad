"""
Low-discrepancy sampling sequences for Monte Carlo path tracing.

Inspired by SZ sequences (DOI: 10.1145/3763272, arXiv:2505.20434)
but using a simpler hash-based approach for tinygrad compatibility.
"""

import numpy as np
from typing import Tuple
from tinygrad.tensor import Tensor


def hash_combine(*values: int) -> int:
  """Combine multiple integer values into a single hash."""
  h = 0
  for v in values:
    h ^= v + 0x9e3779b9 + (h << 6) + (h >> 2)
  return h & 0xFFFFFFFF


def pcg_hash(seed: int) -> int:
  """PCG hash function for generating pseudo-random numbers."""
  state = seed * 747796405 + 2891336453
  word = ((state >> ((state >> 28) + 4)) ^ state) * 277803737
  return (word >> 22) ^ word


def sample_uniform_2d(x: int, y: int, sample_idx: int, dimension: int) -> Tuple[float, float]:
  """
  Generate a 2D uniform random sample using hash-based approach.

  Args:
    x: Pixel x coordinate
    y: Pixel y coordinate
    sample_idx: Sample index (varies per sample)
    dimension: Dimension index (varies per random variable)

  Returns:
    (u, v) pair in [0, 1) x [0, 1)
  """
  # Combine all inputs into a single seed
  seed = hash_combine(x, y, sample_idx, dimension)

  # Generate two independent values
  h1 = pcg_hash(seed)
  h2 = pcg_hash(seed + 1)

  # Convert to [0, 1)
  u = (h1 & 0xFFFFFF) / float(0x1000000)
  v = (h2 & 0xFFFFFF) / float(0x1000000)

  return u, v


def sample_uniform_1d(x: int, y: int, sample_idx: int, dimension: int) -> float:
  """
  Generate a 1D uniform random sample using hash-based approach.

  Args:
    x: Pixel x coordinate
    y: Pixel y coordinate
    sample_idx: Sample index (varies per sample)
    dimension: Dimension index (varies per random variable)

  Returns:
    Random value in [0, 1)
  """
  seed = hash_combine(x, y, sample_idx, dimension)
  h = pcg_hash(seed)
  return (h & 0xFFFFFF) / float(0x1000000)


def sample_uniform_3d_batch(width: int, height: int, sample_idx: int, dimension: int) -> np.ndarray:
  """
  Generate 3D uniform random samples for all pixels in a batch.

  Args:
    width: Image width
    height: Image height
    sample_idx: Sample index
    dimension: Base dimension index

  Returns:
    Array of shape (height, width, 3) with random values in [0, 1)
  """
  result = np.zeros((height, width, 3), dtype=np.float32)

  for y in range(height):
    for x in range(width):
      # Generate 3 random values for this pixel
      for d in range(3):
        seed = hash_combine(x, y, sample_idx, dimension + d)
        h = pcg_hash(seed)
        result[y, x, d] = (h & 0xFFFFFF) / float(0x1000000)

  return result


def sample_uniform_1d_batch(width: int, height: int, sample_idx: int, dimension: int) -> np.ndarray:
  """
  Generate 1D uniform random samples for all pixels in a batch.

  Args:
    width: Image width
    height: Image height
    sample_idx: Sample index
    dimension: Dimension index

  Returns:
    Array of shape (height, width) with random values in [0, 1)
  """
  result = np.zeros((height, width), dtype=np.float32)

  for y in range(height):
    for x in range(width):
      seed = hash_combine(x, y, sample_idx, dimension)
      h = pcg_hash(seed)
      result[y, x] = (h & 0xFFFFFF) / float(0x1000000)

  return result


def sample_uniform_tensor(width: int, height: int, sample_seed: Tensor, dimension: int) -> Tensor:
  """
  Generate 1D uniform random samples for all pixels using tensor ops.

  Args:
    width: Image width
    height: Image height
    sample_seed: Tensor seed (scalar)
    dimension: Dimension index

  Returns:
    Tensor of shape (height, width) with random values in [0, 1)
  """
  y_coords = Tensor.arange(height).reshape(height, 1).expand(height, width)
  x_coords = Tensor.arange(width).reshape(1, width).expand(height, width)

  seed = (x_coords + y_coords * 57 + sample_seed * 131 + dimension * 17).float()
  noise = seed.sin() * 43758.5453
  return noise - noise.floor()


def sample_hemisphere_direction(width: int, height: int, sample_idx: int, dimension: int) -> np.ndarray:
  """
  Generate random directions in the unit hemisphere using cosine-weighted sampling.

  Args:
    width: Image width
    height: Image height
    sample_idx: Sample index
    dimension: Base dimension index

  Returns:
    Array of shape (height, width, 3) with unit vectors
  """
  # Generate two uniform random variables
  u1 = sample_uniform_1d_batch(width, height, sample_idx, dimension)
  u2 = sample_uniform_1d_batch(width, height, sample_idx, dimension + 1)

  # Cosine-weighted hemisphere sampling (Malley's method)
  r = np.sqrt(u1)
  theta = 2.0 * np.pi * u2

  x = r * np.cos(theta)
  y = r * np.sin(theta)
  z = np.sqrt(np.maximum(0, 1.0 - u1))

  # Stack into (H, W, 3)
  result = np.stack([x, y, z], axis=-1)

  return result.astype(np.float32)
