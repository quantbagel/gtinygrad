"""Tensor-friendly RNG helpers."""

from tinygrad.tensor import Tensor


def sample_uniform_tensor(width: int, height: int, sample_seed: Tensor, dimension: int) -> Tensor:
  """
  Generate 1D uniform random samples for all pixels using tensor ops.

  Args:
    width: Image width
    height: Image height
    sample_seed: Tensor seed (scalar or batch)
    dimension: Dimension index

  Returns:
    Tensor of shape (height, width) or (batch, height, width) with random values in [0, 1)
  """
  y_coords = Tensor.arange(height).reshape(height, 1).expand(height, width)
  x_coords = Tensor.arange(width).reshape(1, width).expand(height, width)
  base = x_coords + y_coords * 57 + dimension * 17
  if sample_seed.ndim > 0:
    base = base.reshape((1,) * sample_seed.ndim + base.shape)
  seed = (base + sample_seed.reshape(sample_seed.shape + (1, 1)) * 131).float()
  noise = seed.sin() * 43758.5453
  return noise - noise.floor()
