#!/usr/bin/env python3
"""
Test suite for gtinygrad lighting system.

Tests the lighting classes and Phong lighting implementation.
"""

import pytest
from tinygrad.tensor import Tensor
from tinygrad.dtype import dtypes

from gtinygrad.lighting import (
  PointLight,
  DirectionalLight,
  AmbientLight,
  phong_lighting,
  simple_diffuse_lighting
)
from gtinygrad import Renderer, shapes


class TestLightClasses:
  """Test light class constructors and tensor conversions."""

  def test_point_light_creation(self):
    """Test PointLight creation and default values."""
    light = PointLight(position=(1.0, 2.0, 3.0))
    assert light.position == (1.0, 2.0, 3.0)
    assert light.color == (1.0, 1.0, 1.0)
    assert light.intensity == 1.0
    assert light.attenuation == (1.0, 0.09, 0.032)

  def test_point_light_custom_values(self):
    """Test PointLight with custom values."""
    light = PointLight(
      position=(5.0, 10.0, -2.0),
      color=(1.0, 0.5, 0.0),
      intensity=2.5,
      attenuation=(1.0, 0.1, 0.01)
    )
    assert light.position == (5.0, 10.0, -2.0)
    assert light.color == (1.0, 0.5, 0.0)
    assert light.intensity == 2.5
    assert light.attenuation == (1.0, 0.1, 0.01)

  def test_point_light_to_tensor(self):
    """Test PointLight tensor conversion."""
    light = PointLight(position=(1.0, 2.0, 3.0))
    pos_tensor = light.to_tensor_position()
    assert pos_tensor.shape == (3,)
    assert pos_tensor.dtype == dtypes.float32

    color_tensor = light.to_tensor_color()
    assert color_tensor.shape == (3,)

    intensity_tensor = light.get_intensity_tensor()
    assert intensity_tensor.shape == (1,)

    att_tensor = light.get_attenuation_tensor()
    assert att_tensor.shape == (3,)

  def test_directional_light_creation(self):
    """Test DirectionalLight creation."""
    light = DirectionalLight(direction=(0.0, -1.0, 0.0))
    assert light.direction == (0.0, -1.0, 0.0)
    assert light.color == (1.0, 1.0, 1.0)
    assert light.intensity == 1.0

  def test_directional_light_normalization(self):
    """Test that DirectionalLight normalizes direction."""
    light = DirectionalLight(direction=(3.0, 4.0, 0.0))  # Length = 5
    dir_tensor = light.to_tensor_direction()
    # Check that direction is normalized
    length_squared = (dir_tensor * dir_tensor).sum().numpy().item()
    assert abs(length_squared - 1.0) < 1e-5, "Direction should be normalized"

  def test_ambient_light_creation(self):
    """Test AmbientLight creation."""
    light = AmbientLight()
    assert light.color == (1.0, 1.0, 1.0)
    assert light.intensity == 0.2

  def test_ambient_light_custom(self):
    """Test AmbientLight with custom values."""
    light = AmbientLight(color=(0.5, 0.6, 0.7), intensity=0.3)
    assert light.color == (0.5, 0.6, 0.7)
    assert light.intensity == 0.3


class TestLightingFunctions:
  """Test lighting calculation functions."""

  def test_simple_diffuse_lighting(self):
    """Test simple diffuse lighting calculation."""
    # Create a simple normal pointing up
    normals = Tensor([[0.0, 1.0, 0.0]], dtype=dtypes.float32)

    # Light from above
    light_direction = Tensor([0.0, -1.0, 0.0], dtype=dtypes.float32)
    light_color = Tensor([1.0, 1.0, 1.0], dtype=dtypes.float32)
    ambient_strength = Tensor([0.2], dtype=dtypes.float32)

    result = simple_diffuse_lighting(
      normals,
      light_direction,
      light_color,
      ambient_strength
    )

    assert result.shape == (1, 3)
    # Should be well-lit (ambient + full diffuse)
    assert result.numpy()[0, 0] > 0.5

  def test_phong_lighting_basic(self):
    """Test basic Phong lighting with point light."""
    # Create a simple fragment at origin
    positions = Tensor([[0.0, 0.0, 0.0]], dtype=dtypes.float32)
    normals = Tensor([[0.0, 0.0, 1.0]], dtype=dtypes.float32)  # Facing forward

    # Point light in front
    point_light = PointLight(
      position=(0.0, 0.0, 2.0),
      color=(1.0, 1.0, 1.0),
      intensity=1.0
    )

    result = phong_lighting(
      positions=positions,
      normals=normals,
      view_position=(0.0, 0.0, 5.0),
      point_lights=[point_light]
    )

    assert result.shape == (1, 3)
    # Result should be positive (lit)
    assert result.numpy().min() >= 0.0
    assert result.numpy().max() <= 1.0

  def test_phong_lighting_directional(self):
    """Test Phong lighting with directional light."""
    positions = Tensor([[0.0, 0.0, 0.0]], dtype=dtypes.float32)
    normals = Tensor([[0.0, 1.0, 0.0]], dtype=dtypes.float32)  # Facing up

    # Directional light from above
    dir_light = DirectionalLight(
      direction=(0.0, -1.0, 0.0),
      color=(1.0, 1.0, 1.0),
      intensity=1.0
    )

    result = phong_lighting(
      positions=positions,
      normals=normals,
      view_position=(0.0, 5.0, 0.0),
      directional_lights=[dir_light]
    )

    assert result.shape == (1, 3)
    # Should be well-lit
    assert result.numpy().mean() > 0.3

  def test_phong_lighting_multiple_fragments(self):
    """Test Phong lighting with multiple fragments."""
    # Multiple fragments
    positions = Tensor([
      [0.0, 0.0, 0.0],
      [1.0, 0.0, 0.0],
      [0.0, 1.0, 0.0],
    ], dtype=dtypes.float32)

    normals = Tensor([
      [0.0, 0.0, 1.0],
      [0.0, 0.0, 1.0],
      [0.0, 0.0, 1.0],
    ], dtype=dtypes.float32)

    point_light = PointLight(position=(0.0, 0.0, 2.0))

    result = phong_lighting(
      positions=positions,
      normals=normals,
      view_position=(0.0, 0.0, 5.0),
      point_lights=[point_light]
    )

    assert result.shape == (3, 3)
    # All results should be in valid range
    assert result.numpy().min() >= 0.0
    assert result.numpy().max() <= 1.0


class TestRendererLighting:
  """Test lighting integration with renderer."""

  def test_renderer_light_management(self):
    """Test adding and removing lights from renderer."""
    renderer = Renderer(width=800, height=600)

    # Initially should have default ambient light
    assert renderer.get_ambient_light() is not None

    # Add point light
    point_light = PointLight(position=(1.0, 2.0, 3.0))
    renderer.add_point_light(point_light)
    assert len(renderer.get_point_lights()) == 1

    # Add directional light
    dir_light = DirectionalLight(direction=(0.0, -1.0, 0.0))
    renderer.add_directional_light(dir_light)
    assert len(renderer.get_directional_lights()) == 1

    # Clear lights
    renderer.clear_lights()
    assert len(renderer.get_point_lights()) == 0
    assert len(renderer.get_directional_lights()) == 0

  def test_renderer_camera_position(self):
    """Test setting camera position for lighting."""
    renderer = Renderer()

    # Default position
    assert renderer._camera_position == (0.0, 0.0, 5.0)

    # Set custom position
    renderer.set_camera_position((1.0, 2.0, 3.0))
    assert renderer._camera_position == (1.0, 2.0, 3.0)

  def test_render_mesh_with_lighting(self):
    """Test rendering a mesh with lighting."""
    renderer = Renderer(width=800, height=600)

    # Create a simple sphere
    sphere = shapes.create_sphere(radius=1.0, segments=16, rings=8)

    # Add a point light
    renderer.add_point_light(PointLight(
      position=(2.0, 2.0, 2.0),
      intensity=1.5
    ))

    # Render with lighting
    clip_positions, colors = renderer.render_mesh_with_lighting(
      sphere,
      base_color=(0.8, 0.2, 0.2)
    )

    # Check output shape
    assert clip_positions.shape[0] == sphere.num_vertices()
    assert colors.shape[0] == sphere.num_vertices()
    assert colors.shape[1] == 4  # RGBA

    # Check color values are in valid range
    colors_np = colors.numpy()
    assert colors_np.min() >= 0.0
    assert colors_np.max() <= 1.0

  def test_render_comparison_basic_vs_phong(self):
    """Compare basic rendering vs Phong lighting rendering."""
    renderer = Renderer()
    cube = shapes.create_cube(size=1.0)

    # Basic rendering
    _, colors_basic = renderer.render_mesh(cube)

    # Phong rendering
    renderer.add_point_light(PointLight(position=(2.0, 2.0, 2.0)))
    _, colors_phong = renderer.render_mesh_with_lighting(cube)

    # Both should produce valid output
    assert colors_basic.shape == colors_phong.shape
    assert colors_basic.numpy().min() >= 0.0
    assert colors_phong.numpy().min() >= 0.0


class TestMaterialProperties:
  """Test material property handling in lighting."""

  def test_different_base_colors(self):
    """Test rendering with different base colors."""
    renderer = Renderer()
    sphere = shapes.create_sphere(radius=1.0, segments=16, rings=8)
    renderer.add_point_light(PointLight(position=(2.0, 2.0, 2.0)))

    colors_to_test = [
      (1.0, 0.0, 0.0),  # Red
      (0.0, 1.0, 0.0),  # Green
      (0.0, 0.0, 1.0),  # Blue
      (1.0, 1.0, 1.0),  # White
      (0.5, 0.5, 0.5),  # Gray
    ]

    for base_color in colors_to_test:
      _, colors = renderer.render_mesh_with_lighting(
        sphere,
        base_color=base_color
      )
      # Check output is valid
      assert colors.shape[1] == 4
      assert colors.numpy().min() >= 0.0
      assert colors.numpy().max() <= 1.0


def run_tests():
  """Run all tests manually."""
  print("Running gtinygrad lighting tests...\n")

  test_classes = [
    TestLightClasses,
    TestLightingFunctions,
    TestRendererLighting,
    TestMaterialProperties
  ]

  for test_class in test_classes:
    print(f"\n{test_class.__name__}:")
    instance = test_class()
    methods = [m for m in dir(instance) if m.startswith('test_')]

    for method_name in methods:
      try:
        method = getattr(instance, method_name)
        method()
        print(f"  ✓ {method_name}")
      except Exception as e:
        print(f"  ✗ {method_name}: {e}")

  print("\nTests complete!")


if __name__ == "__main__":
  # Try to use pytest if available, otherwise run manually
  try:
    import sys
    pytest.main([__file__, "-v"])
  except ImportError:
    print("pytest not available, running tests manually...")
    run_tests()
