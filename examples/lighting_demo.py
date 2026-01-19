#!/usr/bin/env python3
"""
Lighting System Demo for gtinygrad

Demonstrates the Phong lighting model with various light types:
- Point lights with attenuation
- Directional lights
- Ambient lighting
- Specular highlights
"""

from tinygrad.tensor import Tensor
from tinygrad.dtype import dtypes
import gtinygrad
from gtinygrad import Renderer, shapes, PointLight, DirectionalLight, AmbientLight


def create_rotation_matrix(angle_degrees: float, axis: str = 'y') -> Tensor:
  """Create a rotation matrix around the specified axis."""
  import math
  angle = math.radians(angle_degrees)
  cos_a = math.cos(angle)
  sin_a = math.sin(angle)

  if axis == 'x':
    rotation = [
      [1.0, 0.0, 0.0, 0.0],
      [0.0, cos_a, -sin_a, 0.0],
      [0.0, sin_a, cos_a, 0.0],
      [0.0, 0.0, 0.0, 1.0]
    ]
  elif axis == 'y':
    rotation = [
      [cos_a, 0.0, sin_a, 0.0],
      [0.0, 1.0, 0.0, 0.0],
      [-sin_a, 0.0, cos_a, 0.0],
      [0.0, 0.0, 0.0, 1.0]
    ]
  else:  # z
    rotation = [
      [cos_a, -sin_a, 0.0, 0.0],
      [sin_a, cos_a, 0.0, 0.0],
      [0.0, 0.0, 1.0, 0.0],
      [0.0, 0.0, 0.0, 1.0]
    ]

  return Tensor(rotation, dtype=dtypes.float32)


def demo_sphere_with_point_light():
  """Demonstrate a sphere lit by a point light."""
  print("\n=== Demo 1: Sphere with Point Light ===")

  # Create renderer
  renderer = Renderer(width=800, height=600)

  # Create a sphere
  sphere = shapes.create_sphere(radius=1.0, segments=32, rings=16)
  print(f"Sphere: {sphere.num_vertices()} vertices, {sphere.num_triangles()} triangles")

  # Set up camera
  renderer.set_camera_position((0.0, 0.0, 5.0))

  # Add a point light to the right and above
  point_light = PointLight(
    position=(3.0, 2.0, 3.0),
    color=(1.0, 0.9, 0.8),  # Warm white light
    intensity=1.5,
    attenuation=(1.0, 0.09, 0.032)  # Realistic attenuation
  )
  renderer.add_point_light(point_light)

  # Set ambient light
  renderer.set_ambient_light(AmbientLight(
    color=(0.3, 0.3, 0.4),  # Cool ambient
    intensity=0.2
  ))

  # Render the sphere with blue material
  print("Rendering sphere with point light...")
  clip_positions, colors = renderer.render_mesh_with_lighting(
    sphere,
    base_color=(0.2, 0.4, 0.8)  # Blue material
  )

  print(f"Rendered {colors.shape[0]} fragments")
  print(f"Output shape: {colors.shape}")


def demo_cube_with_directional_light():
  """Demonstrate a cube lit by a directional light (like sunlight)."""
  print("\n=== Demo 2: Cube with Directional Light ===")

  # Create renderer
  renderer = Renderer(width=800, height=600)

  # Create a cube
  cube = shapes.create_cube(size=2.0)
  print(f"Cube: {cube.num_vertices()} vertices, {cube.num_triangles()} triangles")

  # Set up camera
  renderer.set_camera_position((3.0, 3.0, 5.0))

  # Add a directional light (like sun from upper right)
  dir_light = DirectionalLight(
    direction=(1.0, -1.0, -0.5),  # Direction from upper right
    color=(1.0, 1.0, 0.9),  # Slightly warm white
    intensity=1.0
  )
  renderer.add_directional_light(dir_light)

  # Set ambient light
  renderer.set_ambient_light(AmbientLight(
    color=(0.5, 0.5, 0.6),  # Sky-like ambient
    intensity=0.15
  ))

  # Rotate the cube slightly for better visibility
  rotation = create_rotation_matrix(30.0, 'y')

  # Render the cube with red material
  print("Rendering cube with directional light...")
  clip_positions, colors = renderer.render_mesh_with_lighting(
    cube,
    model_matrix=rotation,
    base_color=(0.8, 0.2, 0.2)  # Red material
  )

  print(f"Rendered {colors.shape[0]} fragments")
  print(f"Output shape: {colors.shape}")


def demo_multiple_lights():
  """Demonstrate a scene with both point and directional lights."""
  print("\n=== Demo 3: Multiple Lights ===")

  # Create renderer
  renderer = Renderer(width=800, height=600)

  # Create a sphere
  sphere = shapes.create_sphere(radius=1.5, segments=32, rings=16)

  # Set up camera
  renderer.set_camera_position((0.0, 2.0, 6.0))

  # Add multiple lights
  # Key light (main light from front-right)
  key_light = PointLight(
    position=(4.0, 3.0, 4.0),
    color=(1.0, 0.95, 0.9),
    intensity=1.8,
    attenuation=(1.0, 0.07, 0.017)
  )
  renderer.add_point_light(key_light)

  # Fill light (directional from opposite side)
  fill_light = DirectionalLight(
    direction=(-1.0, 0.5, 0.0),
    color=(0.6, 0.7, 1.0),  # Cool fill light
    intensity=0.5
  )
  renderer.add_directional_light(fill_light)

  # Ambient light
  renderer.set_ambient_light(AmbientLight(
    color=(0.4, 0.4, 0.5),
    intensity=0.1
  ))

  # Render with green material
  print("Rendering sphere with multiple lights...")
  clip_positions, colors = renderer.render_mesh_with_lighting(
    sphere,
    base_color=(0.3, 0.8, 0.3)  # Green material
  )

  print(f"Rendered {colors.shape[0]} fragments")
  print(f"Output shape: {colors.shape}")


def demo_different_materials():
  """Demonstrate different material colors with the same lighting."""
  print("\n=== Demo 4: Different Materials ===")

  # Create renderer
  renderer = Renderer(width=800, height=600)

  # Create shapes
  sphere1 = shapes.create_sphere(radius=0.8, segments=24, rings=12)
  sphere2 = shapes.create_sphere(radius=0.8, segments=24, rings=12)
  sphere3 = shapes.create_sphere(radius=0.8, segments=24, rings=12)

  # Set up camera
  renderer.set_camera_position((0.0, 0.0, 8.0))

  # Add a single point light
  point_light = PointLight(
    position=(2.0, 3.0, 5.0),
    color=(1.0, 1.0, 1.0),
    intensity=2.0
  )
  renderer.add_point_light(point_light)

  # Set ambient
  renderer.set_ambient_light(AmbientLight(intensity=0.15))

  # Create translation matrices for positioning spheres
  def create_translation(x, y, z):
    matrix = [
      [1.0, 0.0, 0.0, x],
      [0.0, 1.0, 0.0, y],
      [0.0, 0.0, 1.0, z],
      [0.0, 0.0, 0.0, 1.0]
    ]
    return Tensor(matrix, dtype=dtypes.float32)

  # Render three spheres with different materials
  materials = [
    ("Red Metal", (0.9, 0.1, 0.1), -2.5),
    ("Gold", (0.9, 0.7, 0.2), 0.0),
    ("Blue Plastic", (0.1, 0.3, 0.9), 2.5)
  ]

  for name, color, x_pos in materials:
    print(f"\nRendering {name} sphere...")
    clip_positions, colors = renderer.render_mesh_with_lighting(
      sphere1,
      model_matrix=create_translation(x_pos, 0.0, 0.0),
      base_color=color
    )
    print(f"  Output shape: {colors.shape}")


def demo_lighting_comparison():
  """Compare basic lighting vs Phong lighting."""
  print("\n=== Demo 5: Lighting Model Comparison ===")

  renderer = Renderer(width=800, height=600)
  sphere = shapes.create_sphere(radius=1.0, segments=32, rings=16)

  # Set up camera
  renderer.set_camera_position((0.0, 0.0, 5.0))

  # Test 1: Basic lighting (legacy method)
  print("\nBasic diffuse lighting:")
  clip_positions, colors_basic = renderer.render_mesh(sphere)
  print(f"  Output shape: {colors_basic.shape}")

  # Test 2: Phong lighting with all components
  print("\nPhong lighting (ambient + diffuse + specular):")
  renderer.clear_lights()
  renderer.add_point_light(PointLight(
    position=(3.0, 3.0, 3.0),
    color=(1.0, 1.0, 1.0),
    intensity=2.0
  ))
  renderer.set_ambient_light(AmbientLight(intensity=0.2))

  clip_positions, colors_phong = renderer.render_mesh_with_lighting(
    sphere,
    base_color=(0.8, 0.8, 0.8)
  )
  print(f"  Output shape: {colors_phong.shape}")

  # The Phong lighting should have brighter highlights due to specular component
  print("\nPhong lighting adds specular highlights for more realistic rendering!")


def main():
  """Run all lighting demos."""
  print("=" * 60)
  print("gtinygrad Lighting System Demonstration")
  print("=" * 60)

  try:
    demo_sphere_with_point_light()
    demo_cube_with_directional_light()
    demo_multiple_lights()
    demo_different_materials()
    demo_lighting_comparison()

    print("\n" + "=" * 60)
    print("All lighting demos completed successfully!")
    print("=" * 60)

  except Exception as e:
    print(f"\nError during demo: {e}")
    import traceback
    traceback.print_exc()


if __name__ == "__main__":
  main()
