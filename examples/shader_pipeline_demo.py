"""
Shader Pipeline Demo for gtinygrad.

This example demonstrates the shader pipeline with TinyJit compilation,
rendering a simple triangle using vertex and fragment shaders.
"""

import sys
from pathlib import Path

# Add parent directory to path to import gtinygrad
sys.path.insert(0, str(Path(__file__).parent.parent))

from gtinygrad import Renderer, shapes, transform
from gtinygrad.shader import vertex_shader, fragment_shader
from tinygrad.tensor import Tensor
from tinygrad.dtype import dtypes
import math


def main():
  print("=" * 70)
  print("gtinygrad Shader Pipeline Demo")
  print("=" * 70)

  # Create a renderer
  print("\n1. Creating renderer (800x600)...")
  renderer = Renderer(width=800, height=600)
  print("   Renderer created with integrated shader pipeline")

  # Set up projection matrix (perspective)
  print("\n2. Setting up projection matrix...")
  fov = 60.0  # degrees
  aspect_ratio = 800.0 / 600.0
  near = 0.1
  far = 100.0
  projection = transform.perspective_projection_matrix(fov, aspect_ratio, near, far)
  renderer.set_projection(projection)
  print(f"   Perspective projection: FOV={fov}°, aspect={aspect_ratio:.2f}")

  # Set up view matrix (camera looking at origin)
  print("\n3. Setting up view matrix...")
  eye = (0.0, 0.0, 5.0)  # Camera position
  target = (0.0, 0.0, 0.0)  # Look at origin
  up = (0.0, 1.0, 0.0)  # Up vector
  view = transform.look_at_matrix(eye, target, up)
  renderer.set_view(view)
  print(f"   Camera at {eye}, looking at {target}")

  # Set light direction
  print("\n4. Setting light direction...")
  light_dir = Tensor([1.0, -1.0, 1.0], dtype=dtypes.float32)
  renderer.set_light_direction(light_dir)
  print(f"   Light direction: [1.0, -1.0, 1.0] (normalized)")

  # Create a simple triangle mesh
  print("\n5. Creating a simple triangle mesh...")
  # Vertex format: [x, y, z, nx, ny, nz, u, v]
  triangle_vertices = [
    # Position          Normal          TexCoord
    [0.0, 1.0, 0.0,     0.0, 0.0, 1.0,  0.5, 1.0],  # Top vertex
    [-1.0, -1.0, 0.0,   0.0, 0.0, 1.0,  0.0, 0.0],  # Bottom left
    [1.0, -1.0, 0.0,    0.0, 0.0, 1.0,  1.0, 0.0],  # Bottom right
  ]
  triangle_indices = [0, 1, 2]

  vertex_buffer = Tensor(triangle_vertices, dtype=dtypes.float32)
  index_buffer = Tensor(triangle_indices, dtype=dtypes.int32)

  from gtinygrad.types import Mesh
  triangle_mesh = Mesh(vertex_buffer, index_buffer, name="Triangle")
  print(f"   Triangle mesh: {triangle_mesh.num_vertices()} vertices, "
        f"{triangle_mesh.num_triangles() // 3} triangle")

  # Create a model matrix (rotate the triangle)
  print("\n6. Creating model transformation...")
  rotation_angle = math.pi / 6  # 30 degrees
  model = transform.rotation_matrix_y(rotation_angle)
  print(f"   Rotation around Y-axis: {math.degrees(rotation_angle):.1f}°")

  # Render the triangle
  print("\n7. Rendering triangle through shader pipeline...")
  print("   [Vertex Shader] Transforming vertices to clip space...")
  print("   [Fragment Shader] Computing pixel colors with lighting...")
  clip_positions, colors = renderer.render_mesh(triangle_mesh, model)
  print("   Rendering complete!")

  # Display results
  print("\n8. Shader Pipeline Results:")
  print("   " + "-" * 66)
  print("   Clip Space Positions (homogeneous coordinates):")
  try:
    clip_data = clip_positions.numpy()
    for i, pos in enumerate(clip_data):
      print(f"     Vertex {i}: [{pos[0]:7.4f}, {pos[1]:7.4f}, {pos[2]:7.4f}, {pos[3]:7.4f}]")
  except ImportError:
    print("     (numpy not available for detailed display)")
    print(f"     Shape: {clip_positions.shape}")

  print("\n   Fragment Colors (RGBA):")
  try:
    color_data = colors.numpy()
    for i, color in enumerate(color_data):
      print(f"     Vertex {i}: [{color[0]:5.3f}, {color[1]:5.3f}, {color[2]:5.3f}, {color[3]:5.3f}]")
  except ImportError:
    print("     (numpy not available for detailed display)")
    print(f"     Shape: {colors.shape}")

  # Test with a cube
  print("\n" + "=" * 70)
  print("Testing with a Cube")
  print("=" * 70)

  print("\n9. Creating a cube...")
  cube = shapes.create_cube(size=1.5)
  print(f"   Cube: {cube.num_vertices()} vertices, {cube.num_triangles() // 3} triangles")

  print("\n10. Rendering cube through shader pipeline...")
  model_cube = transform.model_matrix(
    position=(0.0, 0.0, 0.0),
    rotation=(math.pi / 4, math.pi / 4, 0.0),  # Rotate on X and Y
    scale=(1.0, 1.0, 1.0)
  )
  clip_positions_cube, colors_cube = renderer.render_mesh(cube, model_cube)
  print("    Rendering complete!")

  print(f"\n11. Cube rendering stats:")
  print(f"    Processed {clip_positions_cube.shape[0]} vertices")
  print(f"    Generated {colors_cube.shape[0]} fragment colors")
  print(f"    All operations JIT-compiled with TinyJit for performance")

  # Demonstrate standalone shader functions
  print("\n" + "=" * 70)
  print("Testing Standalone Shader Functions")
  print("=" * 70)

  print("\n12. Using standalone vertex_shader function...")
  mvp = projection @ view @ model
  clip_pos, vert_attrs = vertex_shader(triangle_mesh.vertex_buffer, mvp)
  print(f"    Transformed {clip_pos.shape[0]} vertices")
  print(f"    Generated {vert_attrs.shape[0]} vertex attribute sets")

  print("\n13. Using standalone fragment_shader function...")
  frag_colors = fragment_shader(vert_attrs, light_dir)
  print(f"    Generated {frag_colors.shape[0]} fragment colors")
  try:
    print(f"    Color range: [{frag_colors.min().item():.3f}, {frag_colors.max().item():.3f}]")
  except Exception:
    print(f"    Shape: {frag_colors.shape}")

  # Performance note
  print("\n" + "=" * 70)
  print("Performance Benefits:")
  print("=" * 70)
  print("  - All shader operations are JIT-compiled with TinyJit")
  print("  - First run compiles the kernels (one-time cost)")
  print("  - Subsequent runs use cached compiled kernels")
  print("  - Hardware-accelerated on GPU backends (CUDA, Metal, AMD)")
  print("  - Shader pipeline coordinates vertex -> fragment stages")
  print("=" * 70)

  print("\n" + "=" * 70)
  print("Demo completed successfully!")
  print("=" * 70)


if __name__ == "__main__":
  main()
