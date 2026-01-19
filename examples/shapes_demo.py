"""
Demo script showing how to use gtinygrad shape primitives.

This example demonstrates creating various 3D shapes using gtinygrad's
shape generators and manipulating them with helper functions.
"""

import sys
from pathlib import Path

# Add parent directory to path to import gtinygrad
sys.path.insert(0, str(Path(__file__).parent.parent))

from gtinygrad import shapes
from tinygrad.tensor import Tensor


def main():
  print("=" * 60)
  print("gtinygrad Shape Primitives Demo")
  print("=" * 60)

  # Create a cube
  print("\n1. Creating a cube...")
  cube = shapes.create_cube(size=2.0)
  print(f"   Cube has {cube.num_vertices()} vertices and {cube.num_triangles() // 3} triangles")

  # Create a sphere
  print("\n2. Creating a UV sphere...")
  sphere = shapes.create_sphere(radius=1.5, segments=32, rings=16)
  print(f"   Sphere has {sphere.num_vertices()} vertices and {sphere.num_triangles() // 3} triangles")

  # Create an icosphere
  print("\n3. Creating an icosphere...")
  icosphere = shapes.create_icosphere(radius=1.0, subdivisions=2)
  print(f"   Icosphere has {icosphere.num_vertices()} vertices and {icosphere.num_triangles() // 3} triangles")

  # Create planes with different orientations
  print("\n4. Creating planes...")
  plane_xz = shapes.create_plane(width=5.0, height=5.0, orientation="xz")
  plane_xy = shapes.create_plane(width=3.0, height=3.0, orientation="xy")
  plane_yz = shapes.create_plane(width=2.0, height=2.0, orientation="yz")
  print(f"   XZ Plane: {plane_xz.num_vertices()} vertices")
  print(f"   XY Plane: {plane_xy.num_vertices()} vertices")
  print(f"   YZ Plane: {plane_yz.num_vertices()} vertices")

  # Create a tessellated plane
  print("\n5. Creating a tessellated plane...")
  tessellated = shapes.create_plane(width=4.0, height=4.0,
                                     width_segments=8, height_segments=8)
  print(f"   Tessellated plane has {tessellated.num_vertices()} vertices")

  # Compute bounding volumes
  print("\n6. Computing bounding volumes...")
  min_corner, max_corner = shapes.compute_bounding_box(cube)
  print(f"   Cube bounding box:")
  print(f"     Min: {min_corner.tolist()}")
  print(f"     Max: {max_corner.tolist()}")

  center, radius = shapes.compute_bounding_sphere(sphere)
  print(f"   Sphere bounding sphere:")
  print(f"     Center: {center.tolist()}")
  print(f"     Radius: {radius:.3f}")

  # Transform a mesh
  print("\n7. Transforming a mesh...")
  # Create a scale matrix (scale by 2x)
  scale_matrix = Tensor.eye(4) * 2.0
  scale_matrix[3, 3] = 1.0  # Keep homogeneous coordinate as 1
  scaled_cube = shapes.transform_mesh(cube, scale_matrix)
  print(f"   Original cube vertices: {cube.num_vertices()}")
  print(f"   Scaled cube vertices: {scaled_cube.num_vertices()}")

  # Compute scaled bounding box
  min_scaled, max_scaled = shapes.compute_bounding_box(scaled_cube)
  print(f"   Scaled cube bounding box:")
  print(f"     Min: {min_scaled.tolist()}")
  print(f"     Max: {max_scaled.tolist()}")

  # Merge multiple meshes
  print("\n8. Merging meshes...")
  small_sphere = shapes.create_sphere(radius=0.5, segments=8, rings=4)
  merged = shapes.merge_meshes(cube, small_sphere, plane_xz)
  print(f"   Merged mesh has:")
  print(f"     Vertices: {merged.num_vertices()}")
  print(f"     Triangles: {merged.num_triangles() // 3}")

  # Create multiple shapes for a scene
  print("\n9. Creating a scene with multiple shapes...")
  shapes_in_scene = [
    shapes.create_cube(size=1.0),
    shapes.create_sphere(radius=0.5, segments=16, rings=8),
    shapes.create_icosphere(radius=0.7, subdivisions=1),
    shapes.create_plane(width=10.0, height=10.0, width_segments=5, height_segments=5),
  ]

  total_vertices = sum(s.num_vertices() for s in shapes_in_scene)
  total_triangles = sum(s.num_triangles() // 3 for s in shapes_in_scene)

  print(f"   Scene contains {len(shapes_in_scene)} shapes:")
  print(f"     Total vertices: {total_vertices}")
  print(f"     Total triangles: {total_triangles}")

  print("\n" + "=" * 60)
  print("Demo completed successfully!")
  print("=" * 60)


if __name__ == "__main__":
  main()
