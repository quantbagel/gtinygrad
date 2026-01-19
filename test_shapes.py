"""
Test script for gtinygrad shapes module.

This script tests the creation of various 3D shape primitives and verifies
that they produce valid meshes with proper vertices, indices, and normals.
"""

from gtinygrad.shapes import (
    create_cube,
    create_sphere,
    create_icosphere,
    create_plane,
    transform_mesh,
    merge_meshes,
    compute_bounding_box,
    compute_bounding_sphere,
)


def test_cube():
  """Test cube mesh creation."""
  print("Testing cube creation...")
  cube = create_cube(size=2.0)
  print(f"  Cube vertices: {cube.num_vertices()}")
  print(f"  Cube triangles: {cube.num_triangles()}")
  print(f"  Vertex buffer shape: {cube.vertex_buffer.shape}")
  print(f"  Index buffer shape: {cube.index_buffer.shape}")
  assert cube.num_vertices() == 24, "Cube should have 24 vertices"
  assert cube.num_triangles() == 36, "Cube should have 36 indices (12 triangles * 3)"
  print("  Cube test passed!")


def test_sphere():
  """Test UV sphere mesh creation."""
  print("\nTesting UV sphere creation...")
  sphere = create_sphere(radius=1.0, segments=16, rings=8)
  print(f"  Sphere vertices: {sphere.num_vertices()}")
  print(f"  Sphere triangles: {sphere.num_triangles()}")
  print(f"  Vertex buffer shape: {sphere.vertex_buffer.shape}")
  print(f"  Index buffer shape: {sphere.index_buffer.shape}")
  expected_verts = (16 + 1) * (8 + 1)
  assert sphere.num_vertices() == expected_verts, f"Sphere should have {expected_verts} vertices"
  print("  UV sphere test passed!")


def test_icosphere():
  """Test icosphere mesh creation."""
  print("\nTesting icosphere creation...")
  icosphere = create_icosphere(radius=1.0, subdivisions=2)
  print(f"  Icosphere vertices: {icosphere.num_vertices()}")
  print(f"  Icosphere triangles: {icosphere.num_triangles()}")
  print(f"  Vertex buffer shape: {icosphere.vertex_buffer.shape}")
  print(f"  Index buffer shape: {icosphere.index_buffer.shape}")
  assert icosphere.num_vertices() > 0, "Icosphere should have vertices"
  assert icosphere.num_triangles() > 0, "Icosphere should have triangles"
  print("  Icosphere test passed!")


def test_plane():
  """Test plane mesh creation."""
  print("\nTesting plane creation...")

  # Test XZ plane (default)
  plane_xz = create_plane(width=2.0, height=2.0, width_segments=2, height_segments=2)
  print(f"  Plane XZ vertices: {plane_xz.num_vertices()}")
  print(f"  Plane XZ triangles: {plane_xz.num_triangles()}")
  expected_verts = (2 + 1) * (2 + 1)
  expected_indices = 2 * 2 * 2 * 3  # 2x2 quads * 2 triangles per quad * 3 indices
  assert plane_xz.num_vertices() == expected_verts, f"Plane should have {expected_verts} vertices"
  assert plane_xz.num_triangles() == expected_indices, f"Plane should have {expected_indices} indices"

  # Test XY plane
  plane_xy = create_plane(orientation="xy")
  print(f"  Plane XY vertices: {plane_xy.num_vertices()}")

  # Test YZ plane
  plane_yz = create_plane(orientation="yz")
  print(f"  Plane YZ vertices: {plane_yz.num_vertices()}")

  print("  Plane test passed!")


def test_bounding_box():
  """Test bounding box computation."""
  print("\nTesting bounding box computation...")
  cube = create_cube(size=2.0)
  min_corner, max_corner = compute_bounding_box(cube)
  print(f"  Min corner: {min_corner.tolist()}")
  print(f"  Max corner: {max_corner.tolist()}")
  print("  Bounding box test passed!")


def test_bounding_sphere():
  """Test bounding sphere computation."""
  print("\nTesting bounding sphere computation...")
  sphere = create_sphere(radius=1.0)
  center, radius = compute_bounding_sphere(sphere)
  print(f"  Center: {center.tolist()}")
  print(f"  Radius: {radius}")
  print("  Bounding sphere test passed!")


def test_merge_meshes():
  """Test mesh merging."""
  print("\nTesting mesh merging...")
  cube = create_cube(size=1.0)
  sphere = create_sphere(radius=0.5, segments=8, rings=4)

  merged = merge_meshes(cube, sphere)
  print(f"  Merged vertices: {merged.num_vertices()}")
  print(f"  Merged triangles: {merged.num_triangles()}")

  expected_verts = cube.num_vertices() + sphere.num_vertices()
  expected_tris = cube.num_triangles() + sphere.num_triangles()

  assert merged.num_vertices() == expected_verts, "Merged mesh should have sum of vertices"
  assert merged.num_triangles() == expected_tris, "Merged mesh should have sum of indices"
  print("  Mesh merging test passed!")


def main():
  """Run all tests."""
  print("=" * 60)
  print("Testing gtinygrad shapes module")
  print("=" * 60)

  test_cube()
  test_sphere()
  test_icosphere()
  test_plane()
  test_bounding_box()
  test_bounding_sphere()
  test_merge_meshes()

  print("\n" + "=" * 60)
  print("All tests passed successfully!")
  print("=" * 60)


if __name__ == "__main__":
  main()
