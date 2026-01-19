#!/usr/bin/env python3
"""
Simple gtinygrad 3D Rendering Demo

A minimal demo that showcases:
- Rotating cube and sphere
- Camera positioning
- Shader-based lighting
- TinyJit-accelerated rendering

This version doesn't require PIL or pygame and just demonstrates
the rendering pipeline is working.
"""

import math
from tinygrad.tensor import Tensor
from tinygrad.dtype import dtypes

# Import gtinygrad components
from gtinygrad.shapes import create_cube, create_sphere
from gtinygrad.camera import Camera
from gtinygrad.renderer import Renderer
from gtinygrad.transform import (
    rotation_matrix_y,
    rotation_matrix_x,
    rotation_matrix_z,
    translation_matrix,
)


def render_frame(renderer, camera, cube, sphere, time):
    """Render a single frame with rotating objects."""
    # Clear the render target
    renderer.clear(color=(0.1, 0.1, 0.2, 1.0))

    # Set camera matrices
    renderer.set_view(camera.get_view_matrix())
    renderer.set_projection(camera.get_projection_matrix())

    # Set light direction
    light_dir = Tensor([0.5, -0.7, 0.5], dtype=dtypes.float32)
    renderer.set_light_direction(light_dir)

    # Render cube (left side) - rotating on Y and X axes
    rot_y = time * 1.0
    rot_x = time * 0.5
    rot_mat_x = rotation_matrix_x(rot_x)
    rot_mat_y = rotation_matrix_y(rot_y)
    rotation = rot_mat_y @ rot_mat_x
    translation = translation_matrix(-2.0, 0.0, 0.0)
    model_mat = translation @ rotation
    renderer.render_mesh(cube, model_mat)

    # Render sphere (right side) - rotating on Y axis
    rot_y = time * 0.8
    rot_mat_y = rotation_matrix_y(rot_y)
    translation = translation_matrix(2.0, 0.0, 0.0)
    model_mat = translation @ rot_mat_y
    renderer.render_mesh(sphere, model_mat)

    # Render small cube on top - rotating on all axes
    small_cube = create_cube(size=0.5)
    rot_y = time * 1.5
    rot_x = time * 1.2
    rot_z = time * 0.9
    rot_mat_x = rotation_matrix_x(rot_x)
    rot_mat_y = rotation_matrix_y(rot_y)
    rot_mat_z = rotation_matrix_z(rot_z)
    rotation = rot_mat_z @ rot_mat_y @ rot_mat_x
    translation = translation_matrix(0.0, 2.0, 0.0)
    model_mat = translation @ rotation
    renderer.render_mesh(small_cube, model_mat)

    # Get the rendered output
    return renderer.get_output()


def main():
    """Run the simple demo."""
    print("gtinygrad 3D Rendering Demo - Simple Version")
    print("=" * 50)

    # Create renderer
    width, height = 800, 600
    renderer = Renderer(width=width, height=height)
    print(f"Renderer created: {width}x{height}")

    # Create camera
    camera = Camera(
        position=(0.0, 2.0, 8.0),
        rotation=(0.0, 0.0, 0.0),
        fov=45.0,
        aspect_ratio=width / height,
        near=0.1,
        far=100.0
    )
    camera.look_at((0.0, 0.0, 0.0))
    print(f"Camera created at position {camera.position.tolist()}")

    # Create shapes
    print("\nCreating shapes...")
    cube = create_cube(size=1.0)
    print(f"  Cube: {cube.num_vertices()} vertices, {cube.num_triangles()} triangles")

    sphere = create_sphere(radius=0.8, segments=32, rings=16)
    print(f"  Sphere: {sphere.num_vertices()} vertices, {sphere.num_triangles()} triangles")

    # Render a few frames to test the pipeline
    print("\nRendering test frames...")
    num_test_frames = 5

    for i in range(num_test_frames):
        time = (i / 30.0) * math.pi  # Time in radians
        output = render_frame(renderer, camera, cube, sphere, time)

        print(f"  Frame {i+1}/{num_test_frames}: output shape = {output.shape}")

    print("\nRendering pipeline test complete!")
    print("\nThe demo successfully:")
    print("  - Created 3D shapes (cube and sphere)")
    print("  - Set up a camera with proper view/projection matrices")
    print("  - Applied rotation transformations")
    print("  - Rendered frames using TinyJit-accelerated shaders")
    print("  - Used lighting in the shader pipeline")
    print("\nTo save output as images/GIF, run the full demo.py with PIL installed:")
    print("  pip install Pillow")
    print("  python3 examples/demo.py --frames 60")


if __name__ == "__main__":
    main()
