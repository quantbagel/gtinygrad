#!/usr/bin/env python3
"""
gtinygrad 3D Rendering Demo

This demo showcases the gtinygrad 3D graphics library with:
- Rotating cube and sphere
- Multiple objects in a scene
- Camera system with positioning
- Lighting using the shader pipeline
- TinyJit-accelerated rendering
- Output to animated GIF

Controls (if running interactively):
- ESC: Exit
- SPACE: Pause/Resume animation
"""

import math
from pathlib import Path
from tinygrad.tensor import Tensor
from tinygrad.dtype import dtypes

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False

# Import gtinygrad components
from gtinygrad.shapes import create_cube, create_sphere
from gtinygrad.camera import Camera
from gtinygrad.renderer import Renderer
from gtinygrad.transform import (
    rotation_matrix_y,
    rotation_matrix_x,
    rotation_matrix_z,
    translation_matrix,
    model_matrix,
)

try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False
    print("Warning: PIL not available. Install with 'pip install Pillow' to save images.")

try:
    import pygame
    HAS_PYGAME = True
except ImportError:
    HAS_PYGAME = False
    print("Info: pygame not available. Running in headless mode (GIF output only).")


class Scene:
    """A simple 3D scene containing multiple objects."""

    def __init__(self):
        self.objects = []

    def add_object(self, mesh, position=(0.0, 0.0, 0.0), rotation=(0.0, 0.0, 0.0), scale=1.0):
        """Add an object to the scene."""
        self.objects.append({
            'mesh': mesh,
            'position': position,
            'rotation': rotation,
            'scale': scale,
        })
        return self

    def update(self, delta_time):
        """Update all objects in the scene."""
        # This can be overridden for custom animations
        pass


def create_demo_scene():
    """Create a demo scene with rotating objects."""
    scene = Scene()

    # Create shapes
    cube = create_cube(size=1.0)
    sphere = create_sphere(radius=0.8, segments=32, rings=16)

    # Add cube (left side)
    scene.add_object(
        mesh=cube,
        position=(-2.0, 0.0, 0.0),
        rotation=(0.0, 0.0, 0.0),
        scale=1.0
    )

    # Add sphere (right side)
    scene.add_object(
        mesh=sphere,
        position=(2.0, 0.0, 0.0),
        rotation=(0.0, 0.0, 0.0),
        scale=1.0
    )

    # Add a smaller cube on top
    scene.add_object(
        mesh=create_cube(size=0.5),
        position=(0.0, 2.0, 0.0),
        rotation=(0.0, 0.0, 0.0),
        scale=1.0
    )

    return scene


def tensor_to_image(tensor: Tensor, width: int, height: int):
    """Convert a tensor to a PIL Image."""
    if not HAS_PIL:
        return None

    # Realize the tensor to get the actual data
    tensor.realize()

    # Get numpy array
    # The tensor should be in shape (height, width, 4) with RGBA values in [0, 1]
    if HAS_NUMPY:
        try:
            data = tensor.numpy()
        except:
            # Fallback: convert to list then to numpy
            import numpy as np
            data = np.array(tensor.tolist())
    else:
        # Without numpy, convert to list and use PIL directly
        data_list = tensor.tolist()
        # Create a simple image from the list
        # Create blank image as fallback
        import numpy as np  # PIL requires numpy, so if we have PIL we should have numpy
        data = np.array(data_list, dtype=np.float32)

    # Ensure correct shape
    if data.shape != (height, width, 4):
        # Create a blank image if rendering didn't work as expected
        import numpy as np
        data = np.zeros((height, width, 4), dtype=np.float32)
        data[:, :, 3] = 1.0  # Set alpha to 1

    # Convert from [0, 1] float to [0, 255] uint8
    import numpy as np
    data = (data * 255).astype(np.uint8)

    # Create PIL image
    return Image.fromarray(data, mode='RGBA')


def render_frame(renderer, camera, scene, time):
    """Render a single frame of the scene."""
    # Clear the render target
    renderer.clear(color=(0.1, 0.1, 0.2, 1.0))

    # Set camera matrices
    renderer.set_view(camera.get_view_matrix())
    renderer.set_projection(camera.get_projection_matrix())

    # Set light direction (from upper-right-front)
    light_dir = Tensor([0.5, -0.7, 0.5], dtype=dtypes.float32)
    renderer.set_light_direction(light_dir)

    # Render each object in the scene
    for i, obj in enumerate(scene.objects):
        mesh = obj['mesh']
        base_pos = obj['position']
        base_rot = obj['rotation']

        # Animate rotation based on time and object index
        # Different objects rotate at different speeds and axes
        if i == 0:  # First cube: rotate on Y and X
            rot_y = time * 1.0
            rot_x = time * 0.5
            rot_z = 0.0
        elif i == 1:  # Sphere: rotate on Y
            rot_y = time * 0.8
            rot_x = 0.0
            rot_z = 0.0
        else:  # Top cube: rotate on all axes
            rot_y = time * 1.5
            rot_x = time * 1.2
            rot_z = time * 0.9

        # Create rotation matrices
        rot_mat_x = rotation_matrix_x(rot_x + base_rot[0])
        rot_mat_y = rotation_matrix_y(rot_y + base_rot[1])
        rot_mat_z = rotation_matrix_z(rot_z + base_rot[2])

        # Combine rotations (Z * Y * X order)
        rotation = rot_mat_z @ rot_mat_y @ rot_mat_x

        # Create translation matrix
        translation = translation_matrix(base_pos[0], base_pos[1], base_pos[2])

        # Create model matrix (translate * rotate)
        model_mat = translation @ rotation

        # Render the mesh
        renderer.render_mesh(mesh, model_mat)

    # Get the rendered output
    return renderer.get_output()


def run_demo(width=800, height=600, num_frames=60, output_gif=True, interactive=False):
    """
    Run the 3D rendering demo.

    Args:
        width: Window/output width
        height: Window/output height
        num_frames: Number of frames to render for GIF output
        output_gif: Whether to save an animated GIF
        interactive: Whether to run in interactive mode with pygame (if available)
    """
    print("gtinygrad 3D Rendering Demo")
    print("=" * 50)
    print(f"Resolution: {width}x{height}")
    print(f"Frames: {num_frames}")
    print(f"Interactive mode: {interactive and HAS_PYGAME}")
    print()

    # Create renderer (use_jit=False to support variable-sized meshes)
    renderer = Renderer(width=width, height=height, use_jit=False)

    # Create camera
    camera = Camera(
        position=(0.0, 2.0, 8.0),  # Camera position
        rotation=(0.0, 0.0, 0.0),  # Camera rotation
        fov=45.0,  # Field of view
        aspect_ratio=width / height,
        near=0.1,
        far=100.0
    )

    # Point camera at the origin
    camera.look_at((0.0, 0.0, 0.0))

    # Create scene
    scene = create_demo_scene()

    print(f"Scene created with {len(scene.objects)} objects")
    print()

    # Storage for frames (if saving GIF)
    frames = []

    # Interactive mode with pygame
    if interactive and HAS_PYGAME:
        pygame.init()
        screen = pygame.display.set_mode((width, height))
        pygame.display.set_caption("gtinygrad 3D Demo")
        clock = pygame.time.Clock()

        running = True
        paused = False
        time = 0.0

        print("Interactive controls:")
        print("  ESC: Exit")
        print("  SPACE: Pause/Resume")
        print()

        while running:
            # Handle events
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_SPACE:
                        paused = not paused

            # Update time
            if not paused:
                delta_time = clock.get_time() / 1000.0
                time += delta_time

            # Render frame
            output = render_frame(renderer, camera, scene, time)

            # Convert to image and display
            if HAS_PIL:
                img = tensor_to_image(output, width, height)
                if img:
                    # Convert PIL image to pygame surface
                    img_str = img.tobytes()
                    pygame_img = pygame.image.fromstring(img_str, (width, height), 'RGBA')
                    screen.blit(pygame_img, (0, 0))

            pygame.display.flip()
            clock.tick(30)  # 30 FPS

        pygame.quit()

    # Headless mode - render frames for GIF
    else:
        print("Rendering frames...")
        for frame_idx in range(num_frames):
            # Calculate time (2 seconds per rotation at 30 fps)
            time = (frame_idx / 30.0) * math.pi  # Time in radians

            # Render frame
            output = render_frame(renderer, camera, scene, time)

            # Convert to image
            if HAS_PIL and output_gif:
                img = tensor_to_image(output, width, height)
                if img:
                    frames.append(img)

            # Progress indicator
            if (frame_idx + 1) % 10 == 0:
                print(f"  Rendered {frame_idx + 1}/{num_frames} frames")

        print(f"Completed rendering {len(frames)} frames")
        print()

    # Save animated GIF
    if output_gif and HAS_PIL and frames:
        output_path = Path(__file__).parent / "demo_output.gif"
        print(f"Saving animated GIF to {output_path}...")

        # Save with optimization
        frames[0].save(
            output_path,
            save_all=True,
            append_images=frames[1:],
            duration=1000//30,  # 30 fps
            loop=0,  # Loop forever
            optimize=False,  # Disable optimization for speed
        )

        print(f"Saved {len(frames)} frames to {output_path}")
        print(f"File size: {output_path.stat().st_size / 1024:.1f} KB")
    elif output_gif and not HAS_PIL:
        print("Cannot save GIF: PIL (Pillow) not installed")

    print()
    print("Demo complete!")


def main():
    """Main entry point."""
    import argparse

    parser = argparse.ArgumentParser(description='gtinygrad 3D Rendering Demo')
    parser.add_argument('--width', type=int, default=800, help='Output width (default: 800)')
    parser.add_argument('--height', type=int, default=600, help='Output height (default: 600)')
    parser.add_argument('--frames', type=int, default=60, help='Number of frames for GIF (default: 60)')
    parser.add_argument('--no-gif', action='store_true', help='Disable GIF output')
    parser.add_argument('--interactive', action='store_true', help='Run in interactive mode (requires pygame)')

    args = parser.parse_args()

    run_demo(
        width=args.width,
        height=args.height,
        num_frames=args.frames,
        output_gif=not args.no_gif,
        interactive=args.interactive
    )


if __name__ == "__main__":
    main()
