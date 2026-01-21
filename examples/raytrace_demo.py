#!/usr/bin/env python3
"""
Monte Carlo path tracing demo - Classic Cornell Box.

Renders the famous Cornell box scene using unbiased path tracing with
multiple samples per pixel for smooth global illumination and color bleeding.
Based on smallpt by Kevin Beason.
"""

import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from gtinygrad.raytrace import create_cornell_box_scene
import time

try:
  from PIL import Image
  import numpy as np
  HAS_PIL = True
except ImportError:
  HAS_PIL = False
  print("Warning: PIL not available. Install with: pip install Pillow")


def main():
  """Run the path tracing demo."""
  print("=" * 60)
  print("gtinygrad Path Tracer - Cornell Box")
  print("=" * 60)
  print()

  # Configuration
  width = 256
  height = 256
  samples_per_pixel = 512  # High quality render
  max_depth = 5
  output_file = "cornell_box.png"

  print(f"Resolution: {width}x{height}")
  print(f"Samples per pixel: {samples_per_pixel}")
  print(f"Max ray depth: {max_depth}")
  print()

  # Create Cornell box scene
  print("Creating Cornell box scene...")
  tracer = create_cornell_box_scene(width, height, samples_per_pixel, max_depth)

  print(f"  Scene setup:")
  print(f"    - {len(tracer.scene.spheres)} sphere(s)")
  print(f"    - Camera at {tracer.camera_pos}")
  print(f"    - FOV: {tracer.fov}°")
  print()

  # Render the scene
  print("Rendering scene...")
  print("  This will take several minutes for 64 samples/pixel")
  start_time = time.time()

  image_tensor = tracer.render()

  render_time = time.time() - start_time
  print()
  print(f"✓ Rendered in {render_time:.2f} seconds")
  print()

  # Convert to numpy and save
  print("Saving image...")
  image_np = image_tensor.numpy()

  # Already gamma corrected in render(), just scale to 0-255
  image_np = (image_np * 255).clip(0, 255).astype('uint8')

  print(f"  Image shape: {image_np.shape}")
  print(f"  Value range: {image_np.min()} - {image_np.max()}")
  print()

  # Save image
  if HAS_PIL:
    img = Image.fromarray(image_np)
    img.save(output_file)
    print(f"✓ Saved to: {output_file}")
  else:
    print("Cannot save image (PIL not installed)")
    print("To save images, run: pip install Pillow")

  print()
  print("=" * 60)
  print("Render complete!")
  print()
  print("Scene features:")
  print("  - Red wall on the left")
  print("  - Blue wall on the right")
  print("  - White ceiling, floor, and back wall")
  print("  - Mirror sphere (left)")
  print("  - Glass sphere (right)")
  print("  - Bright area light on ceiling")
  print("  - Monte Carlo path tracing with global illumination")
  print("  - Color bleeding from colored walls")
  print("  - Soft shadows from area light")
  print()
  print("To reduce noise, increase samples_per_pixel in the script")
  print("(256+ samples recommended for production quality)")
  print("=" * 60)


if __name__ == "__main__":
  main()
