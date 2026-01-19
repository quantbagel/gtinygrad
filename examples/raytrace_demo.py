#!/usr/bin/env python3
"""
Raytracing demo for gtinygrad.

Renders a Cornell box scene with reflective spheres using path tracing
with 4 bounces. Features red/green walls, blue front wall, and white
ceiling/floor.
"""

import sys
import os

# Add parent directory to path to import gtinygrad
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
  """Run the raytracing demo."""
  print("=" * 60)
  print("gtinygrad Raytracing Demo - Cornell Box")
  print("=" * 60)
  print()

  # Configuration
  width = 512
  height = 512
  max_bounces = 4
  output_file = "cornell_box.png"

  print(f"Resolution: {width}x{height}")
  print(f"Max bounces: {max_bounces}")
  print()

  # Create Cornell box scene
  print("Creating Cornell box scene...")
  tracer = create_cornell_box_scene(width, height, max_bounces)

  print(f"  Scene setup:")
  print(f"    - {len(tracer.spheres)} spheres (including light source)")
  print(f"    - {len(tracer.planes)} planes (box walls)")
  print(f"    - Camera at {tracer.camera_pos}")
  print()

  # Render the scene
  print("Rendering scene (this may take a minute)...")
  print("  Note: First render will be slower as TinyJit compiles kernels")
  start_time = time.time()

  image_tensor = tracer.render()

  render_time = time.time() - start_time
  print(f"  ✓ Rendered in {render_time:.2f} seconds")
  print()

  # Convert to numpy and save
  print("Converting to image...")
  image_np = image_tensor.numpy()

  # Apply exposure and gamma correction for better visibility
  exposure = 3.0  # Brightness multiplier
  gamma = 1.0 / 2.2  # Standard gamma correction

  image_np = image_np * exposure
  image_np = image_np.clip(0, 1)
  image_np = np.power(image_np, gamma)  # Gamma correction
  image_np = (image_np * 255).astype('uint8')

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
  print("  - Green wall on the right")
  print("  - Blue wall in front")
  print("  - White ceiling and floor")
  print("  - Reflective spheres with different materials:")
  print("    * Mirror sphere (left)")
  print("    * Glass-like sphere (right)")
  print("    * Gold-like sphere (center front)")
  print("  - White light source at ceiling")
  print("  - 4-bounce path tracing for realistic reflections")
  print("=" * 60)


if __name__ == "__main__":
  main()
