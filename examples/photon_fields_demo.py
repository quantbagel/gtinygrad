#!/usr/bin/env python3
"""
Continuous Gaussian Photon Fields Demo - Caustics Rendering

Demonstrates photon mapping using continuous Gaussian photon fields
instead of discrete particles. This technique excels at rendering caustics
(focused light patterns from glass/mirror objects) and enables efficient
multi-view rendering.

Based on: "From Particles to Fields: Reframing Photon Mapping with
Continuous Gaussian Photon Fields" (arXiv:2512.12459, Dec 2025)
"""

import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from gtinygrad.photon_fields import create_caustics_scene
import time

try:
  from PIL import Image
  import numpy as np
  HAS_PIL = True
except ImportError:
  HAS_PIL = False
  print("Warning: PIL not available. Install with: pip install Pillow")


def main():
  """Run the Gaussian photon fields demo."""
  print("=" * 60)
  print("gtinygrad - Continuous Gaussian Photon Fields")
  print("=" * 60)
  print()
  print("This demo showcases caustics rendering using Gaussian photon")
  print("fields instead of traditional discrete photon mapping.")
  print()

  # Configuration
  # Note: Smaller settings to avoid memory issues
  # For higher quality: increase gradually and monitor memory usage
  width = 192
  height = 192
  num_photons = 5000  # More photons = better caustics quality
  samples_per_pixel = 16
  output_file = "photon_fields_caustics.png"

  print(f"Resolution: {width}x{height}")
  print(f"Photons: {num_photons}")
  print(f"Samples per pixel: {samples_per_pixel}")
  print()

  # Create scene with caustics
  print("Creating caustics scene...")
  renderer = create_caustics_scene(width, height, num_photons, samples_per_pixel)

  print(f"  Scene setup:")
  print(f"    - {len(renderer.scene.spheres)} sphere(s)")
  print(f"    - Glass sphere creating caustics")
  print(f"    - Mirror sphere for reflections")
  print(f"    - Diffuse surfaces to receive caustics")
  print()

  # Build photon field (preprocessing)
  print("Phase 1: Building Gaussian photon field...")
  print("  (Tracing photons from light sources)")
  start_build = time.time()

  renderer.build_photon_field()

  build_time = time.time() - start_build
  print(f"  ✓ Photon field built in {build_time:.2f} seconds")
  print()

  # Render using photon field
  print("Phase 2: Rendering with photon field...")
  print("  (Final gathering with continuous Gaussian reconstruction)")
  start_render = time.time()

  image_tensor = renderer.render()

  render_time = time.time() - start_render
  total_time = build_time + render_time

  print()
  print(f"✓ Rendered in {render_time:.2f} seconds")
  print(f"✓ Total time: {total_time:.2f} seconds")
  print()

  # Save image
  print("Saving image...")
  image_np = image_tensor.numpy()

  # Scale to 0-255
  image_np = (image_np * 255).clip(0, 255).astype('uint8')

  print(f"  Image shape: {image_np.shape}")
  print(f"  Value range: {image_np.min()} - {image_np.max()}")
  print()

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
  print("Key features demonstrated:")
  print("  - Continuous Gaussian photon representation")
  print("  - Smooth radiance reconstruction (no discrete artifacts)")
  print("  - Efficient caustics rendering (focused light patterns)")
  print("  - View-independent photon field (can render from any angle)")
  print()
  print("Scene highlights:")
  print("  - Glass sphere focuses light creating caustics on floor")
  print("  - Mirror sphere creates reflections")
  print("  - Gaussian kernels provide smooth light distribution")
  print("  - Much faster than dense path tracing for caustics")
  print()
  print("Technical advantages over discrete photon mapping:")
  print("  - No visible photon 'splats' or discretization artifacts")
  print("  - Continuous reconstruction enables arbitrary queries")
  print("  - Better multi-view consistency (field is view-independent)")
  print("  - Efficient for specular-diffuse interactions")
  print()
  print("To see more caustics, increase num_photons in the script")
  print("(more photons = higher quality but slower preprocessing)")
  print("=" * 60)


if __name__ == "__main__":
  main()
