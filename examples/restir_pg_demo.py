#!/usr/bin/env python3
"""
ReSTIR PG Demo - Spatiotemporal Path Guiding

Demonstrates Reservoir-based Spatiotemporal Importance Resampling for
Path Guiding. This real-time rendering technique builds guiding distributions
from resampled paths to reduce noise and correlation artifacts.

Key concepts:
- Reservoir sampling: Efficiently combines multiple samples
- Temporal reuse: Reuses samples from previous frames
- Spatial reuse: Shares samples between neighboring pixels
- Path guiding: Uses resampled paths to guide future sampling

Based on: "ReSTIR PG" (DOI: 10.1145/3757377.3763813)
"""

import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from gtinygrad.restir_pg import create_restir_pg_scene
import time

try:
  from PIL import Image
  import numpy as np
  HAS_PIL = True
except ImportError:
  HAS_PIL = False
  print("Warning: PIL not available. Install with: pip install Pillow")


def main():
  """Run the ReSTIR PG demo."""
  print("=" * 70)
  print("gtinygrad ReSTIR PG - Spatiotemporal Path Guiding")
  print("=" * 70)
  print()

  # Configuration
  width = 256
  height = 256
  num_frames = 5  # Render multiple frames to show temporal accumulation
  num_candidates = 8  # Candidates per pixel per frame
  spatial_reuse = 3  # Number of spatial neighbors to reuse
  max_depth = 3  # Max bounce depth

  print("ReSTIR PG Configuration:")
  print(f"  Resolution: {width}x{height}")
  print(f"  Frames to render: {num_frames}")
  print(f"  Candidates per pixel: {num_candidates}")
  print(f"  Spatial reuse neighbors: {spatial_reuse}")
  print(f"  Max path depth: {max_depth}")
  print()

  print("Algorithm Overview:")
  print("  1. Generate initial candidates (random paths)")
  print("  2. Resample into reservoirs (RIS algorithm)")
  print("  3. Temporal reuse (combine with previous frame)")
  print("  4. Spatial reuse (share between neighbors)")
  print("  5. Build guiding distribution for next frame")
  print()

  # Create ReSTIR PG scene
  print("Creating ReSTIR PG renderer...")
  renderer = create_restir_pg_scene(
    width=width,
    height=height,
    num_candidates=num_candidates,
    spatial_reuse=spatial_reuse,
    max_depth=max_depth
  )

  print(f"  Scene setup:")
  print(f"    - {len(renderer.scene.spheres)} sphere(s)")
  print(f"    - Camera at {renderer.camera_pos}")
  print(f"    - FOV: {renderer.fov}°")
  print()

  # Render frames
  print("Rendering frames with ReSTIR PG...")
  print("=" * 70)
  print()

  frame_times = []
  frames = []

  for frame_idx in range(num_frames):
    print(f"Frame {frame_idx + 1}/{num_frames}")
    print("-" * 70)

    start_time = time.time()
    image_tensor = renderer.render_frame()
    frame_time = time.time() - start_time

    frame_times.append(frame_time)

    print(f"  ✓ Rendered in {frame_time:.2f} seconds")

    # Convert to numpy
    image_np = image_tensor.numpy()
    image_np = (image_np * 255).clip(0, 255).astype('uint8')
    frames.append(image_np)

    # Show statistics
    print(f"  Reservoir statistics:")
    print(f"    - Average weight: {renderer.current_reservoirs.W.numpy().mean():.3f}")
    print(f"    - Max weight: {renderer.current_reservoirs.W.numpy().max():.3f}")
    print(f"    - Average sample count: {renderer.current_reservoirs.M.numpy().mean():.1f}")
    print()

  print("=" * 70)
  print()

  # Timing summary
  avg_frame_time = sum(frame_times) / len(frame_times)
  print(f"Performance Summary:")
  print(f"  Total rendering time: {sum(frame_times):.2f} seconds")
  print(f"  Average per frame: {avg_frame_time:.2f} seconds")
  print(f"  Effective FPS: {1.0 / avg_frame_time:.2f}")
  print()

  # Save frames
  if HAS_PIL:
    print("Saving frames...")
    for i, frame in enumerate(frames):
      filename = f"restir_pg_frame_{i:03d}.png"
      img = Image.fromarray(frame)
      img.save(filename)
      print(f"  ✓ Saved {filename}")
    print()

    # Save final accumulated frame separately
    final_filename = "restir_pg_final.png"
    img = Image.fromarray(frames[-1])
    img.save(final_filename)
    print(f"  ✓ Saved final frame: {final_filename}")
    print()
  else:
    print("Cannot save images (PIL not installed)")
    print("To save images, run: pip install Pillow")
    print()

  # Technical details
  print("=" * 70)
  print("ReSTIR PG Technical Details")
  print("=" * 70)
  print()

  print("Reservoir-based Sampling:")
  print("  Each pixel maintains a reservoir storing:")
  print("    - Sample direction, radiance, and hit point")
  print("    - Weight sum for RIS (Resampled Importance Sampling)")
  print("    - Sample count M for unbiased estimation")
  print("    - Final weight W = (w_sum / M) / target_pdf")
  print()

  print("Temporal Reuse:")
  print("  - Reuses previous frame's reservoir as an additional candidate")
  print("  - Provides temporal coherence (reduces flickering)")
  print("  - In production: motion vectors handle camera/object motion")
  print()

  print("Spatial Reuse:")
  print("  - Shares reservoir samples between neighboring pixels")
  print("  - Effectively increases sample count per pixel")
  print("  - Reduces per-pixel variance at the cost of some bias")
  print()

  print("Path Guiding:")
  print("  - Builds guiding distribution from resampled paths")
  print("  - Next frame uses this distribution to bias sampling")
  print("  - Focuses samples on important light paths")
  print("  - Reduces noise and correlation artifacts")
  print()

  print("Benefits over Monte Carlo Path Tracing:")
  print(f"  - {num_candidates} candidates + reuse ≈ {num_candidates * (1 + spatial_reuse)} samples")
  print("  - Temporal accumulation improves quality over frames")
  print("  - Spatial sharing reduces per-pixel variance")
  print("  - Path guiding focuses sampling on important paths")
  print("  - Suitable for real-time/interactive rendering")
  print()

  print("Scene Features:")
  print("  - Cornell box with red/blue walls")
  print("  - Mirror sphere (left) and glass sphere (right)")
  print("  - Area light source on ceiling")
  print("  - Global illumination with color bleeding")
  print()

  print("Expected Results:")
  print("  Frame 1: Noisy initial render with spatial reuse")
  print("  Frame 2-3: Quality improves with temporal accumulation")
  print(f"  Frame {num_frames}: Best quality with full spatiotemporal reuse")
  print("  Notice: Reduced noise compared to standard path tracing")
  print()

  print("=" * 70)
  print("For comparison, run: python examples/raytrace_demo.py")
  print("(Standard Monte Carlo path tracing)")
  print("=" * 70)


if __name__ == "__main__":
  main()
