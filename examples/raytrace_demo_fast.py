#!/usr/bin/env python3
"""Ultra-fast path tracing demo - optimized for speed."""

import sys
import os
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from gtinygrad.raytrace import create_cornell_box_scene

# Optimized parameters for speed
width = 256
height = 256
samples_per_pixel = 2048
max_depth = 3  # Reduced from 5 for 50% speedup, minimal quality loss

# Create scene
tracer = create_cornell_box_scene(width, height, samples_per_pixel, max_depth, quiet=True)

# Render
start = time.time()
image = tracer.render()
elapsed = time.time() - start

# Save
from PIL import Image
image_np = (image.numpy() * 255).clip(0, 255).astype('uint8')
Image.fromarray(image_np).save('cornell_box_fast.png')

# Report
print(f"Rendered {width}x{height} @ {samples_per_pixel}spp in {elapsed:.2f}s")
print(f"Samples/sec: {(width*height*samples_per_pixel)/elapsed/1e6:.1f}M")
print(f"Saved to: cornell_box_fast.png")
