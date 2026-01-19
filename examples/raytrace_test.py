#!/usr/bin/env python3
"""Simple raytracing test with just spheres."""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from gtinygrad.raytrace import RayTracer, Material, Sphere
import numpy as np
from PIL import Image

# Create tracer
tracer = RayTracer(512, 512, max_bounces=2)

# Simple materials
red_diffuse = Material(color=(1.0, 0.2, 0.2), reflectivity=0.0)
green_diffuse = Material(color=(0.2, 1.0, 0.2), reflectivity=0.0)
blue_diffuse = Material(color=(0.2, 0.2, 1.0), reflectivity=0.0)
white_light = Material(color=(1.0, 1.0, 1.0), emission=(20.0, 20.0, 20.0))

# Add spheres
tracer.add_sphere(Sphere(center=(-1.0, 0.0, 0.0), radius=0.5, material=red_diffuse))
tracer.add_sphere(Sphere(center=(0.0, 0.0, 0.0), radius=0.5, material=green_diffuse))
tracer.add_sphere(Sphere(center=(1.0, 0.0, 0.0), radius=0.5, material=blue_diffuse))

# Light above
tracer.add_sphere(Sphere(center=(0.0, 2.0, 0.0), radius=0.3, material=white_light))

# Set camera
tracer.set_camera(pos=(0.0, 0.5, 3.0), look_at=(0.0, 0.0, 0.0), fov=60.0)

# Render
print("Rendering test scene...")
img = tracer.render()
img_np = img.numpy()

# Apply exposure
img_np = img_np * 5.0
img_np = img_np.clip(0, 1)
img_np = np.power(img_np, 1.0/2.2)
img_np = (img_np * 255).astype('uint8')

print(f"Value range: {img_np.min()} - {img_np.max()}")

# Save
Image.fromarray(img_np).save("test_spheres.png")
print("Saved to test_spheres.png")
