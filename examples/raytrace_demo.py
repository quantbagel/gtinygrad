#!/usr/bin/env python3
"""Cornell box path tracing demo (tinygrad + TinyJit)."""

import sys
import os
import time
import argparse

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
if sys.platform == "darwin":
  os.environ.setdefault("DEV", "METAL")

from tinygrad import Device
from gtinygrad.scene import create_cornell_box_scene

try:
  from PIL import Image
  HAS_PIL = True
except ImportError:
  HAS_PIL = False


def parse_args():
  parser = argparse.ArgumentParser(description="gtinygrad Path Tracer - Cornell Box")
  parser.add_argument("--width", type=int, default=256)
  parser.add_argument("--height", type=int, default=256)
  parser.add_argument("--samples", type=int, default=2048)
  parser.add_argument("--max-depth", type=int, default=5)
  parser.add_argument("--output", default="cornell_box.png")
  parser.add_argument("--no-save", action="store_true")
  return parser.parse_args()


def render(tracer):
  start = time.time()
  image = tracer.render(quiet=True)
  return image, time.time() - start


def save(image, output, no_save):
  if no_save:
    print("Skipping save (--no-save)")
    return
  if not HAS_PIL:
    print("Cannot save image (PIL not installed)")
    print("To save images, run: pip install Pillow")
    return
  image_np = (image.numpy() * 255).clip(0, 255).astype("uint8")
  Image.fromarray(image_np).save(output)
  print(f"Saved to: {output}")


def main():
  args = parse_args()
  tracer = create_cornell_box_scene(args.width, args.height, args.samples, args.max_depth)
  print(f"Device: {Device.DEFAULT}")
  print(f"Resolution: {args.width}x{args.height}")
  print(f"Samples per pixel: {args.samples}")
  print(f"Max ray depth: {args.max_depth}")
  print(f"Scene: {len(tracer.scene.spheres)} spheres, camera {tracer.camera_pos}, fov {tracer.fov}")
  image, elapsed = render(tracer)
  samples = args.width * args.height * args.samples
  print(f"Render time: {elapsed:.2f}s")
  print(f"Samples/sec: {samples / elapsed / 1e6:.1f}M")
  save(image, args.output, args.no_save)


if __name__ == "__main__":
  main()
