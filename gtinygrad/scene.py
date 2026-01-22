"""Scene helpers for path tracing."""

from gtinygrad.materials import Material
from gtinygrad.raytrace import PathTracer


def create_cornell_box_scene(width: int = 512, height: int = 512,
                              samples_per_pixel: int = 64,
                              max_depth: int = 5) -> PathTracer:
  """Create the classic Cornell box scene from smallpt."""
  tracer = PathTracer(width, height, samples_per_pixel, max_depth)

  tracer.add_sphere(1e5, (-1e5-1, 0, 0), (0, 0, 0), (0.75, 0.25, 0.25), Material.DIFFUSE)
  tracer.add_sphere(1e5, (1e5+1, 0, 0), (0, 0, 0), (0.25, 0.25, 0.75), Material.DIFFUSE)
  tracer.add_sphere(1e5, (0, 0, -1e5-1.7), (0, 0, 0), (0.75, 0.75, 0.75), Material.DIFFUSE)
  tracer.add_sphere(1e5, (0, 0, 1e5+3.5), (0, 0, 0), (0, 0, 0), Material.DIFFUSE)
  tracer.add_sphere(1e5, (0, -1e5-1, 0), (0, 0, 0), (0.75, 0.75, 0.75), Material.DIFFUSE)
  tracer.add_sphere(1e5, (0, 1e5+1, 0), (0, 0, 0), (0.75, 0.75, 0.75), Material.DIFFUSE)
  tracer.add_sphere(0.4, (-0.5, -0.6, -0.5), (0, 0, 0), (0.999, 0.999, 0.999), Material.SPECULAR)
  tracer.add_sphere(0.4, (0.5, -0.6, 0), (0, 0, 0), (0.999, 0.999, 0.999), Material.REFRACTIVE)
  tracer.add_sphere(0.6, (0, 1.50, -0.3), (12, 12, 12), (0, 0, 0), Material.DIFFUSE)

  tracer.camera_pos = (0, 0, 2.8)
  tracer.fov = 45.0
  return tracer
