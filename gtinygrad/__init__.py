"""
gtinygrad - Minimal path tracer using tinygrad

Includes:
- Monte Carlo path tracer with classic Cornell box scene
"""

from gtinygrad.raytrace import PathTracer
from gtinygrad.materials import Material
from gtinygrad.scene import create_cornell_box_scene

__all__ = ["PathTracer", "Material", "create_cornell_box_scene"]

__version__ = "0.4.0"
