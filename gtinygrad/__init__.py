"""
gtinygrad - Minimal path tracer and ReSTIR PG renderer using tinygrad

Includes:
- Monte Carlo path tracer with classic Cornell box scene
- ReSTIR PG: Spatiotemporal path guiding for real-time rendering
- Continuous Gaussian Photon Fields: Photon mapping with Gaussian primitives for caustics
"""

from gtinygrad.raytrace import PathTracer, Material, create_cornell_box_scene
from gtinygrad.restir_pg import ReSTIRPGRenderer, Reservoir, create_restir_pg_scene
from gtinygrad.photon_fields import (
  PhotonFieldRenderer, GaussianPhoton, PhotonField, create_caustics_scene
)

__all__ = [
  "PathTracer",
  "Material",
  "create_cornell_box_scene",
  "ReSTIRPGRenderer",
  "Reservoir",
  "create_restir_pg_scene",
  "PhotonFieldRenderer",
  "GaussianPhoton",
  "PhotonField",
  "create_caustics_scene",
]

__version__ = "0.4.0"
