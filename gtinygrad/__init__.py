"""
gtinygrad - A 3D graphics library using TinyJit from tinygrad

This library provides high-performance 3D graphics primitives and rendering
capabilities built on top of tinygrad's TinyJit compiler.
"""

from tinygrad.tensor import Tensor
from tinygrad.engine.jit import TinyJit
from tinygrad.dtype import dtypes

from gtinygrad.types import Vertex, Triangle, Mesh, Buffer, RenderTarget
from gtinygrad.renderer import Renderer
from gtinygrad.camera import Camera
from gtinygrad import shapes
from gtinygrad import transform
from gtinygrad import shader
from gtinygrad import lighting
from gtinygrad.shader import ShaderPipeline, create_shader_pipeline
from gtinygrad.lighting import PointLight, DirectionalLight, AmbientLight

__all__ = [
    "Tensor",
    "TinyJit",
    "dtypes",
    "Vertex",
    "Triangle",
    "Mesh",
    "Buffer",
    "RenderTarget",
    "Renderer",
    "Camera",
    "shapes",
    "transform",
    "shader",
    "lighting",
    "ShaderPipeline",
    "create_shader_pipeline",
    "PointLight",
    "DirectionalLight",
    "AmbientLight",
]

__version__ = "0.1.0"
