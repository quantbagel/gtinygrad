# gtinygrad

A high-performance 3D graphics library built on top of [tinygrad](https://github.com/tinygrad/tinygrad)'s TinyJit compiler.

## Overview

gtinygrad provides a simple yet powerful API for 3D graphics rendering, leveraging tinygrad's TinyJit to compile rendering operations for optimal performance across various hardware backends (CPU, GPU, TPU, etc.).

## Features

- **JIT-Compiled Rendering**: Uses TinyJit to compile rendering operations for maximum performance
- **Hardware Agnostic**: Runs on any backend supported by tinygrad (CUDA, Metal, AMD, CPU, etc.)
- **Clean API**: Simple, Pythonic interface for 3D graphics
- **Core Types**: Vertex, Triangle, Mesh, Buffer, and RenderTarget primitives
- **Flexible Rendering**: Support for custom transformation matrices and render targets

## Installation

gtinygrad is part of the tinygrad project. To use it, you need to have tinygrad installed:

```bash
pip install tinygrad
```

## Quick Start

```python
from gtinygrad import Renderer, Mesh, Vertex, Triangle
from tinygrad import Tensor

# Create a simple triangle mesh
vertices = [
    Vertex(position=(0.0, 1.0, 0.0), normal=(0.0, 0.0, 1.0), texcoord=(0.5, 1.0)),
    Vertex(position=(-1.0, -1.0, 0.0), normal=(0.0, 0.0, 1.0), texcoord=(0.0, 0.0)),
    Vertex(position=(1.0, -1.0, 0.0), normal=(0.0, 0.0, 1.0), texcoord=(1.0, 0.0)),
]

triangles = [Triangle(0, 1, 2)]

mesh = Mesh(vertices, triangles, name="Triangle")

# Create a renderer
renderer = Renderer(width=800, height=600)

# Clear and render
renderer.clear(color=(0.1, 0.1, 0.1, 1.0))
renderer.render_mesh(mesh)

# Get the output
output = renderer.get_output()
```

## Core Components

### Types

- **Vertex**: Represents a 3D vertex with position, normal, texture coordinates, and optional color
- **Triangle**: Defines a triangle using three vertex indices
- **Mesh**: A collection of vertices and triangles representing a 3D object
- **Buffer**: GPU buffer for storing data with automatic realization
- **RenderTarget**: Framebuffer for rendering operations with color and depth buffers

### Renderer

The `Renderer` class provides the main rendering functionality:

- JIT-compiled vertex transformations using TinyJit
- Configurable projection and view matrices
- Render target management
- Hardware-accelerated rendering

## Architecture

gtinygrad builds on tinygrad's core primitives:

1. **Tensor**: All data (vertices, matrices, buffers) is represented as tinygrad Tensors
2. **TinyJit**: Rendering operations are decorated with `@TinyJit` for compilation
3. **Backend Agnostic**: Works on any device supported by tinygrad

## Performance

By leveraging TinyJit, gtinygrad compiles rendering operations to optimized kernels specific to your hardware, providing performance comparable to hand-written GPU code while maintaining a simple Python API.

## Development Status

gtinygrad is currently in early development. The following features are planned:

- [ ] Complete rasterization pipeline
- [ ] Texture mapping
- [ ] Lighting and shading models
- [ ] Shadow mapping
- [ ] Post-processing effects
- [ ] Scene graph management
- [ ] Model loading (OBJ, GLTF, etc.)

## Contributing

Contributions are welcome! Please see the main tinygrad repository for contribution guidelines.

## License

gtinygrad is part of the tinygrad project and follows the same license (MIT).

## Why gtinygrad?

gtinygrad demonstrates the power and flexibility of tinygrad's TinyJit compiler by applying it to 3D graphics. It shows how tinygrad can be used beyond machine learning to create high-performance, hardware-accelerated applications in any domain that benefits from tensor operations and JIT compilation.
