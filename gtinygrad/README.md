# gtinygrad

High-performance rendering library built on [tinygrad](https://github.com/tinygrad/tinygrad) tensors.

## Overview

gtinygrad provides physically-based rendering capabilities using tinygrad tensors for all computations. It includes Monte Carlo path tracing, ReSTIR PG for real-time rendering, and Gaussian Photon Fields for efficient caustics.

## Features

### Monte Carlo Path Tracing
- **Unbiased Path Tracing**: Full global illumination with multiple bounces
- **Next Event Estimation**: Direct light sampling for faster convergence
- **Russian Roulette**: Adaptive path termination
- **Multiple Material Types**: Diffuse, specular, and refractive materials
- **Classic Cornell Box**: Built-in demo scene

### ReSTIR PG (Path Guiding)
- **Reservoir Sampling**: Efficient spatiotemporal sample reuse
- **Temporal Reuse**: Reuses previous frame's samples for coherence
- **Spatial Reuse**: Shares samples between neighboring pixels
- **Path Guiding**: Builds distributions from resampled paths
- **Real-time Capable**: Much faster than Monte Carlo with comparable quality

### Continuous Gaussian Photon Fields
- **Continuous Representation**: Photons as 3D Gaussian primitives (not discrete particles)
- **Light Tracing**: Builds photon field via light source emission
- **Caustics Rendering**: Excels at focused light patterns (glass, mirrors)
- **Multi-view Support**: View-independent field enables efficient re-rendering
- **Smooth Reconstruction**: No discrete photon artifacts
- **Specular-Diffuse Interactions**: Efficiently handles complex light paths

### Core Capabilities
- **Hardware Agnostic**: Runs on any backend supported by tinygrad (CUDA, Metal, AMD, CPU)
- **Tensor-Based**: All operations use tinygrad tensors
- **Clean API**: Simple, Pythonic interface

## Installation

gtinygrad is part of the tinygrad project. To use it, you need to have tinygrad installed:

```bash
pip install tinygrad
```

## Quick Start

### Monte Carlo Path Tracing

```python
from gtinygrad import create_cornell_box_scene

# Create path tracer with Cornell box scene
tracer = create_cornell_box_scene(
    width=256,
    height=256,
    samples_per_pixel=64,
    max_depth=5
)

# Render the scene
image = tracer.render()

# image is a Tensor of shape (height, width, 3) with RGB values in [0, 1]
```

### ReSTIR PG (Real-time Path Guiding)

```python
from gtinygrad import create_restir_pg_scene

# Create ReSTIR PG renderer
renderer = create_restir_pg_scene(
    width=256,
    height=256,
    num_candidates=8,
    spatial_reuse=3,
    max_depth=3
)

# Render multiple frames (quality improves over frames)
for frame_idx in range(10):
    image = renderer.render_frame()
    # Save or display image
```

### Gaussian Photon Fields (Caustics)

```python
from gtinygrad import create_caustics_scene

# Create photon field renderer
renderer = create_caustics_scene(
    width=256,
    height=256,
    num_photons=15000,
    samples_per_pixel=32
)

# Build photon field (preprocessing)
renderer.build_photon_field()

# Render with photon field
image = renderer.render()

# image is a Tensor with smooth caustics from continuous Gaussian reconstruction
```

## Running Demos

### Path Tracing Demo

```bash
python examples/raytrace_demo.py
```

Renders the Cornell box scene with:
- 256x256 resolution
- 512 samples per pixel
- Full global illumination
- ~5-10 minutes render time

Output: `cornell_box.png`

### ReSTIR PG Demo

```bash
python examples/restir_pg_demo.py
```

Renders 5 frames with spatiotemporal resampling:
- 256x256 resolution
- 8 candidates per pixel + reuse
- Quality improves each frame
- ~10-30 seconds per frame

Output: `restir_pg_frame_000.png` through `restir_pg_frame_004.png`

### Gaussian Photon Fields Demo

```bash
python examples/photon_fields_demo.py
```

Renders caustics using continuous Gaussian photon field:
- 256x256 resolution
- 15,000 Gaussian photons
- Glass sphere creating caustics on floor
- ~1-2 minutes total (preprocessing + render)

Output: `photon_fields_caustics.png`

**Best for:** Scenes with caustics (focused light through glass/mirrors)

## Core Components

### Path Tracer (`gtinygrad.raytrace`)

- **PathTracer**: Monte Carlo path tracing renderer
- **Scene**: Container for geometric primitives
- **Sphere**: Sphere primitive with ray-sphere intersection
- **Material**: Material types (DIFFUSE, SPECULAR, REFRACTIVE)

### ReSTIR PG (`gtinygrad.restir_pg`)

- **ReSTIRPGRenderer**: Spatiotemporal path guiding renderer
- **Reservoir**: Weighted reservoir for RIS algorithm
- **Temporal/Spatial Reuse**: Sample sharing across frames and pixels

### Photon Fields (`gtinygrad.photon_fields`)

- **PhotonFieldRenderer**: Path tracer enhanced with photon field
- **GaussianPhoton**: 3D Gaussian photon primitive
- **PhotonField**: Collection of Gaussian photons for radiance queries
- **Light Tracing**: Builds photon field from light sources

## Architecture

gtinygrad uses tinygrad tensors for all computation:

1. **Tensor-Based**: All data (rays, colors, intersections) is tensor operations
2. **Hardware Agnostic**: Runs on CPU, CUDA, Metal, AMD, etc.
3. **Physically Based**: Implements unbiased light transport
4. **Advanced Techniques**: ReSTIR PG for real-time quality

## Performance Comparison

| Method | Resolution | Samples/Photons | Time | Quality | Best For |
|--------|-----------|----------------|------|---------|----------|
| Path Tracing | 256x256 | 512 | ~5-10 min | High | Offline rendering |
| ReSTIR PG (1 frame) | 256x256 | 8+reuse | ~15 sec | Medium | Interactive |
| ReSTIR PG (5 frames) | 256x256 | 8+reuse | ~75 sec | High | Progressive |
| Photon Fields | 256x256 | 15K photons + 32 spp | ~1-2 min | High* | Caustics |

*Photon Fields excel specifically at caustics; use Path Tracing for general scenes.

ReSTIR PG provides 4-8x speedup for comparable quality through sample reuse.
Photon Fields are 3-5x faster than Path Tracing for caustics-heavy scenes.

## Documentation

- **Rendering Comparison**: See `RENDERING_DEMOS.md` for detailed comparison of all techniques
- **Path Tracing**: See `examples/raytrace_demo.py` for usage
- **ReSTIR PG**: See `RESTIR_PG.md` and `examples/restir_pg_demo.py` for details
- **Photon Fields**: See `examples/photon_fields_demo.py` for caustics rendering

### Research Papers

- **ReSTIR PG**: Ouyang et al. (DOI: 10.1145/3757377.3763813)
- **Gaussian Photon Fields**: arXiv:2512.12459 (Dec 2025)

## Contributing

Contributions are welcome! Please see the main tinygrad repository for contribution guidelines.

## License

gtinygrad is part of the tinygrad project and follows the same license (MIT).

## Why gtinygrad?

gtinygrad demonstrates the power and versatility of tinygrad by applying it to physically-based rendering. It shows how tinygrad can be used beyond machine learning to implement advanced graphics algorithms like path tracing, ReSTIR PG, and Gaussian photon fields, leveraging tensor operations for high-performance rendering across different hardware backends.

From classic Monte Carlo integration to modern spatiotemporal resampling to continuous Gaussian reconstruction, gtinygrad implements cutting-edge rendering research using only tinygrad tensors.
