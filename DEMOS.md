# gtinygrad Demos

This document provides an overview of all rendering demos available in gtinygrad.

## Available Demos

### 1. Monte Carlo Path Tracing (`raytrace_demo.py`)

**Location**: `examples/raytrace_demo.py`

**Description**: Classic unbiased Monte Carlo path tracing with global illumination.

**Features**:
- Full global illumination
- Multiple bounces (default: 5)
- Next event estimation (direct light sampling)
- Russian roulette path termination
- Multiple material types (diffuse, specular, refractive)
- Cornell box scene

**Usage**:
```bash
python examples/raytrace_demo.py
```

**Configuration**:
- Resolution: 256x256
- Samples per pixel: 512
- Max depth: 5 bounces
- Render time: ~5-10 minutes

**Output**: `cornell_box.png`

**When to use**: When you need the highest quality, unbiased renders and time is not a constraint.

---

### 2. ReSTIR PG - Path Guiding (`restir_pg_demo.py`)

**Location**: `examples/restir_pg_demo.py`

**Description**: Real-time path guiding using spatiotemporal reservoir resampling.

**Features**:
- Reservoir-based importance sampling (RIS)
- Temporal reuse (reuses previous frame)
- Spatial reuse (shares between neighbors)
- Path guiding distribution building
- Progressive quality improvement
- Real-time capable

**Usage**:
```bash
python examples/restir_pg_demo.py
```

**Configuration**:
- Resolution: 256x256
- Frames: 5
- Candidates per pixel: 8
- Spatial reuse neighbors: 3
- Max depth: 3 bounces
- Render time: ~15 seconds per frame

**Output**: `restir_pg_frame_000.png` through `restir_pg_frame_004.png`, `restir_pg_final.png`

**When to use**: When you need fast rendering with good quality, or for interactive/real-time applications.

**Documentation**: See `RESTIR_PG.md` for detailed technical documentation.

---

## Comparison Table

| Feature | Path Tracing | ReSTIR PG |
|---------|--------------|-----------|
| **Render Quality** | Unbiased, highest quality | Biased, very good quality |
| **Render Speed** | Slow (~5-10 min) | Fast (~15 sec/frame) |
| **Samples/Pixel** | 512 independent | 8 + reuse (≈32+ effective) |
| **Temporal Coherence** | None (single frame) | Yes (multi-frame) |
| **Spatial Coherence** | None | Yes (neighbor sharing) |
| **Progressive** | No | Yes (improves per frame) |
| **Real-time** | No | Yes |
| **Best for** | Offline, final quality | Interactive, preview, animation |

## Scene Features

All demos render the **Cornell Box** scene with:
- Red wall (left)
- Blue wall (right)
- White ceiling, floor, back wall
- Mirror sphere (left)
- Glass sphere (right)
- Area light source (ceiling)
- Full global illumination
- Color bleeding from colored walls
- Soft shadows

## Quick Start Guide

### For High-Quality Offline Renders

Use the **Path Tracing** demo:

```bash
python examples/raytrace_demo.py
```

Wait ~5-10 minutes, get `cornell_box.png` with pristine quality.

### For Fast Interactive Renders

Use the **ReSTIR PG** demo:

```bash
python examples/restir_pg_demo.py
```

Get 5 frames in ~75 seconds with good quality that improves each frame.

## Customization

### Adjusting Resolution

Both demos use 256x256 by default. To change:

```python
# In the demo file
width = 512   # Change this
height = 512  # Change this
```

Higher resolution = longer render time (quadratic scaling).

### Adjusting Quality

**Path Tracing**:
```python
samples_per_pixel = 1024  # More samples = less noise
max_depth = 8             # More bounces = more light transport
```

**ReSTIR PG**:
```python
num_candidates = 16       # More candidates = better initial samples
spatial_reuse = 5         # More neighbors = smoother result
num_frames = 10          # More frames = better temporal accumulation
```

### Scene Modifications

Both demos use `create_cornell_box_scene()` or `create_restir_pg_scene()`. You can add custom spheres:

```python
# Add a new sphere
renderer.add_sphere(
    radius=0.3,
    position=(0.0, -0.7, -0.2),    # x, y, z
    emission=(0, 0, 0),             # Light emission (r, g, b)
    color=(0.5, 0.8, 0.3),          # Surface color (r, g, b)
    material=Material.DIFFUSE       # DIFFUSE, SPECULAR, or REFRACTIVE
)
```

## Performance Tips

### For Path Tracing

1. **Start with low samples**: Use 64 samples/pixel for preview, then increase
2. **Use lower resolution**: 128x128 renders 4x faster than 256x256
3. **Reduce depth**: 3 bounces is usually sufficient for most scenes
4. **Realize often**: The demo already does this, but it prevents huge compute graphs

### For ReSTIR PG

1. **Start with fewer candidates**: 4 candidates is enough for preview
2. **Reduce spatial reuse**: 1-2 neighbors is faster than 3+
3. **Use fewer frames**: First 2-3 frames show most improvement
4. **Lower depth**: 2 bounces is very fast and still looks good

## Technical Details

### Path Tracing Algorithm

```
for each sample:
  generate camera ray
  for each bounce (up to max_depth):
    intersect with scene
    if hit light: add emission
    if hit diffuse:
      add direct lighting (next event estimation)
      randomly sample hemisphere
      continue with indirect ray
    if hit specular/refractive:
      compute reflection/refraction
      continue with new ray
    apply Russian roulette termination
  accumulate sample
average all samples
```

### ReSTIR PG Algorithm

```
for each frame:
  # Initial candidates
  for each pixel:
    generate N candidate paths
    store in reservoir using RIS

  # Temporal reuse
  for each pixel:
    add previous frame's sample to reservoir

  # Spatial reuse
  for each pixel:
    for K neighbors:
      add neighbor's sample to reservoir

  # Finalize
  for each pixel:
    compute final RIS weight
    output: reservoir.sample * reservoir.weight

  # Update guiding for next frame
  build guiding distribution from reservoirs
```

## References

- **Path Tracing**: Based on "smallpt" by Kevin Beason
- **ReSTIR PG**: "ReSTIR PG" (DOI: 10.1145/3757377.3763813)
- **ReSTIR**: "Spatiotemporal reservoir resampling" (DOI: 10.1145/3388767.3407644)
- **RIS**: "Resampled Importance Sampling" (DOI: 10.1111/j.1467-8659.2005.00830.x)

## Troubleshooting

### "Out of memory" errors

- Reduce resolution
- Lower samples/candidates
- Reduce max_depth
- Realize intermediate results more often

### "Too slow" / hangs

- Check you're using GPU backend: `DEVICE=CUDA python demo.py`
- Reduce resolution first (biggest impact)
- Lower samples/candidates
- Reduce bounces

### "Images too dark"

- Increase light emission in scene setup
- Increase gamma correction exponent
- Check that light source is positioned correctly

### "Too noisy"

- **Path Tracing**: Increase samples_per_pixel (try 256, 512, 1024)
- **ReSTIR PG**: Increase num_candidates or spatial_reuse or num_frames

### "Artifacts in reflections"

- Increase max_depth (more bounces)
- For ReSTIR PG: This is expected with low depth, try max_depth=5

## License

All demos are part of the gtinygrad project and follow the same license (MIT).
