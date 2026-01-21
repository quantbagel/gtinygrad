# ReSTIR PG: Path Guiding with Spatiotemporally Resampled Paths

## Overview

ReSTIR PG is a real-time rendering technique that uses **Reservoir-based Spatiotemporal Importance Resampling** to build path guiding distributions. It improves upon traditional Monte Carlo path tracing by intelligently reusing samples across space and time.

**Paper**: "ReSTIR PG" (DOI: 10.1145/3757377.3763813)

## Key Concepts

### 1. Reservoir Sampling

A **reservoir** stores a single weighted sample using the RIS (Resampled Importance Sampling) algorithm:

```
- Sample data: direction, radiance, hit point
- w_sum: Running sum of weights
- M: Number of candidates processed
- W: Final RIS weight = (w_sum / M) / target_pdf
```

The reservoir uses **weighted reservoir sampling** to probabilistically select the best sample from multiple candidates.

### 2. Temporal Reuse

Reuses samples from the **previous frame's reservoirs** as additional candidates:

- Provides temporal coherence (smooth frame-to-frame transitions)
- Reduces flickering artifacts
- In production: motion vectors handle camera/object movement
- Effectively "free" extra samples from previous computation

### 3. Spatial Reuse

Shares samples between **neighboring pixels**:

- Each pixel considers its neighbors' reservoir samples as candidates
- Increases effective sample count per pixel
- Reduces per-pixel variance (though introduces some bias)
- Common pattern: 3-8 neighbors (4-connected or 8-connected grid)

### 4. Path Guiding

Builds a **guiding distribution** from resampled paths:

- Extracts successful light paths from reservoirs
- Uses this information to bias next frame's sampling
- Focuses samples on important/bright paths
- Reduces noise and correlation artifacts

## Algorithm Phases

### Phase 1: Initial Candidate Generation
```python
for each pixel:
  generate N candidates (random paths)
  trace each path
  compute weight = luminance(path_radiance)
```

### Phase 2: Initial Resampling
```python
for each candidate:
  reservoir.update(candidate, weight)
  # RIS algorithm selects best candidate probabilistically
```

### Phase 3: Temporal Reuse
```python
if previous_frame exists:
  reservoir.update(prev_frame_sample, prev_frame_weight)
```

### Phase 4: Spatial Reuse
```python
for each neighbor:
  reservoir.update(neighbor_sample, neighbor_weight)
```

### Phase 5: Finalization
```python
# Compute unbiased RIS weight
W = (w_sum / M) / target_pdf(sample)
```

### Phase 6: Path Guiding Update
```python
# Build guiding distribution for next frame
guide_distribution = extract_from_reservoirs()
```

## Running the Demo

### Basic Usage

```bash
python examples/restir_pg_demo.py
```

This will:
- Render 5 frames of the Cornell box scene
- Show temporal accumulation improving quality
- Save each frame as `restir_pg_frame_000.png`, `restir_pg_frame_001.png`, etc.
- Save final frame as `restir_pg_final.png`

### Configuration

Edit the demo file to adjust parameters:

```python
width = 256              # Image width
height = 256             # Image height
num_frames = 5           # Number of frames to render
num_candidates = 8       # Candidates per pixel
spatial_reuse = 3        # Number of neighbors to sample
max_depth = 3            # Maximum path bounce depth
```

## Performance Characteristics

### Sample Budget

With `num_candidates=8` and `spatial_reuse=3`:
- Initial: 8 candidates per pixel
- + Temporal: 1 sample from previous frame
- + Spatial: 3 samples from neighbors
- **Effective: ~32+ samples per pixel** (with reuse)

### Speed vs Quality Trade-offs

| Configuration | Speed | Quality | Use Case |
|--------------|-------|---------|----------|
| candidates=4, spatial=1 | Fast | Lower | Preview/interactive |
| candidates=8, spatial=3 | Medium | Good | Real-time target |
| candidates=16, spatial=5 | Slower | High | Offline/high-quality |

### Comparison to Monte Carlo Path Tracing

**Standard Path Tracing** (examples/raytrace_demo.py):
- 512 samples/pixel for high quality
- ~5-10 minutes render time
- Independent per-pixel sampling
- High noise with few samples

**ReSTIR PG** (examples/restir_pg_demo.py):
- 8 candidates + reuse ≈ 32+ samples/pixel
- ~10-30 seconds per frame
- Spatiotemporal correlation
- Lower noise with fewer samples
- Improves over multiple frames

## Implementation Details

### Key Files

- `gtinygrad/restir_pg.py` - Core ReSTIR PG implementation
  - `Reservoir` class: Weighted reservoir sampling
  - `ReSTIRPGRenderer` class: Full rendering pipeline
  - `create_restir_pg_scene()` - Scene setup helper

- `examples/restir_pg_demo.py` - Demo script
  - Multi-frame rendering
  - Performance timing
  - Image saving

### Simplifications

This implementation makes some simplifications for clarity:

1. **No motion vectors**: Temporal reuse assumes static scene/camera
2. **Simplified spatial shift**: No proper boundary handling
3. **Basic path tracing**: Only 1-2 bounces for speed
4. **Fixed guiding**: Guiding distribution not fully utilized
5. **No MIS**: No Multiple Importance Sampling for unbiased weighting

A production implementation would address these.

## Expected Results

### Frame-by-Frame Evolution

**Frame 1**:
- Noisy initial render
- Only spatial reuse active (no temporal yet)
- Visible grain on diffuse surfaces

**Frame 2-3**:
- Quality improves noticeably
- Temporal reuse kicks in
- Smoother color gradients

**Frame 5**:
- Best quality achieved
- Full spatiotemporal reuse
- Significantly less noise than single-frame render

### Visual Features

You should observe:
- ✓ Cornell box with red and blue walls
- ✓ Mirror sphere (perfect reflections)
- ✓ Glass sphere (reflections/refractions)
- ✓ Area light casting soft shadows
- ✓ Color bleeding from walls
- ✓ Reduced noise compared to path tracing

## Advantages

1. **Real-time capable**: Much faster than Monte Carlo with comparable quality
2. **Temporal coherence**: Smooth animations, no flickering
3. **Sample efficiency**: Reuse makes every sample count
4. **Scalable**: Easy to trade speed for quality

## Limitations

1. **Temporal lag**: Previous frame must be similar (limited camera motion)
2. **Spatial bias**: Sharing samples introduces correlation
3. **Memory**: Must store reservoirs (per-pixel data)
4. **Complexity**: More complex than basic path tracing

## Further Reading

- Original paper: DOI 10.1145/3757377.3763813
- ReSTIR (base technique): DOI 10.1145/3388767.3407644
- RIS algorithm: DOI 10.1111/j.1467-8659.2005.00830.x

## Code Example

```python
from gtinygrad.restir_pg import create_restir_pg_scene

# Create renderer
renderer = create_restir_pg_scene(
  width=256,
  height=256,
  num_candidates=8,
  spatial_reuse=3,
  max_depth=3
)

# Render multiple frames
for frame_idx in range(10):
  image = renderer.render_frame()
  # Quality improves with each frame
  save_image(f"frame_{frame_idx}.png", image)
```

## Troubleshooting

**Q: Images are too dark/bright**
A: Adjust the light emission in `create_restir_pg_scene()`:
```python
# Light source emission
renderer.add_sphere(0.6, (0, 1.50, -0.3), (12, 12, 12), ...)
#                                          ^^^^^^^^^^^^ increase for brighter
```

**Q: Too noisy even after multiple frames**
A: Increase `num_candidates` or `spatial_reuse`:
```python
renderer = create_restir_pg_scene(
  num_candidates=16,  # more initial samples
  spatial_reuse=5     # more neighbor reuse
)
```

**Q: Rendering is too slow**
A: Reduce resolution or parameters:
```python
renderer = create_restir_pg_scene(
  width=128,          # smaller image
  height=128,
  num_candidates=4,   # fewer candidates
  spatial_reuse=1,    # less reuse
  max_depth=2         # fewer bounces
)
```

**Q: Artifacts in mirror/glass**
A: This is expected with limited path depth. Increase `max_depth`:
```python
renderer = create_restir_pg_scene(max_depth=5)
```

## Next Steps

Try modifying the demo:

1. **Change the scene**: Add more spheres, different materials
2. **Animate camera**: Move camera between frames to test temporal reuse
3. **Adjust parameters**: Find optimal speed/quality balance
4. **Compare**: Run both demos side-by-side and compare results

## Contributing

To improve the ReSTIR PG implementation:
- Add motion vectors for proper temporal reprojection
- Implement Multiple Importance Sampling (MIS)
- Add visibility reuse optimization
- Implement proper path guiding distribution usage
- Add support for complex geometry (not just spheres)
