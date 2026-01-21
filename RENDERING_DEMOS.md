# gtinygrad Rendering Demos

This directory contains advanced rendering demos showcasing state-of-the-art techniques implemented in tinygrad.

## Available Rendering Techniques

### 1. Monte Carlo Path Tracing (`raytrace_demo.py`)

Classic unbiased path tracing with global illumination.

**Algorithm:** Monte Carlo path tracing with next event estimation
**Best for:** High-quality offline rendering, physically accurate lighting

**Features:**
- Unbiased Monte Carlo integration
- Next event estimation for direct lighting
- Russian roulette path termination
- Multiple samples per pixel for smooth results
- Global illumination with color bleeding
- Soft shadows from area lights
- Support for diffuse, specular, and refractive materials

**Usage:**
```bash
python3 examples/raytrace_demo.py
```

**Configuration:**
Edit the script to adjust:
- Resolution (default: 256x256)
- Samples per pixel (default: 512 for high quality)
- Max ray depth (default: 5)

**Output:** `cornell_box.png` - Classic Cornell box with mirror and glass spheres

**Rendering time:** Several minutes for 512 samples/pixel (high quality)

**Technical details:**
- Pure path tracing - no caching or reuse
- Each sample is independent (unbiased)
- Converges to ground truth with enough samples
- Noise decreases as O(1/sqrt(N)) with N samples

---

### 2. ReSTIR PG Path Guiding (`restir_pg_demo.py`)

Real-time path guiding using spatiotemporal reservoir resampling.

**Algorithm:** ReSTIR PG (Reservoir-based Spatiotemporal Importance Resampling for Path Guiding)
**Best for:** Real-time/interactive rendering, progressive accumulation

**Features:**
- Reservoir-based importance sampling (RIS)
- Temporal reuse across frames
- Spatial reuse between neighboring pixels
- Path guiding distribution built from resampled paths
- Progressive quality improvement over frames
- Lower noise than standard path tracing with same sample count

**Usage:**
```bash
python3 examples/restir_pg_demo.py
```

**Configuration:**
Edit the script to adjust:
- Number of frames (default: 5)
- Candidates per pixel (default: 8)
- Spatial reuse neighbors (default: 3)
- Max path depth (default: 3)

**Output:**
- `restir_pg_frame_000.png` through `restir_pg_frame_004.png` (per-frame results)
- `restir_pg_final.png` (final accumulated result)

**Rendering time:** ~10-20 seconds per frame (256x256)

**Technical details:**
- Each pixel maintains a weighted reservoir
- Temporal reuse resamples previous frame's paths
- Spatial reuse shares samples between neighbors
- RIS weights ensure unbiased estimation (with proper target PDF)
- Effective sample count: candidates × (1 + spatial_neighbors)

**Key advantages over path tracing:**
- Faster convergence with temporal accumulation
- Spatial sharing reduces per-pixel variance
- Suitable for interactive frame rates
- Quality improves progressively over frames

**Reference:** "ReSTIR PG" (DOI: 10.1145/3757377.3763813)

---

### 3. Continuous Gaussian Photon Fields (`photon_fields_demo.py`)

Photon mapping using continuous Gaussian primitives for caustics.

**Algorithm:** Gaussian Photon Fields (photon mapping with continuous reconstruction)
**Best for:** Caustics, specular-diffuse interactions, multi-view rendering

**Features:**
- Photons represented as 3D Gaussian primitives (not discrete particles)
- Light tracing to build photon field (preprocessing)
- Continuous radiance reconstruction via Gaussian queries
- Particularly effective for caustics (light focused through glass)
- View-independent field (efficient multi-view rendering)
- Smooth illumination without discrete photon artifacts

**Usage:**
```bash
python3 examples/photon_fields_demo.py
```

**Configuration:**
Edit the script to adjust:
- Number of photons (default: 5000, increase for better quality)
- Photon radius (default: 0.15, decrease for sharper caustics)
- Samples per pixel for final gather (default: 16)
- Resolution (default: 192x192)

**Note:** Photon field building is memory-intensive. Start with default settings and increase gradually.

**Output:** `photon_fields_caustics.png` - Scene with glass sphere creating caustics

**Rendering time:** (192×192, 5000 photons, 16 samples)
- Photon field building: ~2-3 minutes (one-time preprocessing)
- Final gathering: ~30-45 seconds
- Total: ~3-4 minutes

For higher quality (256×256, 10000+ photons), expect 10-15 minutes total.

**Scene highlights:**
- Glass sphere focuses light onto diffuse floor (caustics)
- Mirror sphere creates reflections
- Small diffuse sphere receives focused light
- Point light source above creates focused patterns

**Technical details:**
- **Phase 1 (Preprocessing):** Light tracing
  - Emit photons from light sources
  - Trace through scene, bouncing off surfaces
  - Deposit Gaussian photons on diffuse surfaces
  - Each photon: position, flux, direction, radius

- **Phase 2 (Rendering):** Final gathering
  - For each camera ray hitting a diffuse surface:
  - Query photon field at hit point
  - Sum contributions from nearby Gaussian photons
  - Each Gaussian: radiance = flux × exp(-dist²/2σ²) × cos(θ) / (πσ²)

**Key advantages over discrete photon mapping:**
- No visible "photon splats" or discretization artifacts
- Continuous reconstruction enables arbitrary query positions
- View-independent (photon field can be reused for any camera angle)
- Better multi-view consistency than discrete particles
- Smoother caustics without needing millions of photons

**Key advantages over path tracing for caustics:**
- Much faster than dense path tracing (avoids hard-to-find paths)
- Excels at specular-diffuse-diffuse (SDS) paths
- Efficiently handles focused light (caustics)
- Can achieve similar quality with fewer total samples

**Reference:** "From Particles to Fields: Reframing Photon Mapping with Continuous Gaussian Photon Fields" (arXiv:2512.12459, Dec 2025)

---

## Comparison Matrix

| Feature | Path Tracing | ReSTIR PG | Gaussian Photon Fields |
|---------|--------------|-----------|----------------------|
| **Accuracy** | Unbiased | Slightly biased | Biased |
| **Convergence** | O(1/√N) | Faster (reuse) | Fast for caustics |
| **Caustics** | Slow | Slow | Fast |
| **Real-time** | No | Yes | Hybrid |
| **Memory** | Low | Medium | High (photon storage) |
| **Preprocessing** | None | None | Light tracing |
| **Multi-view** | Rerender | Rerender | Reuse field |
| **Best use case** | Offline quality | Interactive | Caustics + multi-view |

---

## Which Demo Should I Use?

**Choose Path Tracing if:**
- You need unbiased, physically accurate results
- You have time for high sample counts (minutes)
- You want predictable convergence behavior
- You don't need real-time interaction

**Choose ReSTIR PG if:**
- You need interactive or real-time rendering
- You want progressive quality improvement
- You're rendering animations with temporal coherence
- You want lower noise with fewer samples

**Choose Gaussian Photon Fields if:**
- Your scene has caustics (glass, mirrors, water)
- You need multi-view rendering of the same scene
- You want smooth, continuous illumination
- You can afford preprocessing time
- You need fast caustics rendering

---

## Dependencies

All demos require:
```bash
pip install tinygrad Pillow numpy
```

**Optional:** For interactive ReSTIR PG visualization, you could extend the demo with pygame.

---

## Running All Demos

To render all three demos and compare results:

```bash
# High-quality path tracing (slow but accurate)
python3 examples/raytrace_demo.py

# Progressive path guiding (faster, lower noise)
python3 examples/restir_pg_demo.py

# Caustics with photon fields (best for focused light)
python3 examples/photon_fields_demo.py
```

Compare outputs:
- `cornell_box.png` - Path tracing ground truth
- `restir_pg_final.png` - ReSTIR PG with temporal accumulation
- `photon_fields_caustics.png` - Gaussian photon field caustics

---

## Performance Tips

### Path Tracing
- Reduce samples per pixel for faster preview (64-128)
- Increase for final render (512+)
- Use max_depth=3 for faster renders
- Realize tensors periodically to avoid huge computation graphs

### ReSTIR PG
- More candidates = better quality but slower
- More spatial reuse = faster convergence but slight bias
- Render more frames for better temporal accumulation
- Works best with stable camera (temporal coherence)

### Gaussian Photon Fields
- More photons = better caustics quality
- Smaller photon radius = sharper caustics
- Balance photon count vs. radius for quality/performance
- Photon field is reusable across views (fast multi-view)
- Consider limiting max_photons in query for speed

---

## Technical Implementation

All demos use:
- **tinygrad tensors** for computation
- **Sphere primitives** for geometry (could extend to triangles)
- **Ray-sphere intersection** with analytical solution
- **Material system** (diffuse, specular, refractive)
- **No external rendering libraries** - pure tinygrad

The implementations demonstrate:
- How to structure rendering algorithms in tinygrad
- Efficient batched computation for images
- Managing computation graph size with `.realize()`
- Different sampling strategies (importance sampling, RIS, photon tracing)
- Balancing quality vs. performance trade-offs

---

## Extending the Demos

### Add New Geometry
Extend the `Scene` class to support:
- Triangle meshes (SAH BVH for acceleration)
- Planes, boxes, other primitives
- Instancing for complex scenes

### Add New Materials
Implement in the material system:
- Glossy/rough materials (microfacet BRDFs)
- Subsurface scattering
- Emissive textures
- Measured BRDF data

### Add New Features
Possible extensions:
- Depth of field (aperture sampling)
- Motion blur (temporal sampling)
- Textures (UV mapping)
- Environment lighting (HDR maps)
- Denoising (AI-based or traditional)

---

## References

1. **Path Tracing:**
   - Kajiya, "The Rendering Equation" (1986)
   - Smallpt by Kevin Beason (compact reference implementation)

2. **ReSTIR PG:**
   - Ouyang et al., "ReSTIR PG: Path Guiding with Spatiotemporally Resampled Paths"
   - DOI: 10.1145/3757377.3763813

3. **Gaussian Photon Fields:**
   - "From Particles to Fields: Reframing Photon Mapping with Continuous Gaussian Photon Fields"
   - arXiv:2512.12459 (Dec 2025)
   - Distills photon mapping into reusable Gaussian primitives
   - Enables efficient multi-view caustics rendering

---

## Troubleshooting

### Out of Memory
- Reduce resolution
- Reduce samples/photons
- Call `.realize()` more frequently to break computation graphs
- Use smaller photon radius (fewer photons queried per pixel)

### Slow Rendering
- Start with low quality settings
- Profile with DEBUG=1 to see kernel timing
- Ensure you're using GPU (DEVICE=CUDA/AMD/METAL)
- Consider disabling SPEC verification in production

### Wrong Colors/Artifacts
- Check gamma correction (should be applied once at end)
- Verify material properties (colors in [0,1])
- Ensure normals are normalized
- Add ray offset to prevent self-intersection (0.001 epsilon)

### Photon Field Issues
- If caustics are blurry: decrease photon_radius
- If caustics are noisy: increase num_photons
- If no caustics visible: check light tracing (ensure photons reach diffuse surfaces)
- If too bright: adjust flux scaling in light tracing

---

## Future Work

Potential additions to the rendering suite:
- Bidirectional path tracing (BDPT)
- Metropolis light transport (MLT)
- Vertex connection and merging (VCM)
- Neural radiance caching
- Wavefront path tracing (GPU optimization)
- Hardware ray tracing acceleration (RTX, RDNA)

---

For more information on gtinygrad's 3D rendering capabilities, see:
- `gtinygrad/README.md` - Library overview
- `RESTIR_PG.md` - Detailed ReSTIR PG documentation
- `examples/README_DEMO.md` - Interactive 3D demos (rasterization)
