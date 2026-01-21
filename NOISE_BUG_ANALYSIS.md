# Path Tracer Noise Bug Analysis

## Executive Summary

The path tracer has **high-frequency noise that doesn't reduce when increasing samples** because of three critical bugs:

1. **Russian roulette RNG is deterministic** - Same rays terminated for every sample
2. **Throughput formula is wrong** - Missing cos(θ) term and uses π instead of 2
3. **Hemisphere sampling is uniform but treated as cosine-weighted**

## Bug #1: Russian Roulette RNG Missing sample_idx (CRITICAL)

### Location
`gtinygrad/raytrace.py`, lines 455-456

### Current Code
```python
rr_random = ((x_coords * 7919 + y_coords * 3541 + depth * 2357 + sphere_idx) % 1009) / 1009.0
```

### Problem
The RNG seed **does not include `sample_idx`**, so it generates the same value for every sample at the same pixel/depth/sphere. This means:

- For pixel (100, 50) at depth 1, all 512 samples get `rr_random=0.6432`
- If survival_prob=0.5, all samples either survive or die together
- Creates identical noise patterns that **cannot average out**

### Evidence
```
For pixel (100, 50), depth=1, sphere_idx=0:
  Sample   0: rr_random=0.6432, survives=False
  Sample   1: rr_random=0.6432, survives=False
  Sample   2: rr_random=0.6432, survives=False
  Sample 100: rr_random=0.6432, survives=False
  Sample 500: rr_random=0.6432, survives=False
```

### Fix
Add `sample_idx` to the RNG seed:
```python
rr_random = ((x_coords * 7919 + y_coords * 3541 + depth * 2357 + sphere_idx + sample_idx * 5641) % 1009) / 1009.0
```

## Bug #2: Throughput Formula Causes Exponential Growth

### Location
`gtinygrad/raytrace.py`, line 447

### Current Code
```python
throughput = throughput * this_sphere_mask.where(color * math.pi, Tensor.ones(1, 1, 3))
```

Later combined with Russian roulette boost (line 462-463):
```python
rr_boost = rr_survive.unsqueeze(2).where(Tensor([1.0 / survival_prob]), Tensor([1.0]))
throughput = throughput * this_sphere_mask.where(rr_boost, Tensor.ones(1, 1, 3))
```

### Problem
The throughput **grows exponentially** instead of decreasing. For a white surface (albedo=0.75):

```
Bounce 1: throughput=4.71x
Bounce 2: throughput=22.21x
Bounce 3: throughput=104.65x
Bounce 4: throughput=493.13x
Bounce 5: throughput=2323.84x
```

This violates energy conservation and creates:
- Fireflies (extremely bright pixels)
- Numerical instability
- NaN/Inf propagation

### Root Cause
The current code uses uniform hemisphere sampling but with the wrong formula:

**Current**: `throughput *= color * π / survival_prob`

**Should be**: `throughput *= color * cos(θ) * 2 / survival_prob`

The current code:
1. Uses π instead of 2 (wrong constant for uniform hemisphere PDF = 1/(2π))
2. Missing the cos(θ) term from Lambert's law
3. This causes throughput to grow instead of shrink

### Correct Monte Carlo Integration

For **uniform hemisphere sampling**:
- PDF = 1/(2π)
- Lambertian BRDF = albedo/π
- Monte Carlo: L = BRDF × cos(θ) / PDF
- Therefore: throughput *= (albedo/π) × cos(θ) / (1/(2π)) = albedo × cos(θ) × 2

Where cos(θ) = dot(ray_direction, normal)

### Fix Option 1: Add cos(θ) term
```python
# Calculate cos(θ) term
cos_theta = (rand_dir * normal).sum(axis=2, keepdim=True).relu()

# Update throughput with correct formula
throughput = throughput * this_sphere_mask.where(color * cos_theta * 2.0, Tensor.ones(1, 1, 3))
```

### Fix Option 2: Use cosine-weighted sampling (cleaner)
Implement cosine-weighted hemisphere sampling so throughput just becomes:
```python
throughput *= color
```

This is simpler and matches the comment on line 446 that says "multiply by albedo * π" but should just be "albedo".

## Bug #3: Hemisphere Sampling Distribution Mismatch

### Location
`gtinygrad/raytrace.py`, lines 195-233 (sample_hemisphere function)

### Current Code
```python
# Create random direction in unit cube
rand_dir = Tensor.stack([rand_x, rand_y, rand_z], dim=2)
rand_len = (rand_dir * rand_dir).sum(axis=2, keepdim=True).sqrt()
rand_dir = rand_dir / rand_len  # Normalize to unit sphere

# Flip to correct hemisphere
dot_prod = (rand_dir * normal).sum(axis=2, keepdim=True)
rand_dir = (dot_prod < 0).where(-rand_dir, rand_dir)
```

### Problem
This creates **uniform hemisphere sampling** (equal probability for all directions), but the throughput formula assumes cosine-weighted sampling.

For physically correct diffuse reflection:
- Either use uniform sampling with `throughput *= albedo × cos(θ) × 2`
- Or use cosine-weighted sampling with `throughput *= albedo`

Current code does neither correctly.

### Fix
Implement cosine-weighted hemisphere sampling:
```python
def sample_cosine_hemisphere(normal: Tensor, ...) -> Tensor:
    """Sample direction with probability proportional to cos(θ)."""
    # Generate random numbers
    r1 = random_uniform(0, 1)  # for azimuth
    r2 = random_uniform(0, 1)  # for radius

    # Cosine-weighted sampling
    phi = 2 * π * r1
    r = sqrt(r2)
    x = r * cos(phi)
    y = r * sin(phi)
    z = sqrt(1 - r2)

    # Transform from tangent space to world space
    # (requires building orthonormal basis from normal)
    return world_direction
```

## Impact on Rendering

### Current Behavior
- Noise pattern is **identical** at 128 and 512 samples
- High-frequency speckle that doesn't converge
- Some pixels much brighter than they should be (fireflies)
- Image doesn't improve with more samples

### Expected Behavior After Fix
- Noise should decrease as 1/√N where N is sample count
- Going from 128 to 512 samples should reduce noise by ~2x
- Smooth convergence to ground truth
- No fireflies or bright outliers

## Verification Tests

After applying fixes, verify:

1. **RNG varies with sample_idx**:
   ```python
   # Should print different values
   for sample_idx in [0, 1, 2]:
       rr_random = compute_rr_random(100, 50, 0, 0, sample_idx)
       print(f"Sample {sample_idx}: {rr_random}")
   ```

2. **Throughput decreases with bounces**:
   ```python
   # For white surface, throughput should decay exponentially
   # After 5 bounces: ~0.24x (with survival_prob=0.5)
   # NOT 2300x like current code
   ```

3. **Noise reduces with samples**:
   ```
   128 samples: σ_noise ≈ X
   512 samples: σ_noise ≈ X/2  (since √(512/128) = 2)
   ```

## Priority

1. **CRITICAL**: Fix Bug #1 (Russian roulette RNG) - This alone should make noise convergence work
2. **HIGH**: Fix Bug #2 (throughput formula) - Prevents fireflies and ensures correct brightness
3. **MEDIUM**: Fix Bug #3 (sampling distribution) - For physical correctness

Bug #1 must be fixed for any noise reduction to occur. Bugs #2 and #3 affect image correctness but not convergence.

## Additional Notes

### Why Camera Jitter Works
The camera jitter (lines 147-151) correctly includes `sample_idx`:
```python
random_offset_x = ((sample_idx * 7919 + x_coords * 3541) % 1009) / 1009.0
```
This is why antialiasing works, but path sampling doesn't.

### Why Hemisphere Sampling Partially Works
The hemisphere sampling (lines 211-225) includes `sample_idx * 3541`:
```python
random_seed = depth * 1009 + sphere_idx * 7919 + sample_idx * 3541
```
This provides some variation, but the wrong throughput formula causes other issues.

### Performance Impact
Fixing these bugs will not impact performance - all changes are to the RNG seeding and multiplication constants. Runtime should remain the same while image quality dramatically improves.
