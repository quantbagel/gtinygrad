# Path Tracer Noise Bug - Executive Summary

## Problem
The path tracer produces **identical high-frequency noise at 128 and 512 samples**. This indicates a fundamental bug where increasing samples does not reduce noise, violating Monte Carlo convergence principles.

## Root Cause
**Russian roulette RNG is deterministic across samples** because it's missing `sample_idx` in the random seed.

## Evidence

### Test Results
Run `python3 diagnose_noise.py` to see:

```
Testing pixel (100, 50) at depth=1, sphere_idx=0

Sample     rr_random    Survives (p=0.5)
----------------------------------------
0          0.6432       False
1          0.6432       False
2          0.6432       False
...
511        0.6432       False

Unique rr_random values: 1/512
```

**All 512 samples get the identical random number!**

### Why This Breaks Noise Reduction

Monte Carlo integration reduces noise by averaging independent samples:
- Expected: `noise ∝ 1/√N` where N is sample count
- With 512 samples vs 128 samples: noise should reduce by 2x (√4 = 2)

But with deterministic RNG:
- All samples take identical paths through the scene
- All samples terminate at the same bounces
- All samples produce the same radiance value
- Averaging produces the same result regardless of N

**Result**: Noise pattern is frozen and cannot average out.

## Three Critical Bugs

### Bug #1: Russian Roulette RNG Missing sample_idx (CRITICAL)
**Location**: `/Users/bagel/Desktop/everything/projects/gtinygrad/gtinygrad/raytrace.py:455`

**Current code**:
```python
rr_random = ((x_coords * 7919 + y_coords * 3541 + depth * 2357 + sphere_idx) % 1009) / 1009.0
```

**Problem**: No `sample_idx` dependency → all samples get same random value

**Fix**:
```python
rr_random = ((x_coords * 7919 + y_coords * 3541 + depth * 2357 + sphere_idx + sample_idx * 5641) % 1009) / 1009.0
```

### Bug #2: Throughput Formula Causes Explosion (HIGH)
**Location**: `/Users/bagel/Desktop/everything/projects/gtinygrad/gtinygrad/raytrace.py:447`

**Current code**:
```python
throughput = throughput * this_sphere_mask.where(color * math.pi, Tensor.ones(1, 1, 3))
```

**Problem**: Throughput grows exponentially instead of decaying

| Depth | Throughput (Current) | Throughput (Correct) |
|-------|---------------------|----------------------|
| 0     | 2.95x               | 0.94x                |
| 1     | 8.67x               | 0.88x                |
| 2     | 40.88x              | 1.32x                |
| 3     | 192.63x             | 1.98x                |
| 4     | 907.75x             | 2.97x                |
| 5     | **4277.67x**        | **4.45x**            |

**Current formula causes 960x overbright!**

**Fix** (for cosine-weighted sampling):
```python
throughput = throughput * this_sphere_mask.where(color, Tensor.ones(1, 1, 3))
```

**Alternative fix** (keep uniform sampling, add cos term):
```python
cos_theta = (rand_dir * normal).sum(axis=2, keepdim=True).relu()
throughput = throughput * this_sphere_mask.where(color * cos_theta * 2.0, Tensor.ones(1, 1, 3))
```

### Bug #3: Hemisphere Sampling Distribution Mismatch (MEDIUM)
**Location**: `/Users/bagel/Desktop/everything/projects/gtinygrad/gtinygrad/raytrace.py:195-233`

**Problem**: Code uses uniform hemisphere sampling but throughput formula assumes cosine-weighted

**Current approach**:
- Sample uniform hemisphere (equal probability all directions)
- Use throughput formula: `color * π`

**Should be one of**:
1. Uniform sampling with: `color * cos(θ) * 2`
2. Cosine-weighted sampling with: `color`

Option 2 is simpler and standard in path tracers.

## Impact

### Before Fix
- ❌ Noise identical at 128 and 512 samples
- ❌ High-frequency speckle that doesn't converge
- ❌ Fireflies (extremely bright pixels) from throughput explosion
- ❌ Wasted computation (more samples don't help)

### After Fix
- ✅ Noise reduces as 1/√N
- ✅ 512 samples = 2x cleaner than 128 samples
- ✅ Smooth convergence to ground truth
- ✅ No fireflies or numerical issues
- ✅ More samples = better quality (as expected)

## Verification

After applying fixes, run these tests:

### 1. RNG Variation
```python
# Should print different values for each sample
for sample_idx in [0, 1, 2]:
    rr = compute_rr_random(100, 50, 1, 0, sample_idx)
    print(f"Sample {sample_idx}: {rr}")
```

Expected output:
```
Sample 0: 0.6432
Sample 1: 0.2339  # Different!
Sample 2: 0.8246  # Different!
```

### 2. Throughput Decay
```python
# After 5 bounces, throughput should be <10x, not 1000x+
```

### 3. Visual Convergence
Render at different sample counts:
- 64 samples: noisy
- 128 samples: less noisy (√2 better)
- 256 samples: even less noisy (√2 better again)
- 512 samples: smooth (√2 better again)

## Priority

1. **CRITICAL**: Fix Bug #1 (RR RNG) - Required for any noise reduction
2. **HIGH**: Fix Bug #2 (throughput) - Prevents fireflies, ensures correct brightness
3. **MEDIUM**: Fix Bug #3 (sampling) - For physical correctness

Bug #1 must be fixed first. Without it, no amount of sampling will reduce noise.

## Files

- **Analysis**: `NOISE_BUG_ANALYSIS.md` (detailed technical explanation)
- **Diagnostic**: `diagnose_noise.py` (run to see evidence)
- **Fix Required**: `gtinygrad/raytrace.py` (lines 447, 455)

## Quick Test

```bash
# See the bugs demonstrated
python3 diagnose_noise.py

# Current behavior (noise doesn't reduce)
python3 examples/raytrace_demo.py  # Uses 512 samples, still noisy

# After fix (noise should reduce properly)
python3 examples/raytrace_demo.py  # Should be much cleaner
```

## Expected Fix Difficulty

- Bug #1: **Trivial** - Add `+ sample_idx * 5641` to one line
- Bug #2: **Trivial** - Change `* math.pi` to nothing (for cosine-weighted)
- Bug #3: **Easy** - Implement cosine-weighted hemisphere sampling (optional improvement)

Total fix time: ~5 minutes for critical bugs

## Mathematical Background

Monte Carlo integration:
```
I = ∫ f(x) dx ≈ (1/N) Σ f(xᵢ) / p(xᵢ)
```

For rendering:
```
L = ∫ BRDF × Lᵢ × cos(θ) dω
```

For Lambertian BRDF with cosine-weighted sampling:
```
throughput *= albedo
```

The current code uses `albedo * π` which is π times too large, causing the exponential explosion when combined with Russian roulette boost factors.
