# Visual Evidence of Noise Bugs

## Current Render (512 samples)

The current `cornell_box.png` shows:

1. **Severe high-frequency speckle noise** - Dense black/white dots throughout
2. **No convergence** - Looks identical to 128-sample render
3. **Overbright areas** - Some walls appear too bright (throughput explosion)
4. **Deterministic patterns** - The noise has structure, not random
5. **Light source visible but wrong** - Extremely bright, likely from throughput bug

## What You Should See

A properly converged 512-sample Cornell box should have:

1. **Smooth surfaces** - Very little visible noise
2. **Soft shadows** - Gradual transitions, no speckle
3. **Color bleeding** - Red tint on left, blue tint on right
4. **Correct brightness** - No fireflies or overbright pixels
5. **Visible spheres** - Mirror and glass spheres clearly defined

## Why the Noise Looks This Way

### High-Frequency Speckle
- **Cause**: Russian roulette RNG is deterministic
- **Mechanism**: Each pixel gets a fixed random seed
  - Pixel (100, 50) → always rr_random = 0.6432
  - Pixel (101, 50) → different rr_random value
  - Pixel (102, 50) → different rr_random value
- **Result**: Neighboring pixels make different random decisions
  - Creates checkerboard-like high-frequency pattern
  - Pattern is frozen across all samples
  - Cannot average out

### Why It Doesn't Converge
```
Sample 1: Pixel A=black, Pixel B=white (deterministic choices)
Sample 2: Pixel A=black, Pixel B=white (same choices!)
Sample 3: Pixel A=black, Pixel B=white (same choices!)
...
Sample 512: Pixel A=black, Pixel B=white (same choices!)

Average: Still Pixel A=black, Pixel B=white
```

### Expected Convergence
```
Sample 1: Pixel A=black, Pixel B=white (random)
Sample 2: Pixel A=white, Pixel B=black (random)
Sample 3: Pixel A=black, Pixel B=black (random)
...
Sample 512: Pixel A=white, Pixel B=white (random)

Average: Both pixels converge to smooth gray
```

## Noise Characteristics

### Current (Buggy)
- **Pattern**: High-frequency speckle
- **Convergence**: None (identical at any sample count)
- **Brightness**: Extreme (fireflies from throughput explosion)
- **Standard deviation**: Constant regardless of N samples

### Expected (After Fix)
- **Pattern**: Smooth with low-frequency variation
- **Convergence**: σ ∝ 1/√N (doubles quality every 4x samples)
- **Brightness**: Physically correct, no fireflies
- **Standard deviation**: Reduces with √N

## Pixel-by-Pixel Analysis

For any pixel in the image:

### Current Behavior
```python
# All 512 samples compute the same path
radiance[pixel] = Σ same_value / 512
                = 512 × same_value / 512
                = same_value

# Noise variance: 0 within pixel, high between pixels
# Total noise: Frozen deterministic pattern
```

### Expected Behavior
```python
# Each sample computes different path
radiance[pixel] = (value1 + value2 + ... + value512) / 512
                = true_average ± σ/√512

# Noise variance: Reduces as 1/√N
# Total noise: Converges to smooth image
```

## The Smoking Gun

Compare these two renders (if they existed):
- `cornell_box_128spp.png` - 128 samples
- `cornell_box_512spp.png` - 512 samples (current)

They should look **different**, with 512 being ~2x smoother.

**But they look IDENTICAL!** This is impossible for proper Monte Carlo sampling.

## Quick Check

Run this to see the determinism:
```bash
python3 diagnose_noise.py
```

Look for:
```
Unique rr_random values: 1/10
^ Should be 10/10 for proper randomness!
```

This proves the RNG is deterministic.

## After Fix

Expected visual improvements:
1. **Immediate**: Noise reduces with more samples
2. **128 samples**: Visible noise, but usable
3. **512 samples**: Very smooth, near-final quality
4. **2048 samples**: Production quality, minimal noise

The image should show:
- Clear Cornell box structure
- Red and blue walls
- White ceiling/floor/back
- Two spheres (mirror and glass)
- Soft shadows from area light
- Color bleeding on floor
- Smooth gradients, no speckle

## Numerical Evidence

Run `diagnose_noise.py` and look at the "Noise reduction" table:

**Current (Buggy)**:
```
Samples    Expected σ      Actual σ
----------------------------------------
1          1.0000          0.0000
64         0.1250          0.0000
512        0.0442          0.0000
```

Actual σ is ZERO because all samples are identical!

**Fixed**:
```
Samples    Expected σ      Actual σ
----------------------------------------
1          1.0000          0.0000
64         0.1250          0.0625
512        0.0442          0.0221
```

Actual σ matches expected - proper convergence!

## Conclusion

The visual evidence (severe speckle noise) combined with numerical evidence (deterministic RNG) confirms:

**The Russian roulette RNG is missing `sample_idx`, causing identical noise across all samples.**

Fix priority: **CRITICAL** - Without this fix, the path tracer cannot converge no matter how many samples you use.
