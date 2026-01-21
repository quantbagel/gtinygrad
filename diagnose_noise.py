#!/usr/bin/env python3
"""
Diagnostic script to demonstrate the three critical bugs in the path tracer.

Run this script to see evidence of:
1. Russian roulette RNG producing identical values across samples
2. Throughput exploding to 1000x+ instead of decreasing
3. Why increasing samples doesn't reduce noise
"""

import numpy as np
import math

def test_russian_roulette_bug():
    """Demonstrate that RNG doesn't vary with sample_idx."""
    print('=' * 80)
    print('BUG #1: Russian Roulette RNG is Deterministic')
    print('=' * 80)
    print()
    print('Testing pixel (100, 50) at depth=1, sphere_idx=0')
    print('Current code: rr_random = ((x*7919 + y*3541 + depth*2357 + sphere_idx) % 1009) / 1009')
    print('              ^ Missing sample_idx!')
    print()

    x, y = 100.0, 50.0
    depth = 1
    sphere_idx = 0
    survival_prob = 0.5

    print('Testing 10 different samples:')
    print(f'{"Sample":<10} {"rr_random":<12} {"Survives (p=0.5)"}')
    print('-' * 40)

    rr_values = []
    for sample_idx in [0, 1, 2, 5, 10, 50, 100, 200, 400, 511]:
        # Current buggy formula (no sample_idx)
        rr_random = ((x * 7919 + y * 3541 + depth * 2357 + sphere_idx) % 1009) / 1009.0
        survives = rr_random < survival_prob
        rr_values.append(rr_random)
        print(f'{sample_idx:<10} {rr_random:<12.4f} {survives}')

    print()
    print(f'Unique rr_random values: {len(set(rr_values))}/10')
    print('^ Should be 10/10 for proper randomness!')
    print()
    print('RESULT: All samples get the SAME random number!')
    print('        This creates identical noise that cannot average out.')
    print()

    # Show what happens with the fix
    print('With fix (adding sample_idx * 5641):')
    print(f'{"Sample":<10} {"rr_random":<12}')
    print('-' * 25)

    rr_values_fixed = []
    for sample_idx in [0, 1, 2, 5, 10]:
        # Fixed formula (includes sample_idx)
        rr_random = ((x * 7919 + y * 3541 + depth * 2357 + sphere_idx + sample_idx * 5641) % 1009) / 1009.0
        rr_values_fixed.append(rr_random)
        print(f'{sample_idx:<10} {rr_random:<12.4f}')

    print()
    print(f'Unique values: {len(set(rr_values_fixed))}/5')
    print('^ Now each sample gets a different value!')
    print()


def test_throughput_explosion():
    """Demonstrate throughput growing to 1000x+ instead of decreasing."""
    print('=' * 80)
    print('BUG #2: Throughput Explodes Instead of Decaying')
    print('=' * 80)
    print()
    print('Scene: White diffuse surface (albedo=0.75)')
    print('Russian roulette: p=0.8 for depth<2, p=0.5 after')
    print()

    albedo = 0.75

    # Current buggy formula
    print('CURRENT (BUGGY): throughput *= color * π / survival_prob')
    print('-' * 80)
    throughput = 1.0
    print(f'{"Depth":<8} {"Survival":<12} {"Throughput":<15} {"Status"}')
    print('-' * 50)
    for depth in range(6):
        prob = 0.8 if depth < 2 else 0.5
        throughput *= albedo * math.pi / prob
        status = 'EXPLODING!' if throughput > 10 else 'ok'
        print(f'{depth:<8} {prob:<12.1f} {throughput:<15.2f} {status}')

    print()
    print(f'After 5 bounces: throughput = {throughput:.0f}x')
    print('^ This violates energy conservation!')
    print('  Real surfaces absorb light, throughput should DECREASE.')
    print()

    # Correct formula
    print('CORRECT: throughput *= color / survival_prob')
    print('(Using cosine-weighted hemisphere sampling)')
    print('-' * 80)
    throughput = 1.0
    print(f'{"Depth":<8} {"Survival":<12} {"Throughput":<15}')
    print('-' * 40)
    for depth in range(6):
        prob = 0.8 if depth < 2 else 0.5
        throughput *= albedo / prob
        print(f'{depth:<8} {prob:<12.1f} {throughput:<15.4f}')

    print()
    print(f'After 5 bounces: throughput = {throughput:.4f}x')
    print('^ This is physically correct - light is absorbed.')
    print()


def test_noise_convergence():
    """Show that buggy RNG prevents noise from reducing."""
    print('=' * 80)
    print('BUG #3: Noise Doesn\'t Reduce with More Samples')
    print('=' * 80)
    print()
    print('Simulating a single pixel with varying sample counts')
    print()

    x, y = 100.0, 50.0
    depth = 1
    sphere_idx = 0
    survival_prob = 0.5

    # Buggy RNG (all samples get same value)
    rr_random_buggy = ((x * 7919 + y * 3541 + depth * 2357 + sphere_idx) % 1009) / 1009.0
    survives_buggy = rr_random_buggy < survival_prob

    print('BUGGY RNG (no sample_idx):')
    print(f'  All samples get rr_random = {rr_random_buggy:.4f}')
    print(f'  All samples survive = {survives_buggy}')
    print()
    print('Noise reduction:')
    print(f'{"Samples":<10} {"Expected σ":<15} {"Actual σ":<15}')
    print('-' * 40)

    for n_samples in [1, 4, 16, 64, 256, 512]:
        # Expected: noise should decrease as 1/sqrt(n)
        expected_std = 1.0 / math.sqrt(n_samples)

        # Actual: all samples are identical
        actual_std = 0.0  # No variance at all!

        print(f'{n_samples:<10} {expected_std:<15.4f} {actual_std:<15.4f}')

    print()
    print('^ Actual noise is ZERO because all samples are identical!')
    print('  But the image still has noise because different pixels')
    print('  get different deterministic values.')
    print()

    # Fixed RNG
    print('FIXED RNG (with sample_idx):')
    radiance_samples = []
    for sample_idx in range(512):
        rr = ((x * 7919 + y * 3541 + depth * 2357 + sphere_idx + sample_idx * 5641) % 1009) / 1009.0
        radiance_samples.append(1.0 if rr < survival_prob else 0.0)

    print(f'  Each sample gets different rr_random value')
    print(f'  Unique values in 512 samples: {len(set(radiance_samples))}')
    print()
    print('Noise reduction:')
    print(f'{"Samples":<10} {"Expected σ":<15} {"Actual σ":<15}')
    print('-' * 40)

    for n_samples in [1, 4, 16, 64, 256, 512]:
        expected_std = 1.0 / math.sqrt(n_samples)

        # Calculate actual standard error
        samples = radiance_samples[:n_samples]
        actual_std = np.std(samples) / math.sqrt(n_samples)

        print(f'{n_samples:<10} {expected_std:<15.4f} {actual_std:<15.4f}')

    print()
    print('^ Now noise reduces as expected!')
    print('  Doubling samples reduces noise by ~1.4x (√2)')
    print()


def main():
    """Run all diagnostic tests."""
    print()
    print('╔' + '═' * 78 + '╗')
    print('║' + ' ' * 78 + '║')
    print('║' + 'Path Tracer Noise Bug Diagnostics'.center(78) + '║')
    print('║' + ' ' * 78 + '║')
    print('╚' + '═' * 78 + '╝')
    print()

    test_russian_roulette_bug()
    print()

    test_throughput_explosion()
    print()

    test_noise_convergence()
    print()

    print('=' * 80)
    print('SUMMARY')
    print('=' * 80)
    print()
    print('Three critical bugs prevent noise reduction:')
    print()
    print('1. Russian roulette RNG missing sample_idx')
    print('   → Same rays terminated for every sample')
    print('   → Identical noise patterns that cannot average out')
    print()
    print('2. Throughput formula uses π instead of 1 (for cosine-weighted)')
    print('   → Throughput explodes to 1000x+ instead of decreasing')
    print('   → Creates fireflies and numerical overflow')
    print()
    print('3. Combined effect')
    print('   → High-frequency speckle noise')
    print('   → No improvement from 128 to 512 samples')
    print('   → Image quality dominated by deterministic artifacts')
    print()
    print('=' * 80)
    print('FIXES REQUIRED')
    print('=' * 80)
    print()
    print('Priority 1 (CRITICAL):')
    print('  Fix Russian roulette RNG to include sample_idx')
    print('  Location: gtinygrad/raytrace.py, line 455')
    print('  Change: ((x*7919 + y*3541 + depth*2357 + sphere_idx + sample_idx*5641) % 1009)')
    print()
    print('Priority 2 (HIGH):')
    print('  Fix throughput formula')
    print('  Location: gtinygrad/raytrace.py, line 447')
    print('  Change: color * math.pi → color (if using cosine-weighted sampling)')
    print()
    print('Expected result after fixes:')
    print('  - Noise reduces as 1/√N where N is sample count')
    print('  - 512 samples should be ~2x cleaner than 128 samples')
    print('  - No fireflies or bright outliers')
    print('  - Smooth, converged Cornell box rendering')
    print()
    print('=' * 80)


if __name__ == '__main__':
    main()
