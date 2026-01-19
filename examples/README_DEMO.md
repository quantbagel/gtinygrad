# gtinygrad 3D Rendering Demo

This directory contains demo applications showcasing the gtinygrad 3D graphics library.

## Available Demos

### demo_simple.py

A minimal demonstration of the rendering pipeline without external dependencies.

**Features:**
- Rotating cube and sphere
- Multiple objects in a scene
- Camera positioning and view matrices
- Shader-based lighting using the gtinygrad lighting system
- TinyJit compilation (optional)

**Usage:**
```bash
python3 examples/demo_simple.py
```

**No dependencies required** - works with just tinygrad!

### demo.py

A full-featured demo with image/GIF output and optional interactive mode.

**Features:**
- All features from demo_simple.py
- Animated GIF output
- Interactive mode with pygame (optional)
- Keyboard controls for pause/resume
- Frame-by-frame rendering

**Dependencies:**
```bash
pip install Pillow          # Required for GIF output
pip install pygame          # Optional for interactive mode
```

**Usage:**

Generate an animated GIF (60 frames):
```bash
python3 examples/demo.py --frames 60
```

Interactive mode (requires pygame):
```bash
python3 examples/demo.py --interactive
```

Custom resolution:
```bash
python3 examples/demo.py --width 1920 --height 1080 --frames 120
```

View all options:
```bash
python3 examples/demo.py --help
```

**Controls (Interactive Mode):**
- `ESC`: Exit
- `SPACE`: Pause/Resume animation

## What the Demo Showcases

The rendering demo demonstrates the key features of gtinygrad:

1. **3D Shape Primitives**
   - `create_cube()` - generates a cube with proper normals
   - `create_sphere()` - generates a UV sphere with configurable resolution

2. **Camera System**
   - Position and rotation control
   - Look-at functionality
   - Perspective projection with configurable FOV

3. **Transformation System**
   - Translation, rotation, and scale matrices
   - Model-View-Projection (MVP) matrix composition
   - Per-object transformations for animation

4. **Lighting System** (from Issue #5)
   - Directional lights
   - Ambient + diffuse lighting model
   - Normal-based shading

5. **Shader Pipeline**
   - Vertex shader for transformations
   - Fragment shader for lighting calculations
   - TinyJit compilation for performance (optional)

6. **Rendering Pipeline**
   - Multiple objects in a scene
   - Proper depth handling
   - Color buffer output

## Performance Notes

### TinyJit Compilation

TinyJit provides significant performance improvements by compiling shader operations to optimized kernels. However, it has a limitation: **all input tensors must have the same shape**.

For demos with variable-sized meshes (different vertex counts), we disable JIT:
```python
renderer = Renderer(width=800, height=600, use_jit=False)
```

For maximum performance with fixed-size meshes:
```python
renderer = Renderer(width=800, height=600, use_jit=True)
```

## Implementation Details

### Animation

The demos animate objects by computing rotation matrices based on time:

```python
time = frame_idx / 30.0 * math.pi  # Time in radians

# Rotate on Y axis
rot_y = time * rotation_speed
rotation_matrix = rotation_matrix_y(rot_y)

# Apply transformation
model_matrix = translation @ rotation
```

### Rendering Loop

Each frame:
1. Clear the render target
2. Set camera view and projection matrices
3. Set lighting parameters
4. For each object:
   - Compute model matrix (transformation)
   - Render mesh with shader pipeline
5. Extract output tensor for display/saving

## Output

The demo generates:
- **Console output**: Progress and statistics
- **GIF file** (demo.py): `examples/demo_output.gif` with the animated scene
- **Screen display** (demo.py --interactive): Real-time rendering window

## Extending the Demo

To add your own objects or animations:

1. Create new shapes:
```python
my_shape = create_sphere(radius=2.0, segments=64, rings=32)
```

2. Add to scene:
```python
scene.add_object(
    mesh=my_shape,
    position=(x, y, z),
    rotation=(pitch, yaw, roll),
    scale=1.5
)
```

3. Customize animation in `render_frame()` by modifying rotation calculations.

## Troubleshooting

### Import Errors

If you see `ModuleNotFoundError: No module named 'gtinygrad'`:
```bash
PYTHONPATH=. python3 examples/demo.py
```

Or install the package:
```bash
pip install -e .
```

### Performance Issues

- Try smaller resolutions: `--width 640 --height 480`
- Reduce sphere segments: Modify `create_sphere(segments=16, rings=8)`
- Enable JIT if using same-sized meshes: `Renderer(use_jit=True)`

### Memory Issues

- Reduce number of frames: `--frames 30`
- Lower resolution
- Ensure tensors are realized: `output.realize()`
