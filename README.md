# MotionRender

A standalone Blender renderer for **HumanML3D** and **SnapMoGen** motion generation results. Any method can use it by exporting joint positions in the supported dataset order. No generator checkpoints, text encoders, or evaluation models are required.

The renderer provides:

- Ball-stick skeletons with anatomical limb colors.
- SMPL meshes fitted from joint positions.
- MP4 videos, temporal sequence images, and individual PNG frames.
- Batch rendering, dataset-specific frame rates, coordinate scaling, camera controls, and reusable SMPL fits.

## Installation

Use Python **3.11** with the pinned Blender Python module. The base environment supports ball-stick rendering:

```sh
conda env create -f environment.yml
conda activate motionrender
```

Alternatively, in an existing Python 3.11 environment:

```sh
pip install -r requirements.txt
```

Install FFmpeg separately for MP4 output if it is not supplied by Conda. PNG output does not need FFmpeg. Rendering uses `bpy`; a separately launched Blender application is not required. Blender's system libraries must be available on the host.

For SMPL mesh fitting, also install:

```sh
pip install -r requirements-smpl.txt
pip install chumpy==0.70 --no-build-isolation
```

Set up the external model and prior files described in [assets/README.md](assets/README.md). Ball-stick rendering does not require PyTorch, SMPL-X, Chumpy, or SMPL assets.

For use from another project, optional editable installation exposes the `motion-render` command and Python package:

```sh
pip install -e .
```

## Input format

Each `.npy` file represents one motion as a finite numeric array shaped **`[frames, joints, 3]`**, in world coordinates with **Y up**.

| Dataset | Joint order | Shape | Default FPS | Default coordinate multiplier |
| --- | --- | --- | --- | --- |
| HumanML3D | HumanML3D 22-joint order | `[T, 22, 3]` | 20 | 1.0 |
| SnapMoGen | Native SnapMoGen BVH order | `[T, 24, 3]` | 30 | 0.02 |

Joint names and chains are defined in [motionrender/skeletons.py](motionrender/skeletons.py). The SnapMoGen multiplier preserves the original rendering pipeline's scale. Use `--scale 1` when another method already exports SnapMoGen joint coordinates in meters. `--scale` always means a multiplier applied to the input to obtain meters.

`--dataset auto` identifies the preset by joint count. A generic SMPL 24-joint array uses a different joint order from SnapMoGen and must be reordered before using the SnapMoGen preset.

Denormalize model outputs and convert HumanML3D 263-dimensional or SnapMoGen 296-dimensional motion features to joint coordinates in the generating method's code before rendering. For batched or padded predictions, export one file per sample and trim it to its valid frame length:

```python
import numpy as np

# joints: [B, T, J, 3], lengths: [B]
for index, length in enumerate(lengths):
    np.save(f"sample_{index:04d}.npy", joints[index, :int(length)])
```

## Quick start

HumanML3D ball-stick video:

```sh
python render_motion.py --npy outputs/humanml3d/sample.npy \
  --dataset humanml3d --render-style ball-stick --mode video \
  --output-root rendered --accelerator cpu
```

SnapMoGen temporal sequence image:

```sh
python render_motion.py --npy outputs/snapmogen/sample.npy \
  --dataset snapmogen --render-style ball-stick --mode sequence \
  --vis-frame-num 8 --res high --output-root rendered --accelerator cpu
```

Recursively render results from multiple methods, retaining input subdirectories:

```sh
python render_motion.py --input-dir outputs --glob '*.npy' \
  --dataset auto --mode video --output-root rendered --accelerator cpu
```

Use exact paths to compare files with identical stems:

```sh
python render_motion.py --npy method_a/sample.npy method_b/sample.npy \
  --dataset humanml3d --mode sequence --output-root rendered --accelerator cpu
```

The output keeps the `method_a/` and `method_b/` subdirectories. Both methods must use the same joint order, units, FPS, and rendering settings for a meaningful visual comparison.

## SMPL meshes

```sh
python render_motion.py --npy outputs/humanml3d/sample.npy \
  --dataset humanml3d --render-style smpl --mode video \
  --render-deps /path/to/assets --device cuda:0 \
  --accelerator gpu --gpu-id 0 --output-root rendered

python render_motion.py --npy outputs/snapmogen/sample.npy \
  --dataset snapmogen --render-style smpl --mode sequence \
  --render-deps /path/to/assets --device cpu \
  --accelerator cpu --color Oranges --output-root rendered
```

`--device` selects the PyTorch device for fitting. `--accelerator` and `--gpu-id` select the Blender rendering device. These settings are independent. CUDA rendering falls back to CPU if the requested render device is unavailable.

SnapMoGen joints are mapped to 22 observed SMPL joint positions, ending at the wrists. SMPL hand endpoints 22 and 23 have no corresponding observations in SnapMoGen and are excluded from the fitting loss. They are not constrained to coincide with the wrists. The rendered SMPL mesh still includes hands. The fitted SMPL surface is a visualization of the supplied joints; it does not recover ground-truth body shape or clothing.

Mesh fits are cached under `cache/smpl_vertices/` within the output root. A companion JSON records the source content, dataset, scale, smoothing, fitting iterations, and asset directory. SnapMoGen caches also record the joint-mapping version, so old 24-target fits are not reused by the 22-target mapping. Changing those settings refits the motion when the render is rerun. `--overwrite` rerenders existing outputs and forces a new fit. After replacing asset files in the same directory, use `--overwrite`. To update existing SnapMoGen renders made with the old mapping, rerun them with `--overwrite`.

## Render options

| Option | Behavior |
| --- | --- |
| `--mode video` | MP4 at the input dataset's FPS; override with `--fps` |
| `--mode sequence` | One PNG combining `--vis-frame-num` evenly spaced poses |
| `--mode frame --downsample 8` | One PNG every eight input frames |
| `--res low/med/high/ultra` | 320×256 / 640×512 / 1280×1024 / 2560×2048 |
| `--samples 64` | Cycles samples per pixel; reduce for previews |
| `--always-on-floor` | Move each frame to the floor; this can suppress jumps |
| `--disable_floor` | Hide the floor plane |
| `--canonicalize` | Canonicalize skeleton orientation and trajectory for ball-stick rendering |
| `--transparent-background` | Transparent PNG background; frame and sequence modes only |
| `--camera-lens` | Override the camera focal length |
| `--camera-distance-scale` | Multiply the automatic camera distance |
| `--camera-height-offset` | Add a vertical camera offset |
| `--color Blues/Oranges/Greens/Reds/Purples/Greys` | SMPL material palette; skeletons retain anatomical colors |

Without `--output-root`, renders are written to `rendered/` next to the input file, or under a detected run directory containing `manifest.jsonl`. An explicit output root is recommended for batch rendering.

Several original Light-T2M-compatible aliases are retained, including `--file_dir`, `--motion_list`, `--down_sample`, `--image_quality`, and `--on_floor`. See `python render_motion.py --help` for the full CLI.

## Python API

```python
from pathlib import Path
import numpy as np
from motionrender.blender_backend import render_joints
from motionrender.skeletons import get_skeleton_spec

render_joints(
    joints=np.load("sample.npy"),
    spec=get_skeleton_spec("humanml3d"),
    output_path=Path("rendered/sample.mp4"),
    mode="video",
    fps=20,
    accelerator="cpu",
)
```

Methods that already produce mesh vertices can call `render_mesh(vertices, faces, output_path, mode, ...)` from the same module. Vertices must be shaped `[T, V, 3]`, Y-up, and in meters; faces are integer triangle indices `[F, 3]`. This route does not require SMPL fitting.

Blender scene state is process-local. Run concurrent rendering jobs in separate processes rather than sharing one Blender scene between threads.

## Credits and license

We thank [Light-T2M](https://github.com/qinghuannn/light-t2m) and [MLD](https://github.com/ChenFengYe/motion-latent-diffusion) for sharing their motion visualization and rendering code. The SMPL fitting implementation is adapted from Light-T2M visualization utilities. We also thank [Blender](https://www.blender.org/) and [SMPL-X](https://github.com/vchoutas/smplx).

The inherited non-commercial research license is preserved in [LICENSE](LICENSE). Upstream attribution and the retained MIT notice are described in [NOTICE.md](NOTICE.md). SMPL assets and pose priors are distributed separately under their applicable terms.
