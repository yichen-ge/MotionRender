# SMPL assets

Ball-stick rendering does not use these files.

For SMPL mesh rendering, arrange separately obtained assets as follows:

```text
assets/
├── smpl/
│   ├── SMPL_NEUTRAL.pkl
│   └── smplfaces.npy
└── smpl_models/
    ├── neutral_smpl_mean_params.h5
    └── gmm_08.pkl
```

Obtain the neutral SMPL model through the [official SMPL website](https://smpl.is.tue.mpg.de/) under its applicable terms. The mean parameters and eight-component pose prior follow the [Light-T2M visualization dependencies](https://github.com/qinghuannn/light-t2m#visualization). Use assets from a trusted source; model and prior loading uses Python pickle.

The default directory is `assets/` next to `render_motion.py`. Override it with `--render-deps /path/to/assets` or the `MOTIONRENDER_ASSETS` environment variable. Python API calls also accept `assets_dir` explicitly.

`smplfaces.npy` contains the neutral model's integer triangle indices. If it is absent, it can be derived locally after installing the optional SMPL dependencies:

```python
from pathlib import Path
import numpy as np
from motionrender.smpl_fit.fit import MotionToVertices
import torch

assets = Path("assets")
fitter = MotionToVertices(num_frames=1, device=torch.device("cpu"), assets_dir=assets)
np.save(assets / "smpl" / "smplfaces.npy", fitter.smplify.smpl.faces)
```

Asset binaries are excluded by `.gitignore` and must be supplied separately.
