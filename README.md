# Lightweight per-Gaussian uncertainty for feed-forward 3D Gaussian splatting

Code for the paper *"Lightweight per-Gaussian uncertainty for feed-forward 3D Gaussian splatting from sparse views"*
by Kamaleshwar Thangavelu, Bhuvanavathi Boopathi and Malathi Salejangal Yallappa.

A small head (about 5,000 parameters) predicts an uncertainty value for every Gaussian produced by a frozen
feed-forward model (AnySplat), from cross-view depth and colour consistency. The uncertainty is rendered into
per-pixel maps and can gate test-time refinement (UG-Refine), which updates only the 10% most uncertain Gaussians.

## Main results (21 scenes, 2/4/8 views, 63 configurations)
| | Result |
|---|---|
| Uncertainty (AUSE, lower is better) | 0.344, against 0.422 for the depth residual (18.5% lower); 0.342 vs 0.435 with no test image used |
| UG-Refine vs full refinement | same quality, 33% less time, one tenth of the optimiser memory |
| UG-Refine without camera correction | beats full refinement at every step budget (p <= 0.015) |

## Files
| File | What it is |
|---|---|
| `ugrefine.py` | The whole method: features, uncertainty head, UG-Refine, baselines, all experiments, tables and figures |
| `notebooks/UG_Refine_Revision_Kaggle.ipynb` | Runs every experiment in the paper on Kaggle (free 2x T4). `PART = 1`: Protocol A; `PART = 2`: Protocol C and backbone check |
| `notebooks/UG_Refine_Demo_Kaggle.ipynb` | Runs the method on your own photos (used for the Mahabalipuram case study) |
| `shims/` | Small replacements for `xformers` and `torch_scatter` so AnySplat runs on a T4 GPU |
| `requirements_py310.txt` | Exact package versions (Python 3.10, PyTorch 2.2, CUDA 12.1, gsplat 1.4) |

## Run on Kaggle (recommended)
1. Upload `notebooks/UG_Refine_Revision_Kaggle.ipynb` to Kaggle (File -> Import Notebook).
2. Settings: Accelerator **GPU T4 x2**, Internet **On**.
3. First cell: set `PART` (1 or 2). Keep `QUICK = True` for a 1-hour test, then `QUICK = False` for the full run
   (about 6 h each part). Datasets (LLFF, Mip-NeRF 360, Tanks and Temples + Deep Blending) are downloaded automatically.
4. Download `revision_outputs_partN.zip` from the Output tab: it holds all tables and figures.

## Run locally
    pip install -r requirements_py310.txt
    git clone https://github.com/InternRobotics/AnySplat
    export PYTHONPATH=$PWD/shims:$PWD/AnySplat
    python ugrefine.py prepare     --config config.json
    python ugrefine.py cache       --config config.json
    python ugrefine.py train_heads --config config.json
    python ugrefine.py refine      --config config.json
    python ugrefine.py analyze     --config config.json

The config keys are documented in the notebook's first code cell. For a quick CPU test without a GPU, set
`"backend": "mock"` and run `python ugrefine.py mockdata --config config.json` first.

## Contact
Corresponding author: Kamaleshwar Thangavelu (kamalesh4u2@gmail.com), Vel Tech Rangarajan Dr. Sagunthala R&D Institute of Science and Technology, Chennai, India.

## Citation
If you use this code, please cite the paper (details will be added after publication).

## Licence
MIT (see `LICENSE`). AnySplat and the datasets have their own licences.
