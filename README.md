# SmolLangForce

**CMPE 257 final project — Pratik Bhandari (San José State University)**

Testing the vision-shortcut claim and fix from [LangForce](https://arxiv.org/abs/2601.15197) (ICML 2026) on a small, open VLA: SmolVLA (~605M parameters) instead of the paper's 4B QwenGR00T, on the four LIBERO suites, using one Colab GPU.

## Results summary

**Phase 1 — does SmolVLA ignore language?** For 200 frames per suite we compute SmolVLA's flow-matching loss with the true, blank and swapped (wrong, same-suite) instruction, with identical noise and timestep. Swap gap = loss_swap − loss_true; a small gap means the instruction is ignored.

| Suite | Swap gap (95% CI) |
|---|---|
| Goal | 0.713 [0.612, 0.826] |
| Spatial | 0.294 [0.267, 0.324] |
| Long | 0.243 [0.203, 0.288] |
| Object | 0.085 [0.066, 0.105] |

Same ranking as the paper's Table 6 (Goal ≫ Spatial > Long > Object).

**Phase 2 — grounding objectives** (fine-tune the action expert, 1,000 steps, Goal + Object, evaluated on held-out frames):

| Variant | What it does | Object swap gap | Object blank gap |
|---|---|---|---|
| Baseline | released checkpoint | 0.085 | 0.307 |
| Control | plain fine-tuning | 0.080 | 0.299 |
| Blank prior (λ = 0.3) | dual branch with blank-instruction prior | 0.074 | **0.068** (shortcut reinforced) |
| PMI only (λ = 0) | blank negative, stop-gradient | 0.079 | 0.301 (= control) |
| **Swap hinge (SmolLangForce)** | hinge contrasting true vs. swapped instruction | **0.246** | **0.371** |

The swap hinge raises the swap gap on all four suites, including Spatial and Long, which were never trained on, at a 5–8% higher true-instruction loss. Full tables and analysis are in the report.

## Repository contents

| File | Purpose |
|---|---|
| `257_Final_Project.ipynb` | Phase 1: instruction-ablation test (true / blank / swapped) on all four suites |
| `LangForce_Phase_2.ipynb` | Phase 2: data loading (held-out episodes), training loop for every variant, checkpoint saving, paired evaluation |
| `results/phase1_offline.csv` | Phase 1 per-frame losses |
| `results/eval_all.csv` | Phase 2 per-frame losses for all models × suites |
| `requirements.txt` | Python dependencies |
| `smollangforce_report.pdf` | Final report |

## Setup

- Model: [`HuggingFaceVLA/smolvla_libero`](https://huggingface.co/HuggingFaceVLA/smolvla_libero)
- Data (downloaded automatically from Hugging Face): `lerobot/libero_goal_image`, `lerobot/libero_object_image`, `lerobot/libero_spatial_image`, `lerobot/libero_10_image`
- Library: LeRobot 0.7.0, Python ≥ 3.12
- Hardware: Google Colab, T4 (Phase 1) or L4 (Phase 2)

## How to run

1. Open a notebook in Google Colab and select a GPU runtime.
2. Install, then **Runtime → Restart session**:
   ```
   !pip install -q "lerobot[smolvla,dataset]==0.7.0"
   ```
   (or `pip install -r requirements.txt`)
3. Run the mount cell. It sets `PROJ = /content/drive/MyDrive/257_project`. Download the model there once:
   ```python
   from huggingface_hub import snapshot_download
   snapshot_download("HuggingFaceVLA/smolvla_libero", local_dir=f"{PROJ}/smolvla_libero")
   ```
4. **Phase 1:** run `257_Final_Project.ipynb` top to bottom (`SMOKE = False` for 200 frames per suite). Output: `results/phase1_offline.csv`.
5. **Phase 2:** in `LangForce_Phase_2.ipynb`, set the variant in the settings cell, then run settings → load model → data → training loop → save, and finally the evaluation cells.

| Variant | `LAM` | `BETA` | `MARGIN` | `NEG` | `NEG_GRAD` | `RUN_NAME` |
|---|---|---|---|---|---|---|
| Control | 0.0 | 0.0 | – | – | – | `control` |
| Blank prior | 0.3 | 1.0 | 0.3 | `"blank"` | `False` | `langforce_lite` |
| PMI only | 0.0 | 1.0 | 0.6 | `"blank"` | `False` | `pmi_only` |
| Swap hinge | 0.0 | 1.0 | 0.3 | `"swap"` | `True` | `swap_hinge` |

Shared settings: `STEPS = 1000`, `BATCH = 8`, `LR = 2e-5` (AdamW, cosine decay), 60 training episodes per suite excluding the Phase 1 evaluation episodes. Use `SMOKE = True` first for a 3-step check. Each run takes about 16 minutes on an L4.

## Known issues

- `HuggingFaceVLA/libero` is **not** used: its metadata maps episodes to the wrong data files, so episode subsets load the wrong rows. The per-suite `lerobot/libero_*_image` datasets are used instead, and loaders assert the loaded episodes.
- LeRobot 0.7.0 can wrongly report `av` as missing; the notebooks set `import_utils._require_package_cache["av"] = True` after importing `av`.
- Pass an explicit `root=` folder to `LeRobotDataset`.
- The LIBERO simulator (`lerobot[libero]`) is not needed; all results are offline loss measurements.
