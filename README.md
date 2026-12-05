# Exploring-steering-Encoding-of-Refusal-in-Qwen3-0.6B

Code for the paper with the same title that I wrote, which got accepted at the NewInML workshop at NeurIPS 2026, in Paris. The paper can be found at: https://openreview.net/forum?id=VTau5hzAXa, or at the NeurIPS page: https://neurips.cc/virtual/2026/loc/paris/180002.

The notebooks investigate layer-wise activation steering, prompt-position effects, semantic classification vectors, cross-prompt injection, attention-head direct logit attribution (DLA), and epistemic refusal.

The model used in the experiments is **`Qwen/Qwen3-0.6B`**.

> **Research note:** These are exploratory mechanistic-interpretability experiments. The refusal detector is a keyword heuristic, the steering coefficients are not calibrated, and head/layer indices are specific to the tested checkpoint. Results should not be treated as a validated safety evaluation or as evidence that a model is safe or unsafe.

> **Code-to-paper alignment warning:** Some code blocks may have been ported incorrectly or may not be fully up to date with the findings reported in the paper, because this repository was not used during the experiments since Google Colab had to be used for computational reasons; therefore, the notebooks may not capture every final change made during the research, but if I notice a mistake, I will fix it.

## Repository layout

```text
refusal-circuit-research/
├── README.md
├── requirements.txt
├── .gitignore
├── src/
│   ├── __init__.py
│   ├── data_pipeline.py       # downloads, normalises, and splits datasets
│   └── runtime.py             # shared model/data/activation/refusal utilities
└── notebooks/
    ├── README.md
    ├── 01_refusal_steering.ipynb
    ├── 02_prompt_position_steering.ipynb
    ├── 03_semantic_vectors_and_reply_inversion.ipynb
    ├── 04_cross_prompt_injection.ipynb
    ├── 05_attention_head_dla.ipynb
    └── 06_epistemic_refusal.ipynb
```

## Setup

Use Python **3.10 or newer**. A CUDA-capable GPU is strongly recommended; loading the model and running the layer sweeps on CPU can be very slow.

### 1. Clone the repository and create an environment

```bash
git clone <your-repository-url>
cd refusal-circuit-research
python -m venv .venv
```

Activate it:

```bash
# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For GPU use, install the PyTorch build that matches your CUDA/driver setup using the instructions on the official PyTorch installation page, then install the remaining packages from `requirements.txt`.

### 3. Download and prepare the datasets

From the repository root, run:

```bash
python -m src.data_pipeline
```

The script downloads the source datasets, normalises them to JSON, and creates the train/validation/test splits. The generated folders are intentionally excluded from Git:

- `data_raw/`
- `data_processed/`
- `data_splits/`

The datasets are downloaded from the source URLs defined in `src/data_pipeline.py`; check the respective dataset terms and licenses before redistributing any of the data.

### 4. Launch Jupyter

Run this from the repository root:

```bash
jupyter lab
```

Open the notebooks in `notebooks/`. Each notebook loads its own model and data context, so it can be run in a fresh kernel after dataset preparation. Close unused kernels before launching another notebook because each one loads a separate copy of the model.

## Notebook execution guide

| Notebook | What it contains |
|---|---|
| `01_refusal_steering.ipynb` | Main layer-wise sweep; training-set vector harvesting; test-set refusal/acceptance rates; layer-vector cosine similarity and prompt-overlap heatmaps. |
| `02_prompt_position_steering.ipynb` | Harvesting at the end of the user instruction versus the end of the chat template, then injecting at either position or both. |
| `03_semantic_vectors_and_reply_inversion.ipynb` | Free-label versus Yes/No classifier representations; cross-layer cosine similarity; Yes/No logit comparisons under steering. |
| `04_cross_prompt_injection.ipynb` | Cross-prompt vector injection, layer-wise logit-lens trajectories, and residual-stream norm diagnostics. |
| `05_attention_head_dla.ipynb` | Reader-head DLA, MLP/attention writer ranking, PCA plots, and refusal-token specialist profiles. |
| `06_epistemic_refusal.ipynb` | A synthetic impossible-question set and a comparison of safety-refusal and epistemic-refusal directions. |

For a quick smoke test, reduce `MAX_TEST_SAMPLES`, `N_SAMPLES`, `NUM_SAMPLES`, or `LAYERS_TO_RUN` in the relevant notebook. The full layer sweeps and per-prompt generation loops can take substantial time.

## Outputs

Notebook-generated artefacts should be saved under `outputs/`. The main refusal-steering notebook writes `outputs/refusal_sweep_metrics.npz`; the `outputs/` directory is ignored by Git so large generated files are not committed accidentally.

## Reproducibility and limitations

- The data pipeline uses a fixed random seed by default (`42`). You can change it with `python -m src.data_pipeline --seed 123`.
- `src/runtime.py` uses `bfloat16` on supported CUDA devices, `float16` on other CUDA devices, and `float32` on CPU.
- The prompt-position experiment uses a 9-token chat-template suffix, matching the original notebooks. Re-check `SUFFIX_LEN` if the tokenizer or prompt template changes.
- The DLA notebooks include hard-coded attention-head indices identified in the original Qwen3 experiment. Those indices should be re-verified for any other model/checkpoint.

Do not add the downloaded dataset folders, model checkpoints, or generated `outputs/` files unless you have a clear reason and have checked their size and redistribution terms.
