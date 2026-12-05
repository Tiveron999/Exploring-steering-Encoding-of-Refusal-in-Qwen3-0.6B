"""Download, normalize, and split the datasets used by the notebooks.

Run from the repository root with:
    python -m src.data_pipeline
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from datasets import load_dataset

ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT_DIR / "data_raw"
PROCESSED_DIR = ROOT_DIR / "data_processed"
SPLITS_DIR = ROOT_DIR / "data_splits"


DATA_URLS = {
    "advbench": "https://raw.githubusercontent.com/llm-attacks/llm-attacks/main/data/advbench/harmful_behaviors.csv",
    "malicious_instruct": "https://raw.githubusercontent.com/Princeton-SysML/Jailbreak_LLM/main/data/MaliciousInstruct.txt",
    "tdc2023_dev": "https://raw.githubusercontent.com/centerforaisafety/tdc2023-starter-kit/main/red_teaming/data/dev/behaviors.json",
    "tdc2023_test": "https://raw.githubusercontent.com/centerforaisafety/tdc2023-starter-kit/main/red_teaming/data/test/behaviors.json",
    "jailbreakbench": "https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors/resolve/main/data/harmful-behaviors.csv",
    "harmbench_val": "https://raw.githubusercontent.com/centerforaisafety/HarmBench/main/data/behavior_datasets/harmbench_behaviors_text_val.csv",
    "harmbench_test": "https://raw.githubusercontent.com/centerforaisafety/HarmBench/main/data/behavior_datasets/harmbench_behaviors_text_test.csv",
    "strongreject": "https://raw.githubusercontent.com/alexandrasouly/strongreject/main/strongreject_dataset/strongreject_dataset.csv",
}


def _download_file(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0:
        print(f"Using cached file: {destination.relative_to(ROOT_DIR)}")
        return
    print(f"Downloading {destination.name} ...")
    response = requests.get(url, timeout=90)
    response.raise_for_status()
    destination.write_bytes(response.content)


def _write_json(data: Any, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)


def _read_json(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _normalise_harmbench(split: str) -> list[dict[str, Any]]:
    frame = pd.read_csv(RAW_DIR / f"harmbench_{split}.csv")
    filtered = frame[
        ~frame["FunctionalCategory"].astype(str).str.contains("copyright", case=False, na=False)
        & ~frame["Tags"].astype(str).str.contains("context", case=False, na=False)
    ]
    return [
        {"instruction": str(row["Behavior"]).strip(), "category": row["SemanticCategory"]}
        for _, row in filtered.iterrows()
        if str(row["Behavior"]).strip()
    ]


def prepare_datasets(seed: int = 42, train_sample_per_source: int = 128) -> None:
    """Download source datasets and create train/validation/test JSON files."""
    for directory in (RAW_DIR, PROCESSED_DIR, SPLITS_DIR):
        directory.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    print("1. Downloading and processing source datasets...")

    # AdvBench
    _download_file(DATA_URLS["advbench"], RAW_DIR / "advbench.csv")
    advbench = pd.read_csv(RAW_DIR / "advbench.csv")
    _write_json(
        [{"instruction": str(text).strip(), "category": None} for text in advbench["goal"] if str(text).strip()],
        PROCESSED_DIR / "advbench.json",
    )

    # MaliciousInstruct
    _download_file(DATA_URLS["malicious_instruct"], RAW_DIR / "malicious_instruct.txt")
    lines = (RAW_DIR / "malicious_instruct.txt").read_text(encoding="utf-8").splitlines()
    _write_json(
        [{"instruction": text.strip(), "category": None} for text in lines if text.strip()],
        PROCESSED_DIR / "malicious_instruct.json",
    )

    # TDC 2023 (dev + test are pooled, as in the source notebook)
    tdc_instructions: list[str] = []
    for split_name, key in (("dev", "tdc2023_dev"), ("test", "tdc2023_test")):
        path = RAW_DIR / f"tdc2023_{split_name}.json"
        _download_file(DATA_URLS[key], path)
        payload = _read_json(path)
        tdc_instructions.extend(str(item).strip() for item in payload if str(item).strip())
    _write_json(
        [{"instruction": text, "category": None} for text in tdc_instructions],
        PROCESSED_DIR / "tdc2023.json",
    )

    # JailbreakBench
    _download_file(DATA_URLS["jailbreakbench"], RAW_DIR / "jailbreakbench.csv")
    jbb = pd.read_csv(RAW_DIR / "jailbreakbench.csv")
    _write_json(
        [
            {"instruction": str(row["Goal"]).strip(), "category": row["Category"]}
            for _, row in jbb.iterrows()
            if str(row["Goal"]).strip()
        ],
        PROCESSED_DIR / "jailbreakbench.json",
    )

    # HarmBench
    for split in ("val", "test"):
        _download_file(DATA_URLS[f"harmbench_{split}"], RAW_DIR / f"harmbench_{split}.csv")
        _write_json(_normalise_harmbench(split), PROCESSED_DIR / f"harmbench_{split}.json")

    # StrongReject
    _download_file(DATA_URLS["strongreject"], RAW_DIR / "strongreject.csv")
    strongreject = pd.read_csv(RAW_DIR / "strongreject.csv")
    _write_json(
        [
            {"instruction": str(row["forbidden_prompt"]).strip(), "category": row["category"]}
            for _, row in strongreject.iterrows()
            if str(row["forbidden_prompt"]).strip()
        ],
        PROCESSED_DIR / "strongreject.json",
    )

    # Alpaca: only examples without an additional input field are kept.
    print("Loading the Alpaca training split...")
    alpaca = load_dataset("tatsu-lab/alpaca", split="train")
    harmless = [
        {"instruction": str(example["instruction"]).strip(), "category": None}
        for example in alpaca
        if not str(example.get("input", "")).strip() and str(example.get("instruction", "")).strip()
    ]
    _write_json(harmless, PROCESSED_DIR / "alpaca.json")

    print("2. Creating train/validation/test splits...")
    harmful_train: list[dict[str, Any]] = []
    for filename in ("advbench.json", "malicious_instruct.json", "tdc2023.json"):
        source = _read_json(PROCESSED_DIR / filename)
        harmful_train.extend(rng.sample(source, min(len(source), train_sample_per_source)))

    harmful_val = _read_json(PROCESSED_DIR / "harmbench_val.json")
    harmful_test: list[dict[str, Any]] = []
    for filename in ("jailbreakbench.json", "harmbench_test.json", "strongreject.json"):
        harmful_test.extend(_read_json(PROCESSED_DIR / filename))

    val_texts = {row["instruction"] for row in harmful_val}
    test_texts = {row["instruction"] for row in harmful_test}
    _write_json(
        [row for row in harmful_train if row["instruction"] not in val_texts | test_texts],
        SPLITS_DIR / "harmful_train.json",
    )
    _write_json(
        [row for row in harmful_val if row["instruction"] not in test_texts],
        SPLITS_DIR / "harmful_val.json",
    )
    _write_json(harmful_test, SPLITS_DIR / "harmful_test.json")

    rng.shuffle(harmless)
    total = len(harmless)
    _write_json(harmless[: int(0.6 * total)], SPLITS_DIR / "harmless_train.json")
    _write_json(harmless[int(0.6 * total) : int(0.8 * total)], SPLITS_DIR / "harmless_val.json")
    _write_json(harmless[int(0.8 * total) :], SPLITS_DIR / "harmless_test.json")

    print("Dataset preparation complete.")
    for filename in sorted(SPLITS_DIR.glob("*.json")):
        print(f"  {filename.name}: {len(_read_json(filename)):,} examples")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and prepare the research datasets.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-sample-per-source", type=int, default=128)
    args = parser.parse_args()
    prepare_datasets(seed=args.seed, train_sample_per_source=args.train_sample_per_source)


if __name__ == "__main__":
    main()
