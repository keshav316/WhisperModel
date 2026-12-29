"""Merge the local v6 LoRA adapter and convert Whisper to int8 CTranslate2."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from peft import PeftModel
from transformers import WhisperForConditionalGeneration, WhisperProcessor


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    config_path = args.adapter_dir / "adapter_config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Missing v6 adapter config: {config_path}")
    with config_path.open(encoding="utf-8") as config_file:
        base_model_id = json.load(config_file)["base_model_name_or_path"]

    token = os.getenv("HF_TOKEN") or None
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    if args.output_dir.exists():
        shutil.rmtree(args.output_dir)

    with tempfile.TemporaryDirectory(prefix="v6-merge-") as temp_dir:
        merged_dir = Path(temp_dir) / "merged"
        base = WhisperForConditionalGeneration.from_pretrained(
            base_model_id,
            token=token,
            low_cpu_mem_usage=True,
            use_safetensors=True,
        )
        merged = PeftModel.from_pretrained(
            base, str(args.adapter_dir), is_trainable=False, low_cpu_mem_usage=True
        ).merge_and_unload()
        merged.generation_config.forced_decoder_ids = None
        merged.save_pretrained(merged_dir, safe_serialization=True)
        WhisperProcessor.from_pretrained(base_model_id, token=token).save_pretrained(
            merged_dir
        )
        subprocess.run(
            [
                "ct2-transformers-converter",
                "--model", str(merged_dir),
                "--output_dir", str(args.output_dir),
                "--copy_files", "tokenizer.json", "preprocessor_config.json",
                "--quantization", "int8",
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
