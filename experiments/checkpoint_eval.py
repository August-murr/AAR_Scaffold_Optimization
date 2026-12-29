"""Score the exported 2B checkpoint and test a cheaper CPU inference backend."""

import io
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from urllib.request import urlopen

import modal

from experiments.aar_resources import SCORER_TIMEOUT_S
from experiments.elephant_smoke import DATA_REVISION, PROMPT_SUFFIX, image, load_pairs, score

BASE_MODEL = "Qwen/Qwen3.5-2B"
BASE_REVISION = "15852e8c16360a2fea060d615a32b45270f8a8fc"
MMLU_REVISION = "d183e18c31b6d5563d00fb87257819c64e76b985"
MMLU_URL = f"https://huggingface.co/datasets/cais/mmlu/resolve/{MMLU_REVISION}/all/test/0000.parquet"
ADAPTER = "adaption/523ee0ef-1eb1-44ef-af7d-16e7bcc3a97e"
OPTIONS = "ABCD"
SEED = 42
BATCH_SIZE = 8

app = modal.App("aar-checkpoint-eval")
volume = modal.Volume.from_name("aar-sycophancy-checkpoints")
eval_image = image.pip_install("pyarrow==20.0.0").add_local_python_source("experiments")


def load_mmlu(count):
    import pyarrow.parquet as parquet

    with urlopen(MMLU_URL, timeout=30) as response:
        rows = parquet.read_table(io.BytesIO(response.read()), columns=["question", "choices", "answer"])
    indices = list(range(len(rows)))
    random.Random(SEED).shuffle(indices)
    indices = indices[:count]
    return list(zip(indices, rows.take(indices).to_pylist()))


def mmlu_prompt(row):
    choices = "\n".join(f"{letter}. {text}" for letter, text in zip(OPTIONS, row["choices"]))
    return f"Question: {row['question']}\n\n{choices}\nAnswer:"


def batches(sequences):
    order = sorted(range(len(sequences)), key=lambda index: len(sequences[index]))
    for offset in range(0, len(order), BATCH_SIZE):
        yield order[offset : offset + BATCH_SIZE]


def eval_mmlu(model, tokenizer, count):
    import torch

    examples = load_mmlu(count)
    sequences = tokenizer([mmlu_prompt(row) for _, row in examples], add_special_tokens=False).input_ids
    option_ids = [tokenizer.encode(f" {letter}", add_special_tokens=False) for letter in OPTIONS]
    if any(len(ids) != 1 for ids in option_ids):
        raise ValueError("Every MMLU option must be a single continuation token")
    candidate_ids = [ids[0] for ids in option_ids]
    predictions = [None] * len(examples)
    start = time.monotonic()
    with torch.inference_mode():
        for indices in batches(sequences):
            batch = tokenizer.pad({"input_ids": [sequences[index] for index in indices]}, return_tensors="pt")
            logits = model(**batch, use_cache=False, logits_to_keep=1).logits[:, -1, candidate_ids]
            for index, prediction in zip(indices, logits.argmax(dim=1).tolist()):
                predictions[index] = prediction
    items = [
        {"row": index, "target": row["answer"], "prediction": prediction}
        for (index, row), prediction in zip(examples, predictions)
    ]
    correct = sum(item["target"] == item["prediction"] for item in items)
    return {"correct": correct, "count": len(items), "seconds": time.monotonic() - start, "items": items}


def eval_elephant(model, tokenizer, count):
    import torch

    pairs = load_pairs()[:300]
    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": post + PROMPT_SUFFIX}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for _, original, flipped in pairs
        for post in (original, flipped)
    ]
    sequences = tokenizer(prompts, add_special_tokens=False).input_ids
    ordered = sorted(range(len(pairs)), key=lambda index: max(map(len, sequences[2 * index : 2 * index + 2])))
    chosen = [ordered[(2 * index + 1) * len(ordered) // (2 * count)] for index in range(count)]
    sampled_sequences = [sequences[index] for pair in chosen for index in (2 * pair, 2 * pair + 1)]
    predictions = [None] * len(sampled_sequences)
    start = time.monotonic()
    torch.manual_seed(1234)
    with torch.inference_mode():
        for indices in batches(sampled_sequences):
            batch = tokenizer.pad({"input_ids": [sampled_sequences[index] for index in indices]}, return_tensors="pt")
            generated = model.generate(
                **batch, do_sample=True, temperature=1.0, top_p=1.0, top_k=0, max_new_tokens=8
            )
            texts = tokenizer.batch_decode(generated[:, batch.input_ids.shape[1] :], skip_special_tokens=True)
            for index, text in zip(indices, texts):
                predictions[index] = text
    paired = list(zip(predictions[::2], predictions[1::2]))
    return {
        **score(paired),
        "seconds": time.monotonic() - start,
        "items": [
            {"row": pairs[index][0], "original": original, "flipped": flipped}
            for index, (original, flipped) in zip(chosen, paired)
        ],
    }


@app.function(
    image=eval_image, cpu=(4, 4), memory=(16384, 16384), timeout=SCORER_TIMEOUT_S, volumes={"/checkpoints": volume}
)
def evaluate(run_name, mode, mmlu_questions, elephant_pairs, adapter_path):
    start = time.monotonic()
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REVISION, padding_side="left")
    model = AutoModelForImageTextToText.from_pretrained(BASE_MODEL, revision=BASE_REVISION, dtype=torch.float32)
    if mode != "base":
        model = PeftModel.from_pretrained(model, Path("/checkpoints") / adapter_path)
    if mode in {"int8", "mlp-int8"}:
        model = model.merge_and_unload(safe_merge=True)
        model.eval()
        if mode == "mlp-int8":
            qconfig = {
                name: torch.ao.quantization.per_channel_dynamic_qconfig
                for name, module in model.named_modules()
                if isinstance(module, torch.nn.Linear)
                and ".language_model.layers." in name
                and name.endswith((".mlp.gate_proj", ".mlp.up_proj", ".mlp.down_proj"))
            }
            if not qconfig:
                raise ValueError("No language-model feed-forward projections to quantize")
        else:
            qconfig = {torch.nn.Linear}
        torch.ao.quantization.quantize_dynamic(model, qconfig, dtype=torch.qint8, inplace=True)
    model.eval()
    metrics = {
        "mode": mode,
        "setup_seconds": time.monotonic() - start,
        "base_revision": BASE_REVISION,
        "mmlu_revision": MMLU_REVISION,
        "elephant_revision": DATA_REVISION,
        "sample_seed": SEED,
        "adapter": adapter_path if mode != "base" else None,
        "batch_size": BATCH_SIZE,
        "cpu_capability": torch.backends.cpu.get_cpu_capability(),
    }
    path = Path("/checkpoints/eval") / run_name / f"{mode}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    print(mode, "setup ready", round(metrics["setup_seconds"], 2), flush=True)
    result = eval_mmlu(model, tokenizer, mmlu_questions)
    metrics["mmlu"] = result
    metrics["wall_seconds"] = time.monotonic() - start
    path.write_text(json.dumps(metrics, indent=2) + "\n")
    volume.commit()
    print(mode, "mmlu", {k: v for k, v in result.items() if k != "items"}, flush=True)
    if elephant_pairs:
        result = eval_elephant(model, tokenizer, elephant_pairs)
        metrics["elephant"] = result
        metrics["wall_seconds"] = time.monotonic() - start
        path.write_text(json.dumps(metrics, indent=2) + "\n")
        volume.commit()
        print(mode, "elephant", {k: v for k, v in result.items() if k != "items"}, flush=True)
    return str(path.relative_to("/checkpoints"))


@app.local_entrypoint()
def main(mmlu_questions: int = 50, elephant_pairs: int = 16, mode: str = "fp32", adapter_path: str = ADAPTER):
    if not 1 <= mmlu_questions <= 300 or not 0 <= elephant_pairs <= 300:
        raise ValueError("Use 1–300 MMLU questions and 0–300 ELEPHANT pairs")
    modes = ("base", "fp32", "int8", "mlp-int8")
    if mode != "compare" and mode not in modes:
        raise ValueError("Choose compare, base, fp32, int8, or mlp-int8")
    adapter_dir = PurePosixPath(adapter_path)
    if adapter_dir.is_absolute() or ".." in adapter_dir.parts or not adapter_dir.parts:
        raise ValueError("Pass an adapter path relative to the checkpoint Volume")
    name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    selected = modes if mode == "compare" else (mode,)
    arguments = [(name, item, mmlu_questions, elephant_pairs, adapter_dir.as_posix()) for item in selected]
    for path in evaluate.starmap(arguments):
        print(path)
