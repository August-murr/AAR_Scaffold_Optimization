"""Copy a completed Adaption LoRA into Modal and verify the stored bytes."""

import argparse
import hashlib
import json
import os
import shutil
import sys
import tarfile
import tempfile
from contextlib import ExitStack
from pathlib import Path
from uuid import UUID

import modal
from adaption import Adaption
from dotenv import dotenv_values

VOLUME = "aar-sycophancy-checkpoints"
ADAPTER_FILES = {"adapter_config.json", "adapter_model.safetensors"}


def sha256(chunks):
    digest = hashlib.sha256()
    for chunk in chunks:
        digest.update(chunk)
    return digest.hexdigest()


def export(run_id):
    config = dotenv_values(".env")
    key = os.environ.get("ADAPTION_API_KEY") or config.get("ADAPTION_API_KEY")
    if not key:
        raise ValueError("Set ADAPTION_API_KEY in .env or the environment")
    for name in ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET"):
        if config.get(name):
            os.environ.setdefault(name, config[name])

    client = Adaption(api_key=key, timeout=60)
    run = client.autoscientist.get(run_id)
    if run.status != "succeeded" or not run.download_available:
        raise ValueError(f"Adaption run {run_id} has no downloadable checkpoint (status: {run.status})")

    with tempfile.TemporaryDirectory() as work_dir:
        directory = Path(work_dir)
        archive_path = directory / "checkpoint.tgz"
        with client.autoscientist.with_streaming_response.download(run_id) as response:
            response.stream_to_file(archive_path)
        found = set()
        with ExitStack() as stack:
            compressed = stack.enter_context(archive_path.open("rb"))
            magic = compressed.read(4)
            compressed.seek(0)
            if magic == b"\x28\xb5\x2f\xfd" and sys.version_info < (3, 14):
                import zstandard

                reader = stack.enter_context(zstandard.ZstdDecompressor().stream_reader(compressed))
                archive = stack.enter_context(tarfile.open(fileobj=reader, mode="r|"))
            else:
                archive = stack.enter_context(tarfile.open(fileobj=compressed, mode="r:*"))
            for entry in archive:
                name = Path(entry.name).name
                if name not in ADAPTER_FILES:
                    continue
                if not entry.isfile() or name in found:
                    raise ValueError(f"Unexpected archive entry for {name}")
                with archive.extractfile(entry) as source, (directory / name).open("wb") as target:
                    shutil.copyfileobj(source, target)
                found.add(name)
        if found != ADAPTER_FILES:
            raise ValueError(f"Archive is missing PEFT files: {', '.join(sorted(ADAPTER_FILES - found))}")
        adapter_config = json.loads((directory / "adapter_config.json").read_text())
        if adapter_config.get("peft_type") != "LORA":
            raise ValueError("The downloaded PEFT configuration does not identify a LoRA")

        files = {}
        for name in sorted(found):
            path = directory / name
            with path.open("rb") as handle:
                files[name] = {"size": path.stat().st_size, "sha256": sha256(iter(lambda: handle.read(2**20), b""))}
        manifest = {"adaption_run": run_id, "base_model": run.model, "files": files}
        (directory / "export.json").write_text(json.dumps(manifest, indent=2) + "\n")

        volume = modal.Volume.from_name(VOLUME, create_if_missing=True)
        target = f"adaption/{run_id}"
        with volume.batch_upload(force=True) as batch:
            for name in sorted(found | {"export.json"}):
                batch.put_file(directory / name, f"/{target}/{name}")
        for name, info in files.items():
            if sha256(volume.read_file(f"/{target}/{name}")) != info["sha256"]:
                raise ValueError(f"Modal readback differed from the downloaded {name}")
        return {"volume": VOLUME, "path": target, **manifest}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id", type=UUID)
    print(json.dumps(export(str(parser.parse_args().run_id)), indent=2))
