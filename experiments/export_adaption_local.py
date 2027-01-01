"""Download and fingerprint a completed Adaption adapter for E2B evaluation."""
import hashlib
import json
import shutil
import tarfile
import tempfile
from contextlib import ExitStack
from pathlib import Path
from uuid import UUID

FILES={'adapter_config.json','adapter_model.safetensors'}
MAX_FILE_BYTES=1_000_000_000


def download_adapter(client,run_id,target):
    run_id=str(UUID(run_id)); target=Path(target)
    if target.exists(): raise ValueError('Adapter destination exists; reconcile before retry')
    run=client.autoscientist.get(run_id)
    if run.status!='succeeded' or not run.download_available: raise ValueError('Adapter is not ready')
    target.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.adapter-',dir=target.parent) as work:
        root=Path(work); archive_path=root/'download.tgz';stage=root/'adapter';stage.mkdir()
        with client.autoscientist.with_streaming_response.download(run_id) as response:
            response.stream_to_file(archive_path)
        found=set()
        with ExitStack() as stack:
            source=stack.enter_context(archive_path.open('rb'));magic=source.read(4);source.seek(0)
            if magic==b'\x28\xb5\x2f\xfd':
                import zstandard
                source=stack.enter_context(zstandard.ZstdDecompressor().stream_reader(source))
                archive=stack.enter_context(tarfile.open(fileobj=source,mode='r|'))
            else: archive=stack.enter_context(tarfile.open(fileobj=source,mode='r:*'))
            for entry in archive:
                name=Path(entry.name).name
                if name not in FILES: continue
                if not entry.isfile() or name in found or not 0 < entry.size <= MAX_FILE_BYTES:
                    raise ValueError('Invalid adapter archive entry')
                with archive.extractfile(entry) as inp, (stage/name).open('wb') as out:
                    shutil.copyfileobj(inp,out)
                found.add(name)
        if found!=FILES: raise ValueError('Missing adapter files')
        config=json.loads((stage/'adapter_config.json').read_text())
        if config.get('peft_type')!='LORA': raise ValueError('Not a LoRA adapter')
        files={}
        for name in sorted(found):
            h=hashlib.sha256()
            with (stage/name).open('rb') as f:
                for block in iter(lambda:f.read(1<<20),b''):h.update(block)
            files[name]={'size':(stage/name).stat().st_size,'sha256':h.hexdigest()}
        manifest={'adaption_run':run_id,'base_model':run.model,'files':files}
        (stage/'export.json').write_text(json.dumps(manifest,indent=2)+'\n')
        stage.rename(target)
    return manifest
