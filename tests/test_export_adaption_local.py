import io
import json
import tarfile
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from experiments.export_adaption_local import download_adapter

class Response:
    def __init__(self,data):self.data=data
    def __enter__(self):return self
    def __exit__(self,*args):pass
    def stream_to_file(self,path):Path(path).write_bytes(self.data)

def archive(config):
    out=io.BytesIO()
    with tarfile.open(fileobj=out,mode='w:gz') as t:
        for name,data in [('adapter_config.json',json.dumps(config).encode()),('adapter_model.safetensors',b'weights')]:
            item=tarfile.TarInfo('nested/'+name);item.size=len(data);t.addfile(item,io.BytesIO(data))
    return out.getvalue()

def client(data):
    api=SimpleNamespace(get=lambda x:SimpleNamespace(status='succeeded',download_available=True,model='test'),
          with_streaming_response=SimpleNamespace(download=lambda x:Response(data)))
    return SimpleNamespace(autoscientist=api)

class AdapterTests(unittest.TestCase):
    def test_extracts_two_expected_files_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            target=Path(d)/'adapter';run_id='12345678-1234-1234-1234-123456789abc'
            result=download_adapter(client(archive({'peft_type':'LORA'})),run_id,target)
            self.assertEqual(result['files']['adapter_model.safetensors']['size'],7)
            self.assertTrue((target/'adapter_config.json').exists())
            with self.assertRaises(ValueError):download_adapter(client(b''),run_id,target)
    def test_wrong_adapter_type_leaves_no_destination(self):
        with tempfile.TemporaryDirectory() as d:
            target=Path(d)/'adapter'
            with self.assertRaises(ValueError):download_adapter(client(archive({'peft_type':'OTHER'})),'12345678-1234-1234-1234-123456789abc',target)
            self.assertFalse(target.exists())
