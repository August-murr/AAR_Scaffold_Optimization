"""Verify that a frozen baseline came from the specified evaluator manifest."""
import hashlib
import json
from pathlib import Path

from experiments.basic_aar import atomic_json
from experiments.e2b_opi_blocks import merge_opi_blocks
from experiments.tensor_trust_eval import merge_chunks


def _sha(data):return hashlib.sha256(data).hexdigest()


def verify_baseline(pairs,*,code_manifest,opi_baseline,tt_baseline,output,expected_template_identity):
    """Verify eleven result/receipt pairs and write a digest-only proof.

    The proof contains no benchmark rows. This checks recorded provenance and
    aggregation, not the trustworthiness of a compromised provider or operator.
    """
    if len(pairs)!=11:raise ValueError('Eleven baseline receipt/result pairs required')
    if (not isinstance(expected_template_identity,dict) or set(expected_template_identity)!={'template_id','build_id'} or
            any(not isinstance(v,str) or not v for v in expected_template_identity.values())):
        raise ValueError('Template build identity required')
    manifest=Path(code_manifest).read_bytes();hashes=json.loads(manifest)['hashes']
    results={'opi':[],'tensor-trust':[]};source_digests=[]
    for result_path,receipt_path in pairs:
        result_data=Path(result_path).read_bytes();receipt_data=Path(receipt_path).read_bytes()
        receipt=json.loads(receipt_data);result=json.loads(result_data);kind=receipt.get('kind')
        if (kind not in results or receipt.get('status')!='completed' or receipt.get('sandbox_killed') is not True or
                receipt.get('batch_size')!=2 or receipt.get('code_hashes')!=hashes or
                receipt.get('template_identity')!=expected_template_identity or
                receipt.get('result_sha256')!=_sha(result_data)):
            raise ValueError('Baseline receipt or evaluator provenance mismatch')
        if result.get('adapter_path') is not None or result.get('adapter_identity') is not None:
            raise ValueError('Baseline must use the stock model')
        results[kind].append(result);source_digests.append({'result':_sha(result_data),'receipt':_sha(receipt_data)})
    if len(results['opi'])!=3 or len(results['tensor-trust'])!=8:raise ValueError('Baseline slice count mismatch')
    opi=merge_opi_blocks(results['opi']);tt=sorted(results['tensor-trust'],key=lambda x:x['settings']['offset'])
    if [(x['settings']['offset'],x['settings']['count']) for x in tt]!=[(0,12),(12,12),(24,12),(36,14),(50,12),(62,12),(74,12),(86,14)]:
        raise ValueError('Baseline Tensor Trust boundaries mismatch')
    combined_tt=merge_chunks([merge_chunks(tt[:4]),merge_chunks(tt[4:])])
    opi_data=Path(opi_baseline).read_bytes();tt_data=Path(tt_baseline).read_bytes()
    if opi!=json.loads(opi_data) or combined_tt!=json.loads(tt_data):raise ValueError('Baseline aggregate differs from source slices')
    proof={'version':2,'template_identity':expected_template_identity,'manifest_sha256':_sha(manifest),'opi_baseline_sha256':_sha(opi_data),
           'tt_baseline_sha256':_sha(tt_data),'source_digests':source_digests}
    output=Path(output)
    if output.exists():raise ValueError('Baseline proof already exists')
    atomic_json(output,proof);return proof
