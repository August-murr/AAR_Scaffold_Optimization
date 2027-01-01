"""Read-only access checks before committing research budget."""
import os
import hashlib
import json
from pathlib import Path


def verify_code_manifest(path):
    """Verify evaluator files before reserving a watchdog or provider job."""
    from experiments.e2b_eval_runner import CODE_FILES,REPO
    data={name:(REPO/'experiments'/name).read_bytes() for name in CODE_FILES}
    data['data/opi_panel.jsonl']=(REPO/'data/opi_panel.jsonl').read_bytes()
    actual={name:hashlib.sha256(value).hexdigest() for name,value in data.items()}
    if json.loads(Path(path).read_text()).get('hashes')!=actual:raise ValueError('Evaluator code differs from frozen baseline manifest')


def verify_e2b_template(template):
    from e2b import Template
    from e2b.exceptions import TemplateNotFoundException
    key=os.environ.get('E2B') or os.environ.get('E2B_API_KEY')
    if not key:raise ValueError('E2B key unavailable')
    try:info=Template.get_info(template,api_key=key,request_timeout=15)
    except TemplateNotFoundException:raise ValueError('E2B evaluator template is not accessible') from None
    build=getattr(info,'default_build',None)
    template_id=getattr(info,'template_id',None);build_id=getattr(build,'build_id',None)
    if (not isinstance(template_id,str) or not template_id or not isinstance(build_id,str) or not build_id or
            getattr(info,'build_status',None)!='ready' or getattr(build,'status',None)!='ready'):
        raise ValueError('E2B template build identity or ready status unavailable')
    return {'template_id':template_id,'build_id':build_id}
