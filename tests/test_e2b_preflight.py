import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
from e2b.exceptions import TemplateNotFoundException

from experiments.e2b_preflight import verify_e2b_template,verify_code_manifest


class PreflightTests(unittest.TestCase):
    def test_changed_evaluator_code_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            manifest=Path(d)/'manifest';manifest.write_text('{"hashes":{}}')
            with self.assertRaisesRegex(ValueError,'differs'):verify_code_manifest(manifest)
    def test_returns_only_a_ready_immutable_template_and_build_identity(self):
        info=SimpleNamespace(template_id='template',build_status='ready',default_build=SimpleNamespace(build_id='build',status='ready'))
        with patch.dict('os.environ',{'E2B':'test'}),patch('e2b.Template.get_info',return_value=info):
            self.assertEqual(verify_e2b_template('alias'),{'template_id':'template','build_id':'build'})
            info.default_build=None
            with self.assertRaisesRegex(ValueError,'identity'):verify_e2b_template('alias')
    def test_inaccessible_template_fails_without_creating_sandbox(self):
        with patch.dict('os.environ',{'E2B':'test'}), \
             patch('e2b.Template.get_info',side_effect=TemplateNotFoundException('not found')), \
             patch('e2b.Sandbox.create') as create:
            with self.assertRaisesRegex(ValueError,'not accessible'):verify_e2b_template('missing')
        create.assert_not_called()


if __name__=='__main__':unittest.main()
