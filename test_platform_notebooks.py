import copy
import importlib.util
import io
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch
from PIL import Image

ROOT=Path(__file__).resolve().parent

class PlatformNotebookTests(unittest.TestCase):
    def setUp(self):
        self.root=Path(tempfile.mkdtemp(prefix='wangp-platform-test-')).resolve()
    def tearDown(self):
        assert self.root.parent==Path(tempfile.gettempdir()).resolve() and self.root.name.startswith('wangp-platform-test-')
        shutil.rmtree(self.root)
    def notebook(self,name):return json.loads((ROOT/name).read_text())
    def test_colab_has_actual_parameter_fields_and_community_metadata(self):
        nb=self.notebook('WanGP_Colab_Native_Forms.ipynb')
        self.assertEqual(nb['nbformat_minor'],0)
        codes=[c for c in nb['cells'] if c['cell_type']=='code']
        self.assertEqual(sum('#@param' in ''.join(c['source']) for c in codes),6)
        self.assertTrue(all(c['metadata']['cellView']=='form' and c['metadata'].get('id') for c in codes))
        self.assertEqual(len({c['metadata']['id'] for c in nb['cells']}),len(nb['cells']))
        count=0
        for c in codes:
            for line in c['source']:
                if '#@param' in line:
                    self.assertRegex(line,r'^\w+\s*=.*#@param\s+(\[|\{)')
                    count+=1
        self.assertGreater(count,80)
    def test_colab_default_run_all_does_not_download_or_infer(self):
        nb=self.notebook('WanGP_Colab_Native_Forms.ipynb');scope={}
        with patch.object(subprocess,'Popen',side_effect=AssertionError('Unexpected process')),patch('urllib.request.urlopen',side_effect=AssertionError('Unexpected download')):
            for i,c in enumerate(nb['cells']):
                if c['cell_type']=='code':exec(compile(''.join(c['source']),f'native-{i}','exec'),scope)
        self.assertEqual(scope['_NATIVE_ROLES'],{})
        p=scope['_directory'].resolve()
        assert p.parent==Path(tempfile.gettempdir()).resolve() and p.name.startswith('wangp-native-forms-')
        shutil.rmtree(p)
    def test_native_role_slots_can_register_without_models(self):
        nb=self.notebook('WanGP_Colab_Native_Forms.ipynb')
        codes=[c for c in nb['cells'] if c['cell_type']=='code'];scope={}
        exec(''.join(codes[0]['source']),scope)
        image=self.root/'reference.png';Image.new('RGB',(300,600),'purple').save(image)
        role=''.join(codes[2]['source']).replace('Enabled = False','Enabled = True').replace('Reference1 = ""',f'Reference1 = {str(image)!r}')
        with patch.object(subprocess,'Popen',side_effect=AssertionError('Unexpected process')):
            exec(role,scope)
            exec(role.replace('CharacterID = "elsa"','CharacterID = "new_character"'),scope)
        self.assertEqual(len(scope['_NATIVE_ROLES']),1)
        self.assertEqual(scope['_NATIVE_ROLES'][1]['id'],'new_character')
        self.assertEqual(scope['_NATIVE_ROLES'][1]['references'][0]['path'],str(image))
    def test_kaggle_compact_loader_integrity_and_no_inference(self):
        nb=self.notebook('WanGP_Kaggle_Interactive_Forms.ipynb')
        self.assertEqual(len(nb['cells']),3)
        code=next(c for c in nb['cells'] if c['cell_type']=='code')
        source=''.join(code['source']);self.assertNotIn('#@param',source)
        data={n:(ROOT/n).read_bytes() for n in ['wangp_turnaround.py','notebook_ui.py','config.example.json']}
        scope={}
        def response(url,**kwargs):return io.BytesIO(data[url.rsplit('/',1)[-1]])
        with patch('urllib.request.urlopen',side_effect=response),patch('IPython.display.display',return_value=None),patch.object(subprocess,'Popen',side_effect=AssertionError('Unexpected process')):
            exec(compile(source,'kaggle-loader','exec'),scope)
        form=scope['turnaround_form'];self.assertFalse(form.busy);self.assertTrue(form.generate_button.disabled)
        form.close()
        for p,prefix in [(scope['_directory'],'wangp-compact-form-'),(form.upload_dir,'wangp-form-uploads-')]:
            p=p.resolve();assert p.parent==Path(tempfile.gettempdir()).resolve() and p.name.startswith(prefix)
            shutil.rmtree(p)
    def test_kaggle_loader_rejects_wrong_source_bytes(self):
        nb=self.notebook('WanGP_Kaggle_Interactive_Forms.ipynb');source=''.join(next(c for c in nb['cells'] if c['cell_type']=='code')['source']);scope={}
        with patch('urllib.request.urlopen',return_value=io.BytesIO(b'wrong-source')),self.assertRaises(RuntimeError):exec(compile(source,'bad-loader','exec'),scope)
        p=scope['_directory'].resolve()
        assert p.parent==Path(tempfile.gettempdir()).resolve() and p.name.startswith('wangp-compact-form-')
        shutil.rmtree(p)

if __name__=='__main__':unittest.main(verbosity=2)
