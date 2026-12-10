import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import types
import unittest
from unittest.mock import patch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('turnaround', ROOT / 'wangp_turnaround.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

class PortableNotebookTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix='turnaround-notebook-test-')).resolve()
        self.image = self.root / 'input.png'
        im = Image.new('RGB', (320, 640), 'white')
        ImageDraw.Draw(im).rectangle((80, 80, 240, 560), fill='purple')
        im.save(self.image)
        self.config = {'platform': 'local', 'base_dir': str(self.root),
                       'cache_root': str(self.root / 'cache'), 'output_root': str(self.root / 'out'),
                       'defaults': {'width': 512, 'height': 512},
                       'characters': [{'id': 'hero', 'prompt': 'Same adult character.',
                           'locked_features': 'strapless gown, bare shoulders; long side-swept hair',
                           'avoid': 'shoulder straps, twin braids',
                           'references': [{'path': str(self.image), 'purpose': 'costume and hair'},
                                          {'path': str(self.image), 'purpose': 'face detail crop', 'crop': [0.1, 0, 0.9, 0.5]}]}]}
    def tearDown(self):
        resolved = self.root.resolve()
        assert resolved.parent == Path(tempfile.gettempdir()).resolve()
        assert resolved.name.startswith('turnaround-notebook-test-')
        shutil.rmtree(resolved)
    def resolved(self):
        return m.resolve_config(self.config)
    def prepared(self):
        return m.prepare_run(self.config)
    def fake_repo(self):
        repo = self.root / 'repo'
        (repo / 'defaults').mkdir(parents=True)
        for v in m.CATALOG.values():
            m.write_json(repo / 'defaults' / (v['default_id'] + '.json'),
                         {'model': {'architecture': v['architecture'], 'URLs': 'base'}, 'prompt': 'x'})
        handler = repo / 'models/krea2/krea2_handler.py'
        handler.parent.mkdir(parents=True)
        handler.write_text('class family_handler:\n    @staticmethod\n    def query_model_files(computeList, base_model_type, model_def=None):\n        return []\n')
        return repo
    def fake_hub(self, repo_id, filename, revision, **kwargs):
        p = self.root / 'hf' / repo_id / revision / filename
        p.parent.mkdir(parents=True, exist_ok=True)
        if not p.exists(): p.write_bytes((repo_id + '@' + revision + '/' + filename).encode())
        return str(p)
    def hub_patch(self):
        return patch.dict(sys.modules, {'huggingface_hub': types.SimpleNamespace(hf_hub_download=self.fake_hub)})
    def create_output(self, prepared, filename, size=(512, 512), uniform=False):
        out = Path(prepared['run_dir']) / 'outputs'
        out.mkdir(exist_ok=True)
        im = Image.new('RGB', size, 'white')
        if not uniform: ImageDraw.Draw(im).rectangle((size[0]//4, size[1]//6, size[0]*3//4, size[1]*5//6), fill='purple')
        im.save(out / filename)

    def test_paths_and_platforms(self):
        c = self.resolved()
        self.assertEqual(c['platform'], 'local')
        self.assertTrue(Path(c['cache_root']).is_absolute())
        self.assertEqual(m.detect_platform('colab'), 'colab')
        self.assertEqual(m.detect_platform('kaggle'), 'kaggle')
    def test_unknown_model_rejected(self):
        self.config['model_preset'] = 'random_diffusers_repo'
        with self.assertRaises(ValueError): self.resolved()
    def test_more_than_two_refs_rejected(self):
        self.config['characters'][0]['references'] *= 2
        with self.assertRaises(ValueError): m.validate_config(self.resolved())
    def test_bad_crop_rejected(self):
        self.config['characters'][0]['references'][0]['crop'] = [0.9, 0, 0.1, 1]
        with self.assertRaises(ValueError): m.validate_config(self.resolved())
    def test_bad_dimensions_rejected(self):
        self.config['defaults'].update(width=2561, height=1440)
        with self.assertRaises(ValueError): m.validate_config(self.resolved())
        self.config['defaults'].update(width=4096, height=4096)
        with self.assertRaises(ValueError): m.validate_config(self.resolved())
    def test_unique_character_ids(self):
        self.config['characters'] *= 2
        with self.assertRaises(ValueError): m.validate_config(self.resolved())
    def test_secret_config_rejected(self):
        self.config['HF_TOKEN'] = 'not-a-real-token'
        with self.assertRaises(ValueError): m.validate_config(self.resolved())
    def test_prepare_crop_order_hashes(self):
        c = self.prepared()
        refs = c['characters'][0]['references']
        self.assertEqual(len(refs), 2)
        with Image.open(refs[0]['path']) as im:
            self.assertEqual(im.size, (320, 640))
        with Image.open(refs[1]['path']) as im:
            self.assertEqual(im.size, (256, 320))
        provenance = json.loads((Path(c['run_dir']) / 'reference-provenance.json').read_text())
        self.assertEqual(provenance[0]['reference_number'], 1)
        self.assertEqual(m.digest_file(refs[0]['path']), provenance[0]['prepared_sha256'])
    def test_requires_confirmation(self):
        c = self.prepared()
        with self.assertRaises(RuntimeError): m.execute_queue(c)
    def test_confirmation_bound_to_reference(self):
        c = m.confirm_references(self.prepared())
        Image.new('RGB', (320, 640), 'black').save(c['characters'][0]['references'][0]['path'])
        with self.assertRaises(ValueError): m.execute_queue(c)
    def test_turbo_and_raw_params(self):
        c = self.prepared(); task = m.make_tasks(c, 'custom')[0]
        self.assertEqual(task['num_inference_steps'], 8)
        self.assertEqual(task['guidance_scale'], 0)
        self.assertEqual(task['video_prompt_type'], 'I')
        self.assertIn('bare shoulders', task['prompt'])
        self.assertIn('twin braids', task['prompt'])
        c['model_preset'] = 'krea2_raw_identity_v1_2'
        task = m.make_tasks(c, 'custom')[0]
        self.assertEqual(task['num_inference_steps'], 20)
        self.assertEqual(task['guidance_scale'], 2)
    def test_side_reference_requires_explicit_declaration(self):
        self.config['characters'][0]['references'][1]['purpose'] = 'face crop, not an independent side angle'
        report = m.validate_config(self.resolved())
        self.assertTrue(any('no reference explicitly declared' in w for w in report['warnings']))
        self.config['characters'][0]['references'][1].update(view='side', independent=True)
        report = m.validate_config(self.resolved())
        self.assertFalse(any('no reference explicitly declared' in w for w in report['warnings']))

    def test_seed_variants(self):
        self.config['characters'][0]['seeds'] = [1, 2, 3]
        c = self.prepared(); tasks = m.make_tasks(c, 'custom')
        self.assertEqual(len({t['output_filename'] for t in tasks}), 3)
    def test_global_strength_validation(self):
        for value in [float('nan'), float('inf'), 'x', 0, -1]:
            self.config['defaults']['adapter_strength'] = value
            with self.assertRaises(ValueError): m.validate_config(self.resolved())
    def test_role_strength_override_rejected(self):
        self.config['characters'][0]['parameters'] = {'adapter_strength': 0.8}
        with self.assertRaises(ValueError): m.validate_config(self.resolved())
    def test_empty_identity_adapter_rejected(self):
        self.config['model_source'] = {'adapters': []}
        with self.assertRaises(ValueError): m.validate_config(self.resolved())
    def test_source_spec(self):
        with self.assertRaises(ValueError): m.source_spec({'repo_id': 'owner/model'})
        with self.assertRaises(ValueError): m.source_spec({'repo_id': 'owner/model', 'filename': '../model.safetensors'})
        with self.assertRaises(ValueError): m.source_spec({'path': 'x', 'token': 'x'})
    def test_custom_model_and_strength_namespace(self):
        c = self.prepared(); repo = self.fake_repo()
        with self.hub_patch():
            first, view = m.assemble_model(c, repo)
            c['defaults']['adapter_strength'] = 0.8
            second, view2 = m.assemble_model(c, repo)
        self.assertNotEqual(first, second)
        definition = json.loads((repo / 'finetunes' / (second + '.json')).read_text())
        self.assertEqual(definition['model']['architecture'], 'krea2_turbo_edit')
        self.assertEqual(definition['model']['loras_multipliers'], [0.8])
        self.assertTrue(Path(definition['model']['URLs'][0]).is_absolute())
        self.assertTrue((view / 'Qwen3-VL-4B-Instruct/config.json').is_file())
    def test_same_basename_different_repo_does_not_reuse(self):
        c = self.prepared(); repo = self.fake_repo()
        with self.hub_patch():
            c['model_source'] = {'transformer': {'repo_id': 'one/model', 'filename': 'weights.safetensors'}}
            one, view1 = m.assemble_model(c, repo)
            c['model_source'] = {'transformer': {'repo_id': 'two/model', 'filename': 'weights.safetensors'}}
            two, view2 = m.assemble_model(c, repo)
        self.assertNotEqual(one, two)
        self.assertNotEqual(m.digest_file(view1 / 'transformer/weights.safetensors'), m.digest_file(view2 / 'transformer/weights.safetensors'))
    def test_source_cache_sha_conflict(self):
        c = self.prepared()
        path = self.root / 'weights.safetensors'; path.write_bytes(b'test')
        c['cache_files'] = {'weights.safetensors': {'path': str(path), 'sha256': 'b'*64}}
        with self.hub_patch(), self.assertRaises(ValueError):
            m.fetch_source({'repo_id': 'one/model', 'filename': 'weights.safetensors', 'sha256': 'a'*64}, c)
    def test_incomplete_auxiliary_rejected(self):
        c = self.prepared(); repo = self.fake_repo(); c['model_source'] = {'auxiliary': []}
        with self.hub_patch(), self.assertRaises(RuntimeError): m.assemble_model(c, repo)
    def test_reuse_python_preserves_venv_path(self):
        c = self.prepared(); repo = self.fake_repo()
        python = self.root / 'venv/bin/python'; python.parent.mkdir(parents=True); python.symlink_to(sys.executable)
        c['reuse_python'] = str(python)
        with patch.object(m.subprocess, 'run', return_value=types.SimpleNamespace(returncode=0)):
            actual = m.ensure_python(c, repo, time.monotonic()+5, {})
        self.assertEqual(str(actual), str(python))
    def test_setup_failure_writes_manifest(self):
        c = m.confirm_references(self.prepared())
        with patch.object(m, 'setup_runtime', side_effect=RuntimeError('fake setup failure')) as setup:
            with self.assertRaises(RuntimeError): m.execute_queue(c)
        self.assertIn('deadline_override', setup.call_args.kwargs)
        run = Path(c['run_dir'])
        self.assertTrue((run / 'failure.json').is_file())
        self.assertEqual(json.loads((run / 'result-manifest.json').read_text())['status'], 'failed')
    def test_old_outputs_and_repeat_execution_rejected(self):
        c = m.confirm_references(self.prepared())
        filename = m.make_tasks(c, 'x')[0]['output_filename']
        self.create_output(c, filename)
        with self.assertRaises(RuntimeError): m.execute_queue(c)
    def test_mock_full_execution(self):
        c = m.confirm_references(self.prepared())
        def fake_command(argv, *args, **kwargs):
            payload = json.loads(Path(argv[-1]).read_text())
            tasks = m.make_tasks(payload, 'test-model')
            m.write_json(Path(payload['run_dir']) / 'generation_settings.json', tasks)
            for task in tasks: self.create_output(payload, task['output_filename'])
        with patch.object(m, 'command', side_effect=fake_command):
            result = m.execute_queue(c, {'python': sys.executable, 'repo': str(self.root)})
        self.assertEqual(result['status'], 'generated_candidates')
        self.assertEqual(result['outputs'][0]['size'], [512, 512])
        with self.assertRaises(RuntimeError): m.execute_queue(c)
        archive = m.export_archive(c)
        self.assertTrue(archive.is_file())
    def test_invalid_and_partial_outputs(self):
        c = self.prepared(); c['characters'][0]['seeds'] = [1, 2, 3]
        tasks = m.make_tasks(c, 'x')
        m.write_json(Path(c['run_dir']) / 'generation_settings.json', tasks)
        self.create_output(c, tasks[0]['output_filename'])
        self.create_output(c, tasks[1]['output_filename'], uniform=True)
        self.create_output(c, tasks[2]['output_filename'], size=(256, 256))
        result = m.validate_outputs(c, True)
        self.assertEqual(result['status'], 'partial')
        self.assertEqual(len(result['outputs']), 1)
        self.assertEqual(len(result['errors']), 2)
    def test_subprocess_timeout(self):
        with self.assertRaises(subprocess.TimeoutExpired):
            m.command([sys.executable, '-c', 'import time;time.sleep(30)'], time.monotonic()+0.25)
    def test_notebook_default_run_all_is_gpu_safe(self):
        import importlib.util
        if importlib.util.find_spec('ipywidgets') is None:
            self.skipTest('Install ipywidgets to replay the form notebook without GPU')
        notebook = json.loads((ROOT / 'WanGP_Universal_Character_Turnaround.ipynb').read_text())
        scope = {'__name__': 'notebook_replay'}
        with patch('IPython.display.display', return_value=None), \
             patch.object(subprocess, 'Popen', side_effect=AssertionError('Default notebook tried to start a subprocess')):
            for index, cell in enumerate(notebook['cells']):
                if cell['cell_type'] == 'code':
                    exec(compile(''.join(cell['source']), f'notebook-cell-{index}', 'exec'), scope)
        form=scope['turnaround_form']
        self.assertFalse(form.busy)
        self.assertIsNone(form.prepared)
        self.assertTrue(form.generate_button.disabled)
        self.assertEqual(scope['MODULE_SOURCE'], (ROOT / 'wangp_turnaround.py').read_text())
        self.assertEqual(scope['UI_SOURCE'], (ROOT / 'notebook_ui.py').read_text())
        for generated,prefix in [(scope['_HELPER_DIR'],'wangp-form-notebook-'),(form.upload_dir,'wangp-form-uploads-')]:
            generated=generated.resolve()
            assert generated.parent==Path(tempfile.gettempdir()).resolve() and generated.name.startswith(prefix)
            shutil.rmtree(generated)
        form.widget.close()

    def test_setup_group_timeout(self):
        code = f'import importlib.util,sys,time; s=importlib.util.spec_from_file_location("m",{str(ROOT / "wangp_turnaround.py")!r}); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); sys.argv.append("--setup"); m.command([sys.executable,"-c","import time;time.sleep(30)"],time.monotonic()+0.25)'
        result = subprocess.run([sys.executable, '-c', code], start_new_session=True, capture_output=True, timeout=5)
        self.assertEqual(result.returncode, -9)

if __name__ == '__main__':
    unittest.main(verbosity=2)
