import copy
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
from PIL import Image

ROOT=Path(__file__).resolve().parent

def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module

m=load('form_runner',ROOT/'wangp_turnaround.py')
u=load('form_ui',ROOT/'notebook_ui.py')

class NotebookFormTests(unittest.TestCase):
    def setUp(self):
        self.root=Path(tempfile.mkdtemp(prefix='wangp-ui-test-')).resolve()
        image=Image.new('RGB',(300,600),'purple')
        stream=io.BytesIO();image.save(stream,format='PNG');self.image_bytes=stream.getvalue()
        self.source=self.root/'source.png';self.source.write_bytes(self.image_bytes)
        self.form=u.TurnaroundForm(m)
        self.form.base.value=str(self.root)
        self.form.output.value=str(self.root/'outputs')
        self.form.cache.value=str(self.root/'cache')
        self.form.width.value=512;self.form.height.value=512
    def tearDown(self):
        m.set_command_control()
        if self.form.busy:
            self.form._stop();self.form.thread.join(timeout=5)
        for path,prefix in [(self.root,'wangp-ui-test-'),(self.form.upload_dir,'wangp-form-uploads-')]:
            path=path.resolve();assert path.parent==Path(tempfile.gettempdir()).resolve() and path.name.startswith(prefix)
            shutil.rmtree(path)
        self.form.widget.close()
    def prepare(self):
        self.form.roles[0].references[0].path.value=str(self.source)
        self.form._preview();self.assertIsNotNone(self.form.prepared)
        self.form._confirm();self.assertTrue(self.form.prepared['references_confirmed'])
    def test_init_has_no_model_action(self):
        with patch.object(m,'execute_queue',side_effect=AssertionError('Unexpected inference')):
            self.assertTrue(self.form.generate_button.disabled)
            self.assertTrue(self.form.stop_button.disabled)
            self.assertIsNone(self.form.prepared)
    def test_add_remove_roles(self):
        self.form.add_character();self.assertEqual(len(self.form.roles),2)
        self.form.remove_character(self.form.roles[-1]);self.assertEqual(len(self.form.roles),1)
    def test_preset_changes_defaults(self):
        self.form.preset.value='krea2_raw_identity_v1_2'
        self.assertEqual(self.form.steps.value,20);self.assertEqual(self.form.guidance.value,2)
        self.assertFalse(self.form.guidance.disabled)
    def test_preview_confirmation_invalidated_by_edit(self):
        self.prepare();self.assertFalse(self.form.generate_button.disabled)
        self.form.roles[0].locked.value='bare shoulders'
        self.assertIsNone(self.form.prepared);self.assertTrue(self.form.generate_button.disabled)
    def test_upload_formats(self):
        seven={'reference.png':{'metadata':{'name':'reference.png'},'content':self.image_bytes}}
        eight=({'name':'reference.png','content':memoryview(self.image_bytes)},)
        for value in (seven,eight):
            p=u.save_image_upload(value,self.root/'uploads')
            self.assertEqual(p.read_bytes(),self.image_bytes)
    def test_unsafe_or_invalid_upload(self):
        with self.assertRaises(ValueError):u.save_image_upload(({'name':'../bad.png','content':self.image_bytes},),self.root/'uploads')
        with self.assertRaises(Exception):u.save_image_upload(({'name':'bad.png','content':b'not-image'},),self.root/'uploads')
    def test_failed_image_upload_clears_state(self):
        row=self.form.roles[0].references[0]
        row._uploaded({'new':({'name':'bad.png','content':b'invalid'},)})
        self.assertFalse(row.upload.value)
    def test_secret_import_clears_state(self):
        payload=json.dumps({'HF_TOKEN':'not-a-real-token'}).encode()
        self.form._import_uploaded({'new':({'name':'config.json','content':payload},)})
        self.assertFalse(self.form.config_upload.value)
        self.assertIn('凭据',self.form.status.value)
    def test_config_roundtrip_preserves_supported_extremes(self):
        self.form.roles[0].references[0].path.value=str(self.source)
        cfg=self.form.config()
        cfg['repo_revision']='a'*40;cfg['repo_url']='https://github.com/owner/WanGP.git';cfg['max_jobs']=7
        cfg['defaults']['adapter_strength']=.01;cfg['total_timeout_minutes']=1
        cfg['characters'][0]['references'][0]['max_side']=1536
        cfg['model_source']['transformer']['target']='weights/custom.safetensors'
        self.form.load_config(cfg)
        actual=self.form.config()
        self.assertEqual(actual['repo_revision'],'a'*40);self.assertEqual(actual['repo_url'],cfg['repo_url'])
        self.assertEqual(actual['max_jobs'],7);self.assertEqual(actual['total_timeout_minutes'],1)
        self.assertEqual(actual['defaults']['adapter_strength'],.01)
        self.assertEqual(actual['characters'][0]['references'][0]['max_side'],1536)
        self.assertEqual(actual['model_source']['transformer']['target'],'weights/custom.safetensors')
    def test_disallows_unrepresented_import_fields(self):
        self.form.roles[0].references[0].path.value=str(self.source);cfg=self.form.config()
        cfg['characters'][0]['parameters']['append_layout_prompt']=False
        with self.assertRaises(ValueError):self.form.load_config(cfg)
    def test_generate_double_click_and_stop(self):
        self.prepare();entered=threading.Event()
        def fake_execute(c,**kwargs):
            entered.set()
            m.command([sys.executable,'-c','import time;time.sleep(30)'],time.monotonic()+10)
        with patch.object(m,'execute_queue',side_effect=fake_execute):
            self.assertTrue(self.form.start_action('generate'));self.assertTrue(entered.wait(2))
            self.assertFalse(self.form.start_action('generate'))
            self.form._stop();self.form.thread.join(timeout=5)
        self.assertFalse(self.form.busy);self.assertTrue(self.form.stop_button.disabled)
        self.assertIsNone(self.form.result)
    def test_display_error_still_unlocks(self):
        self.prepare()
        result={'status':'generated_candidates','outputs':[{'filename':'missing.png','path':str(self.root/'missing.png')}], 'errors':[]}
        with patch.object(m,'execute_queue',return_value=result),patch.object(u,'DisplayImage',side_effect=OSError('display failed')):
            self.form.start_action('generate');self.form.thread.join(timeout=5)
        self.assertFalse(self.form.busy);self.assertFalse(self.form.preview_button.disabled)
        self.assertIn('预览失败',self.form.log.value)
    def test_new_failure_does_not_show_old_result(self):
        self.prepare();self.form.result={'outputs':[{'filename':'old.png','path':'old.png'}]}
        with patch.object(m,'execute_queue',side_effect=RuntimeError('new failure')):
            self.form.start_action('generate');self.form.thread.join(timeout=5)
        self.assertIsNone(self.form.result);self.assertFalse(self.form.busy)
    def test_busy_form_cannot_be_reinitialized(self):
        import types
        notebook=json.loads((ROOT/'WanGP_Universal_Character_Turnaround.ipynb').read_text())
        cell=next(c for c in notebook['cells'] if c['cell_type']=='code' and 'UI_SOURCE = ' in ''.join(c['source']))
        for existing in [types.SimpleNamespace(busy=True,thread=None),types.SimpleNamespace(busy=False,thread=types.SimpleNamespace(is_alive=lambda:True))]:
            sentinel=object();scope={'turnaround_form':existing,'runner':sentinel}
            with self.assertRaises(RuntimeError):exec(compile(''.join(cell['source']),'form-reinit','exec'),scope)
            self.assertIs(scope['turnaround_form'],existing);self.assertIs(scope['runner'],sentinel)

    def test_cancel_before_launch(self):
        event=threading.Event();event.set();m.set_command_control(cancel_event=event)
        with patch.object(subprocess,'Popen',side_effect=AssertionError('Cancelled operation launched subprocess')):
            with self.assertRaises(InterruptedError):m.command([sys.executable,'-c','pass'],time.monotonic()+2)
    def test_cancel_from_progress_callback_prevents_launch(self):
        event=threading.Event();m.set_command_control(lambda _:event.set(),event)
        with patch.object(subprocess,'Popen',side_effect=AssertionError('Cancelled operation launched subprocess')):
            with self.assertRaises(InterruptedError):m.command([sys.executable,'-c','pass'],time.monotonic()+2)
    def test_stop_only_own_group_and_no_next_phase(self):
        unrelated=subprocess.Popen([sys.executable,'-c','import time;time.sleep(30)'],start_new_session=True)
        event=threading.Event();started=threading.Event();finished=threading.Event();errors=[];next_phase=[]
        def work():
            m.set_command_control(lambda line:started.set() if 'READY' in line else None,event)
            try:
                m.command([sys.executable,'-u','-c','print("READY");import time;time.sleep(30)'],time.monotonic()+10)
                next_phase.append(True)
                m.command([sys.executable,'-c','pass'],time.monotonic()+10)
            except Exception as exc:errors.append(exc)
            finally:m.set_command_control();finished.set()
        thread=threading.Thread(target=work);thread.start()
        try:
            self.assertTrue(started.wait(2));m.stop_active_processes(event)
            self.assertTrue(finished.wait(3));thread.join(timeout=1)
            self.assertIsNone(unrelated.poll());self.assertFalse(next_phase);self.assertTrue(errors)
            self.assertFalse(m._ACTIVE_PROCESS_GROUPS)
        finally:
            assert unrelated.pid>1 and unrelated.pid!=os.getpgrp()
            os.killpg(unrelated.pid,signal.SIGKILL);unrelated.wait(timeout=3)
    def test_thread_local_progress_isolated(self):
        received=[[],[]]
        def work(i):
            m.set_command_control(received[i].append,threading.Event())
            try:m.command([sys.executable,'-c',f'print("MARKER_{i}")'],time.monotonic()+3)
            finally:m.set_command_control()
        threads=[threading.Thread(target=work,args=(i,)) for i in range(2)]
        for t in threads:t.start()
        for t in threads:t.join(timeout=4)
        self.assertTrue(any('MARKER_0' in x for x in received[0]));self.assertFalse(any('MARKER_1' in x for x in received[0]))
        self.assertTrue(any('MARKER_1' in x for x in received[1]));self.assertFalse(any('MARKER_0' in x for x in received[1]))

if __name__=='__main__':unittest.main(verbosity=2)
