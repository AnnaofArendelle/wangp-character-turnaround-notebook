"""ipywidgets controls for the portable WanGP notebook. No inference on display."""
from __future__ import annotations
import copy
import hashlib
import html
import io
import json
from pathlib import Path
import re
import tempfile
import threading
import time
import uuid
import ipywidgets as W
from IPython.display import display, Image as DisplayImage, Markdown, FileLink


def upload_records(value):
    """Normalize ipywidgets 7 dictionaries and 8 tuples without retaining binary state."""
    if isinstance(value, dict):
        return [dict(item, name=item.get('name', name)) for name, item in value.items()]
    if isinstance(value, (tuple, list)):
        return [dict(item) for item in value]
    if not value:
        return []
    raise ValueError('Unsupported upload payload')


def save_image_upload(value, directory):
    from PIL import Image
    records = upload_records(value)
    if len(records) != 1:
        raise ValueError('Upload one image per reference slot')
    item = records[0]
    name = item.get('name', '')
    if not name or Path(name).name != name or '\\' in name or name in ('.', '..'):
        raise ValueError('Unsafe upload filename')
    content = bytes(item['content'])
    if not content or len(content) > 20 * 1024 * 1024:
        raise ValueError('Reference image must be nonempty and at most 20 MiB')
    with Image.open(io.BytesIO(content)) as image:
        image.verify()
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / (uuid.uuid4().hex[:8] + '-' + name)
    if target.exists():
        raise RuntimeError('Upload target already exists')
    target.write_bytes(content)
    return target


def input_widget(cls, description, **kwargs):
    return cls(description=description, style={'description_width':'145px'},
               layout=W.Layout(width='100%'), **kwargs)


class SourceForm:
    def __init__(self, owner, title, main=False):
        self.owner = owner
        self.main = main
        self.extra={}
        self.mode = input_widget(W.Dropdown, title, options=[('默认源','default'),('Hugging Face','huggingface'),('本地兼容权重','local')], value='huggingface' if main else 'default')
        self.repo = input_widget(W.Text, 'HF repo_id', value='DeepBeepMeep/krea-2' if main else '', placeholder='owner/repository')
        self.filename = input_widget(W.Text, 'HF 文件名', value='', placeholder='主模型可留空按预设；自定义源请填写文件名')
        self.revision = input_widget(W.Text, 'HF revision', value='main')
        self.path = input_widget(W.Text, '本地文件路径', value='', placeholder='/absolute/compatible.safetensors')
        self.sha = input_widget(W.Text, '可选 SHA256', value='')
        self.controls = [self.mode,self.repo,self.filename,self.revision,self.path,self.sha]
        self.box = W.VBox(self.controls)
        self.mode.observe(lambda _: self.sync_disabled(), names='value')
        self.sync_disabled()
    def sync_disabled(self):
        busy = self.owner.busy
        self.mode.disabled = busy
        for item in (self.repo,self.filename,self.revision):item.disabled = busy or self.mode.value!='huggingface'
        self.path.disabled = busy or self.mode.value!='local'
        self.sha.disabled = busy or self.mode.value=='default'
    def config(self):
        if self.mode.value=='default':return None
        if self.mode.value=='local':
            result={'path':self.path.value.strip()}
            if not result['path']:raise ValueError('Fill the local weight path')
        else:
            filename=self.filename.value.strip()
            if not filename and self.main:
                filename=self.owner.runner.CATALOG[self.owner.preset.value]['transformer'][self.owner.quant.value]
            result={'repo_id':self.repo.value.strip(),'filename':filename,'revision':self.revision.value.strip() or 'main'}
        if self.sha.value.strip():result['sha256']=self.sha.value.strip()
        result.update(self.extra)
        return result
    def load(self,spec):
        self.extra={}
        if spec and set(spec)-{'path','repo_id','filename','revision','sha256','target','kind'}:raise ValueError('表单不支持这个源字段；不会静默丢弃')
        if spec and spec.get('target'):self.extra['target']=spec['target']
        if not spec:
            self.mode.value='default';return
        if spec.get('path'):
            self.mode.value='local';self.path.value=str(spec['path'])
        else:
            self.mode.value='huggingface';self.repo.value=spec.get('repo_id','');self.filename.value=spec.get('filename','');self.revision.value=spec.get('revision','main')
        self.sha.value=spec.get('sha256','')


class ReferenceForm:
    def __init__(self, owner, index):
        self.owner=owner
        self.index=index
        self.path=input_widget(W.Text,f'参考图 {index} 路径',value='',placeholder='选择上传，或填 /kaggle/input/... / /content/...；第2张可留空')
        self.upload=W.FileUpload(accept='.png,.jpg,.jpeg,.webp',multiple=False,description=f'上传参考图 {index}')
        self.saved=W.Label(value='未上传')
        self.kind=input_widget(W.Dropdown,'参考图用途',options=[('服装/发型主参考','appearance'),('正面','front'),('侧面','side'),('背面','back'),('脸部细节裁切','detail'),('其他/自定义','unknown')],value='appearance' if index==1 else 'detail')
        self.purpose=input_widget(W.Text,'用途补充',value='',placeholder='例如：图1服装发型为准；图2只补脸部细节')
        self.independent=input_widget(W.Checkbox,'独立角度（非同源裁切）',value=False)
        self.crop_enabled=input_widget(W.Checkbox,'启用裁切',value=False)
        self.crop=[input_widget(W.FloatSlider,label,min=0,max=1,step=.01,value=value,readout_format='.2f')
                   for label,value in [('左',0),('上',0),('右',1),('下',1)]]
        self.max_side=input_widget(W.IntText,'参考图最长边',value=1024)
        self.controls=[self.path,self.upload,self.kind,self.purpose,self.independent,self.crop_enabled,self.max_side,*self.crop]
        advanced=W.Accordion(children=[W.VBox([self.crop_enabled,*self.crop,self.max_side])])
        advanced.set_title(0,'裁切 / 大小（预览后确认）')
        self.box=W.VBox([self.path,W.HBox([self.upload,self.saved]),self.kind,self.purpose,self.independent,advanced])
        self._uploading=False
        self.upload.observe(self._uploaded,names='value')
    def _uploaded(self,change):
        if self._uploading or not upload_records(change['new']):return
        if self.owner.busy:
            self.owner.message('运行期间不接受参考图修改',error=True);return
        self.owner._changed(None)
        self._uploading=True
        try:
            p=save_image_upload(change['new'],self.owner.upload_dir)
            self.path.value=str(p)
            self.saved.value='已保存：'+p.name
            self.upload.value=() if isinstance(self.upload.value,tuple) else {}
        except Exception as exc:self.owner.message(str(exc),error=True)
        finally:
            try:self.upload.value=() if isinstance(self.upload.value,tuple) else {}
            finally:self._uploading=False
    def config(self):
        if not self.path.value.strip():return None
        labels={'appearance':'authoritative costume and hairstyle','front':'front appearance reference','side':'side profile appearance reference','back':'rear appearance reference','detail':'face detail crop, not a new angle','unknown':'appearance reference'}
        result={'path':self.path.value.strip(),'purpose':self.purpose.value.strip() or labels[self.kind.value],
                'view':self.kind.value if self.kind.value in ('front','side','back','detail') else 'unknown',
                'independent':bool(self.independent.value),'max_side':self.max_side.value}
        if self.crop_enabled.value:result['crop']=[w.value for w in self.crop]
        return result
    def load(self,spec):
        self.path.value=spec.get('path','');self.purpose.value=spec.get('purpose','')
        self.kind.value=spec.get('view','unknown') if spec.get('view') in ('front','side','back','detail') else 'unknown'
        self.independent.value=spec.get('independent',False)
        box=spec.get('crop');self.crop_enabled.value=box is not None
        if box:
            for w,v in zip(self.crop,box):w.value=v
        self.max_side.value=int(spec.get('max_side',1024))


class CharacterForm:
    def __init__(self, owner, index, data=None):
        self.owner=owner
        self.id=input_widget(W.Text,'唯一角色 ID',value=f'character_{index:02d}',placeholder='英文/数字/下划线，不能重复')
        self.name=input_widget(W.Text,'角色名称',value=f'角色 {index}')
        self.enabled=input_widget(W.Checkbox,'参与本次生成',value=True)
        self.prompt=input_widget(W.Textarea,'提示词',value='Preserve the same character in the references.',rows=4)
        self.locked=input_widget(W.Textarea,'服装 / 发型锁定',value='',rows=3,placeholder='写清领口、裸肩/肩带、袖子、发型结构与方向等')
        self.avoid=input_widget(W.Textarea,'不要新增的细节',value='',rows=2)
        self.seeds=input_widget(W.Text,'角色随机种子（可选）',value='',placeholder='留空沿用全局，或填 123,124')
        self.overrides={k:input_widget(W.Text,label,value='',placeholder='留空沿用全局') for k,label in [('width','角色宽度'),('height','角色高度'),('steps','角色采样步数'),('guidance','角色 guidance')]}
        self.negative=input_widget(W.Textarea,'负向提示词（RAW）',value='',rows=2,placeholder='Turbo guidance=0，不能指望负向提示词生效')
        self.references=[ReferenceForm(owner,1),ReferenceForm(owner,2)]
        self.remove=W.Button(description='删除此角色',button_style='warning')
        self.remove.on_click(lambda _: owner.remove_character(self))
        ref_tabs=W.Accordion(children=[r.box for r in self.references]);ref_tabs.set_title(0,'参考图 1（必填）');ref_tabs.set_title(1,'参考图 2（可选，模型最多2张）')
        advanced=W.Accordion(children=[W.VBox([self.seeds,*self.overrides.values(),self.negative])]);advanced.set_title(0,'角色专属参数（可选）')
        self.box=W.VBox([W.HBox([self.id,self.name]),self.enabled,self.prompt,self.locked,self.avoid,ref_tabs,advanced,self.remove])
        self.controls=[self.id,self.name,self.enabled,self.prompt,self.locked,self.avoid,self.seeds,self.negative,*self.overrides.values(),*(w for r in self.references for w in r.controls)]
        if data:self.load(data)
    def config(self):
        refs=[r.config() for r in self.references];refs=[r for r in refs if r is not None]
        result={'id':self.id.value.strip(),'name':self.name.value.strip(),'enabled':bool(self.enabled.value),
                'prompt':self.prompt.value,'locked_features':self.locked.value,'avoid':self.avoid.value,'references':refs,'parameters':{}}
        for key,w in self.overrides.items():
            if w.value.strip():result['parameters'][key]=float(w.value) if key=='guidance' else int(w.value)
        if self.negative.value.strip():result['parameters']['negative_prompt']=self.negative.value
        if self.seeds.value.strip():result['seeds']=[int(x.strip()) for x in self.seeds.value.split(',') if x.strip()]
        return result
    def load(self,data):
        self.id.value=data.get('id',self.id.value);self.name.value=data.get('name',self.id.value)
        self.enabled.value=data.get('enabled',True);self.prompt.value=data.get('prompt','')
        self.locked.value=data.get('locked_features','');self.avoid.value=data.get('avoid','')
        self.seeds.value=','.join(map(str,data.get('seeds',[])))
        for k,w in self.overrides.items():
            v=data.get('parameters',{}).get(k);w.value='' if v is None else str(v)
        self.negative.value=data.get('parameters',{}).get('negative_prompt','')
        if len(data.get('references',[]))>2:raise ValueError('当前模型最多2张参考图')
        for row,spec in zip(self.references,data.get('references',[])):row.load(spec)


class TurnaroundForm:
    def __init__(self,runner,example_config=None):
        self.runner=runner;self.example_config=copy.deepcopy(example_config)
        self.busy=False;self.prepared=None;self.last_run=None;self.result=None;self.archive=None
        self.thread=None;self.cancel_event=None;self._signature=None;self._suspend=False;self._counter=0;self.extra_config={}
        self.upload_dir=Path(tempfile.mkdtemp(prefix='wangp-form-uploads-'))
        self.status=W.HTML(value='<b>填写表单 → 预览参考图 → 确认 → 开始生成</b>')
        self.log=input_widget(W.Textarea,'实时日志',value='',rows=14);self.log.disabled=True
        self.preview=W.Output();self._log_lock=threading.Lock();self._last_log_update=0;self._log_text=''
        self.preset=input_widget(W.Dropdown,'模型预设',options=[('Krea2 Turbo Identity v2（8步）','krea2_turbo_identity_v2'),('Krea2 RAW Identity v1.2（20步）','krea2_raw_identity_v1_2')],value='krea2_turbo_identity_v2')
        self.quant=input_widget(W.Dropdown,'主模型精度',options=['int8','bf16'],value='int8')
        self.encoder_quant=input_widget(W.Dropdown,'编码器精度',options=['int8','bf16'],value='int8')
        self.width=input_widget(W.IntText,'输出整图宽度',value=2560);self.height=input_widget(W.IntText,'输出整图高度',value=1440)
        self.steps=input_widget(W.IntSlider,'采样步数',value=8,min=1,max=100)
        self.guidance=input_widget(W.FloatSlider,'guidance（RAW）',value=0,min=0,max=20,step=.1)
        self.seed=input_widget(W.Text,'全局随机种子',value='202612100')
        self.negative=input_widget(W.Textarea,'全局负向提示词（RAW）',value='',rows=2)
        self.strength=input_widget(W.FloatText,'身份适配器强度',value=1)
        self.layout_prompt=input_widget(W.Checkbox,'追加三视图布局指令',value=True)
        self.budget=input_widget(W.IntSlider,'总运行时限（分钟）',value=60,min=1,max=240,step=1)
        self.setup_budget=input_widget(W.IntSlider,'安装时限（分钟）',value=20,min=1,max=120)
        self.profile=input_widget(W.Dropdown,'内存策略 profile',options=[1,2,3,4,5],value=5)
        self.gpu=input_widget(W.IntText,'GPU 索引',value=0);self.preload=input_widget(W.IntText,'预加载 MB',value=0)
        self.ram=input_widget(W.Text,'RAM预算GB（可选）',value='')
        self.chunker=input_widget(W.Dropdown,'输入分块',options=['auto','on','off','extreme'],value='auto')
        self.base=input_widget(W.Text,'参考路径根目录',value=str(Path.cwd()))
        self.cache=input_widget(W.Text,'本地缓存根目录',value='',placeholder='留空自动 /tmp 或 /content')
        self.hf_cache=input_widget(W.Text,'持久 HF 缓存（可选）',value='')
        self.output=input_widget(W.Text,'输出根目录',value='',placeholder='留空自动选择平台目录')
        self.reuse_python=input_widget(W.Text,'复用 Python（可选）',value='')
        self.reuse_repo=input_widget(W.Text,'复用源码（可选）',value='')
        self.offline=input_widget(W.Checkbox,'仅使用已有缓存（离线）',value=False)
        self.low_ram=input_widget(W.Checkbox,'允许低 RAM 实验',value=False)
        self.hardware=input_widget(W.Checkbox,'允许非 T4 实验',value=False)
        self.main_source=SourceForm(self,'主模型来源',main=True)
        self.encoder_source=SourceForm(self,'编码器来源（可选）')
        self.adapter_source=SourceForm(self,'身份适配器来源（可选）')
        self.aux=input_widget(W.Textarea,'辅助源列表 JSON（可选）',value='',rows=3)
        self.cache_files=input_widget(W.Textarea,'缓存映射 JSON（可选）',value='',rows=3)
        self.config_upload=W.FileUpload(accept='.json',multiple=False,description='导入配置 JSON')
        self.config_upload.observe(self._import_uploaded,names='value')
        self.add=W.Button(description='+ 新增角色',button_style='info');self.add.on_click(lambda _:self.add_character())
        self.examples=W.Button(description='载入示例角色（图片需自己填）');self.examples.on_click(self._load_examples)
        self.preview_button=W.Button(description='1 预览参考图',button_style='info');self.preview_button.on_click(self._preview)
        self.confirm_button=W.Button(description='2 确认这组参考图',button_style='warning');self.confirm_button.on_click(self._confirm)
        self.generate_button=W.Button(description='3 开始生成',button_style='success');self.generate_button.on_click(lambda _:self.start_action('generate'))
        self.check_button=W.Button(description='仅 WanGP 运行时检查');self.check_button.on_click(lambda _:self.start_action('dry_run'))
        self.stop_button=W.Button(description='停止当前任务',button_style='danger');self.stop_button.on_click(self._stop)
        self.save_config_button=W.Button(description='保存表单配置 JSON');self.save_config_button.on_click(self._save_config)
        self.export_button=W.Button(description='导出上次结果 ZIP');self.export_button.on_click(self._export)
        self.download_button=W.Button(description='下载 ZIP');self.download_button.on_click(self._download)
        self.role_box=W.Accordion(children=[]);self.roles=[]
        self.global_controls=[self.preset,self.quant,self.encoder_quant,self.width,self.height,self.steps,self.guidance,self.negative,self.seed,self.strength,self.layout_prompt,self.budget,self.setup_budget,self.profile,self.gpu,self.preload,self.ram,self.chunker,self.base,self.cache,self.hf_cache,self.output,self.reuse_python,self.reuse_repo,self.offline,self.low_ram,self.hardware,self.aux,self.cache_files,self.config_upload,*self.main_source.controls,*self.encoder_source.controls,*self.adapter_source.controls]
        self._watch(self.global_controls)
        self.preset.observe(self._preset_changed,names='value')
        self.add_character()
        basic=W.VBox([self.preset,self.main_source.box,W.HBox([self.quant,self.encoder_quant]),W.HBox([self.width,self.height]),self.steps,self.guidance,self.negative,self.seed,self.strength,self.layout_prompt,self.budget])
        advanced=W.Accordion(children=[W.VBox([self.encoder_source.box,self.adapter_source.box,self.aux,self.cache_files]),W.VBox([self.base,self.cache,self.hf_cache,self.output,self.reuse_python,self.reuse_repo,self.profile,self.gpu,self.preload,self.ram,self.chunker,self.setup_budget,self.offline,self.low_ram,self.hardware])]);advanced.set_title(0,'高级模型来源 / 缓存映射');advanced.set_title(1,'运行资源 / 路径')
        actions=W.HBox([self.preview_button,self.confirm_button,self.generate_button,self.stop_button],layout=W.Layout(flex_flow='row wrap'))
        self.widget=W.VBox([W.HTML('<h3>WanGP 三视图表单</h3><p>初始化不推理。每个角色最多2张参考图；2K指整图。Turbo负向/CFG不能保证排除细节，结果须人工验收。</p>'),basic,advanced,W.HBox([self.add,self.examples,self.config_upload,self.save_config_button]),self.role_box,actions,W.HBox([self.check_button,self.export_button,self.download_button]),self.status,self.preview,self.log])
        self._buttons()
    def _watch(self,controls):
        for item in controls:
            if 'value' in item.traits() and not isinstance(item,W.FileUpload):item.observe(self._changed,names='value')
    def _changed(self,_):
        if self._suspend or self.busy:return
        self.prepared=None;self._signature=None
        self.message('配置已变更，请重新预览并确认参考图')
        self._buttons()
    def _preset_changed(self,_):
        if self.busy or self._suspend:return
        p=self.runner.CATALOG[self.preset.value]
        self.steps.value=p['steps'];self.guidance.value=p['guidance'];self._buttons()
    def _buttons(self):
        for item in self.global_controls:
            if hasattr(item,'disabled'):item.disabled=self.busy
        for role in self.roles:
            for item in role.controls:
                if hasattr(item,'disabled'):item.disabled=self.busy
            role.remove.disabled=self.busy
        for source in (self.main_source,self.encoder_source,self.adapter_source):source.sync_disabled()
        self.guidance.disabled=self.busy or self.preset.value.startswith('krea2_turbo')
        self.negative.disabled=self.guidance.disabled
        for role in self.roles:role.negative.disabled=self.guidance.disabled
        self.add.disabled=self.busy;self.examples.disabled=self.busy;self.save_config_button.disabled=self.busy
        self.preview_button.disabled=self.busy
        self.confirm_button.disabled=self.busy or self.prepared is None
        confirmed=self.prepared is not None and self.prepared.get('references_confirmed')
        self.generate_button.disabled=self.busy or not confirmed
        self.check_button.disabled=self.busy or not confirmed
        self.stop_button.disabled=not self.busy
        can_export=self.last_run is not None and (Path(self.last_run['run_dir'])/'result-manifest.json').is_file()
        self.export_button.disabled=self.busy or not can_export
        self.download_button.disabled=self.busy or self.archive is None
    def message(self,text,error=False):
        self.status.value=('<span style="color:#b00020">' if error else '<span>')+html.escape(str(text))+'</span>'
    def append_log(self,text,force=False):
        text=re.sub(r'\x1b\[[0-?]*[ -/]*[@-~]','',str(text))
        with self._log_lock:
            self._log_text=(self._log_text+text)[-100000:]
            now=time.monotonic()
            if force or now-self._last_log_update>.25:
                self.log.value=self._log_text;self._last_log_update=now
    def add_character(self,data=None):
        if self.busy:return
        if len(self.roles)>=12:self.message('表单最多12个角色；多个种子也会增加任务数量',error=True);return
        self._counter+=1
        role=CharacterForm(self,self._counter,data)
        self.roles.append(role);self._watch(role.controls)
        role.name.observe(lambda _:self._render_roles(),names='value')
        self._render_roles();self._changed(None)
    def remove_character(self,role):
        if self.busy:return
        self.roles.remove(role);self._render_roles();self._changed(None)
    def _render_roles(self):
        self.role_box.children=tuple(r.box for r in self.roles)
        for i,r in enumerate(self.roles):self.role_box.set_title(i,r.name.value or r.id.value)
    def config(self):
        source={}
        main=self.main_source.config()
        if main:source['transformer']=main
        enc=self.encoder_source.config()
        if enc:source['encoder']=enc
        adapter=self.adapter_source.config()
        if adapter:source['adapters']=[adapter]
        if self.aux.value.strip():source['auxiliary']=json.loads(self.aux.value)
        cfg={'platform':'auto','base_dir':self.base.value.strip() or str(Path.cwd()),'cache_root':self.cache.value.strip(),'hf_cache_root':self.hf_cache.value.strip(),'output_root':self.output.value.strip(),
             'model_preset':self.preset.value,'model_source':source,'cache_files':json.loads(self.cache_files.value or '{}'),
             'reuse_python':self.reuse_python.value.strip(),'reuse_repo':self.reuse_repo.value.strip(),'offline':self.offline.value,
             'total_timeout_minutes':self.budget.value,'setup_timeout_minutes':self.setup_budget.value,'max_jobs':12,
             'runtime':{'transformer_quantization':self.quant.value,'text_encoder_quantization':self.encoder_quant.value,'profile':self.profile.value,'gpu_index':self.gpu.value,'preload_mb':self.preload.value,'attention':'sdpa','inputs_chunker':self.chunker.value,'max_ram_gb':float(self.ram.value) if self.ram.value.strip() else None,'allow_low_ram':self.low_ram.value,'allow_experimental_hardware':self.hardware.value},
             'defaults':{'width':self.width.value,'height':self.height.value,'steps':self.steps.value,'guidance':self.guidance.value,'seed':int(self.seed.value),'adapter_strength':self.strength.value,'append_layout_prompt':self.layout_prompt.value,'negative_prompt':self.negative.value},
             'characters':[r.config() for r in self.roles]}
        cfg.update(copy.deepcopy(self.extra_config))
        return self.runner.resolve_config(cfg)
    def _preview(self,_=None):
        if self.busy or (self.thread is not None and self.thread.is_alive()):return
        try:
            cfg=self.config();self.prepared=self.runner.prepare_run(cfg)
            self._signature=self.runner.config_hash(cfg)
            self.preview.clear_output()
            for char in self.prepared['characters']:
                if not char.get('enabled',True):continue
                self.preview.append_display_data(Markdown('### '+html.escape(char.get('name',char['id']))))
                for i,ref in enumerate(char['references'],1):
                    self.preview.append_stdout(f'参考图 {i}: {ref.get("purpose","")}\n')
                    self.preview.append_display_data(DisplayImage(filename=ref['path'],width=360))
            self.message('预览已准备。检查人物、衣服、头发、裁切，再点击确认。尚未启动GPU。')
        except Exception as exc:
            self.prepared=None;self.message(str(exc),error=True);self.append_log(str(exc)+'\n',force=True)
        self._buttons()
    def _confirm(self,_=None):
        if self.busy:return
        try:
            if self.prepared is None or self.runner.config_hash(self.config())!=self._signature:
                raise RuntimeError('请重新预览当前配置')
            self.prepared=self.runner.confirm_references(self.prepared)
            self.message('这组参考已确认；点击开始生成才会安装/下载模型并推理。')
        except Exception as exc:self.message(str(exc),error=True)
        self._buttons()
    def start_action(self,kind):
        if self.busy or (self.thread is not None and self.thread.is_alive()):return False
        try:
            if self.prepared is None or not self.prepared.get('references_confirmed') or self.runner.config_hash(self.config())!=self._signature:
                raise RuntimeError('先预览并确认当前参考图')
            snapshot=copy.deepcopy(self.prepared)
        except Exception as exc:self.message(str(exc),error=True);return False
        self.busy=True;self.cancel_event=threading.Event();self.archive=None;self.result=None;self.last_run=None
        self.message('任务运行中。可以点击停止；停止只终止推理子进程，不会关闭云端运行时。')
        self._buttons()
        def work():
            self.runner.set_command_control(self.append_log,self.cancel_event)
            try:
                result=self.runner.execute_queue(snapshot,dry_run_only=kind=='dry_run')
                self.last_run=snapshot;self.result=result
                self.message('运行时检查完成（未生成）' if kind=='dry_run' else '文件生成已结束：'+result['status']+'；请人工看图验收')
            except Exception as exc:
                self.last_run=snapshot
                manifest=Path(snapshot['run_dir'])/'result-manifest.json'
                if manifest.is_file():self.result=json.loads(manifest.read_text())
                self.message('任务已停止/失败：'+str(exc),error=True)
                self.append_log(type(exc).__name__+': '+str(exc)+'\n',force=True)
            finally:
                try:
                    self.runner.set_command_control()
                    if kind!='dry_run':self.prepared=None;self._signature=None
                    self.append_log('\n任务子进程已退出。不用GPU时请手动断开Colab/Kaggle运行时。\n',force=True)
                    if self.result and self.result.get('outputs'):
                        for item in self.result['outputs']:
                            try:
                                self.preview.append_stdout(item['filename']+'\n')
                                self.preview.append_display_data(DisplayImage(filename=item['path'],width=900))
                            except Exception as exc:
                                self.append_log('结果预览失败：'+str(exc)+'\n',force=True)
                finally:
                    self.busy=False
                    self._buttons()
        self.thread=threading.Thread(target=work,daemon=True);self.thread.start()
        return True
    def _stop(self,_=None):
        if not self.busy:return
        self.cancel_event.set()
        stopped=self.runner.stop_active_processes(self.cancel_event)
        self.message('已请求停止，等待任务退出。终止的子进程组：'+str(stopped))
    def _save_config(self,_=None):
        if self.busy:return
        try:
            cfg=self.config();self.runner.validate_config(cfg,check_files=False)
            p=self.upload_dir/('form-config-'+uuid.uuid4().hex[:8]+'.json')
            self.runner.write_json(p,cfg)
            self.preview.append_display_data(FileLink(str(p)))
            self.message('表单配置已保存：'+str(p))
        except Exception as exc:self.message(str(exc),error=True)
    def _export(self,_=None):
        if self.busy:return
        try:
            if self.last_run is None:raise RuntimeError('没有可导出的结果')
            if self.archive is None:self.archive=self.runner.export_archive(self.last_run)
            self.message('ZIP已保存：'+str(self.archive))
            self.preview.append_display_data(FileLink(str(self.archive)))
        except Exception as exc:self.message(str(exc),error=True)
        self._buttons()
    def _download(self,_=None):
        if self.busy or self.archive is None:return
        if self.runner.detect_platform()=='colab':
            from google.colab import files
            files.download(str(self.archive))
        else:
            self.message('请在Kaggle输出面板或Jupyter文件浏览器下载：'+str(self.archive))
            self.preview.append_display_data(FileLink(str(self.archive)))
    def _import_uploaded(self,change):
        if self.busy:return
        records=upload_records(change['new'])
        if not records:return
        self._changed(None)
        try:
            if len(records)!=1:raise ValueError('每次只导入一个JSON文件')
            content=bytes(records[0]['content'])
            if len(content)>1024*1024:raise ValueError('配置文件最大1MiB')
            self.load_config(json.loads(content.decode('utf-8')))
        except Exception as exc:self.message('配置导入失败：'+str(exc),error=True)
        finally:self.config_upload.value=() if isinstance(self.config_upload.value,tuple) else {}
    def _load_examples(self,_=None):
        if self.busy or not self.example_config:return
        cfg=copy.deepcopy(self.example_config)
        for char in cfg.get('characters',[]):
            for ref in char.get('references',[]):ref['path']=''
        self.load_config(cfg)
        self.message('已载入示例提示词/角色；每张参考图仍需上传或填写路径。')
    def load_config(self,cfg):
        def secrets(value):
            if isinstance(value,dict):
                for k,v in value.items():
                    if str(k).lower() in ('token','hf_token','password','api_key'):raise ValueError('凭据不能导入表单/保存配置；请使用平台Secrets')
                    secrets(v)
            elif isinstance(value,list):
                for v in value:secrets(v)
        secrets(cfg)
        c=self.runner.resolve_config(cfg)
        for char in c['characters']:
            if set(char)-{'id','name','enabled','references','prompt','locked_features','avoid','parameters','seeds'}:raise ValueError('表单不支持额外角色字段；请使用高级Notebook')
            for ref in char.get('references',[]):
                if set(ref)-{'path','purpose','crop','max_side','view','independent'}:raise ValueError('表单不支持额外参考字段；请使用高级Notebook')
                if not 128<=int(ref.get('max_side',1024))<=4096:raise ValueError('参考图最长边须为128..4096')
        if len(c['characters'])>12:raise ValueError('表单最多12个角色')
        if int(c['total_timeout_minutes'])!=c['total_timeout_minutes'] or int(c['setup_timeout_minutes'])!=c['setup_timeout_minutes']:raise ValueError('表单时限使用整分钟；小数时限请使用高级Notebook')
        if len(c['model_source'].get('adapters') or [])>1:raise ValueError('当前表单支持一个身份适配器，不会静默丢弃额外适配器')
        if c.get('allow_no_identity_adapter') or c['model_source'].get('adapters')==[]:raise ValueError('当前表单需要身份适配器，不会静默替换无适配器配置')
        if c['runtime']['cuda_wheels']!='cu130':raise ValueError('当前表单适配cu130安装栈；其他栈请使用高级配置Notebook')
        for char in c['characters']:
            if set(char.get('parameters',{}))-{'width','height','steps','guidance','negative_prompt'}:
                raise ValueError('此配置含表单不支持的角色参数，请用高级Notebook或改为支持字段')
        validation=copy.deepcopy(c)
        for char in validation['characters']:
            if not char.get('references'):char['references']=[{'path':'__fill_reference_before_preview__.png','purpose':'appearance'}]
            for ref in char['references']:
                if not ref.get('path'):ref['path']='__fill_reference_before_preview__.png'
        self.runner.validate_config(validation,check_files=False)
        self.extra_config={k:c[k] for k in ('repo_revision','repo_url','max_jobs')}
        self.extra_config['platform']=cfg.get('platform','auto')
        self._suspend=True
        try:
            self.preset.value=c['model_preset'];self.quant.value=c['runtime']['transformer_quantization'];self.encoder_quant.value=c['runtime']['text_encoder_quantization']
            self.main_source.load(c['model_source'].get('transformer'));self.encoder_source.load(c['model_source'].get('encoder'))
            adapters=c['model_source'].get('adapters');self.adapter_source.load(adapters[0] if adapters else None)
            self.aux.value=json.dumps(c['model_source']['auxiliary'],ensure_ascii=False) if c['model_source'].get('auxiliary') is not None else ''
            self.cache_files.value=json.dumps(c.get('cache_files',{}),ensure_ascii=False)
            d=c['defaults'];p=self.runner.CATALOG[c['model_preset']]
            self.width.value=d['width'];self.height.value=d['height'];self.steps.value=d['steps'] if d['steps'] is not None else p['steps'];self.guidance.value=d['guidance'] if d['guidance'] is not None else p['guidance']
            self.seed.value=str(d['seed']);self.negative.value=d['negative_prompt'];self.strength.value=d['adapter_strength'];self.layout_prompt.value=d['append_layout_prompt']
            self.budget.value=int(c['total_timeout_minutes']);self.setup_budget.value=int(c['setup_timeout_minutes']);self.profile.value=c['runtime']['profile'];self.gpu.value=c['runtime']['gpu_index'];self.preload.value=c['runtime']['preload_mb'];self.ram.value='' if c['runtime']['max_ram_gb'] is None else str(c['runtime']['max_ram_gb']);self.chunker.value=c['runtime']['inputs_chunker']
            self.base.value=c['base_dir'];self.cache.value=c['cache_root'];self.hf_cache.value=c['hf_cache_root'];self.output.value=c['output_root'];self.reuse_python.value=c.get('reuse_python','');self.reuse_repo.value=c.get('reuse_repo','')
            self.offline.value=c['offline'];self.low_ram.value=c['runtime']['allow_low_ram'];self.hardware.value=c['runtime']['allow_experimental_hardware']
            self.roles=[];self._counter=0
            for char in c['characters']:self.add_character(char)
        finally:self._suspend=False
        self.prepared=None;self._signature=None;self._buttons()
    def close(self):
        if self.busy or (self.thread is not None and self.thread.is_alive()):
            raise RuntimeError('先停止或等待当前任务完成，不能重建正在运行的表单')
        seen=set()
        def close_tree(widget):
            if id(widget) in seen:return
            seen.add(id(widget))
            for child in getattr(widget,'children',()):close_tree(child)
            widget.close()
        close_tree(self.widget)
    def display(self):
        display(self.widget)
        return self
