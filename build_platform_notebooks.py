"""Generate actual Colab native parameter forms and a compact Kaggle widget entry.

Only UI annotations/metadata patterns are informed by community notebooks.
No community installation or inference code is executed or copied.
"""
from pathlib import Path
import json
import uuid
ROOT=Path(__file__).resolve().parent

def cell(kind,text,form=False,native=False):
    cid=uuid.uuid4().hex[:12]
    metadata={'id':cid}
    if form:metadata['cellView']='form'
    item={'cell_type':kind,'metadata':metadata,'source':text.splitlines(keepends=True)}
    if not native:item['id']=cid
    if kind=='code':item.update(execution_count=None,outputs=[])
    return item

def md(text,native=False):return cell('markdown',text,native=native)
def code(text,native=False,form=False):return cell('code',text,native=native,form=form)

GENERAL='''#@markdown ## 1. 模型与输出参数（直接在表单填写，然后运行此单元保存参数）
ModelPreset = "krea2_turbo_identity_v2" #@param ["krea2_turbo_identity_v2", "krea2_raw_identity_v1_2"]
SourceType = "Hugging Face" #@param ["Hugging Face", "Local checkpoint"]
ModelRepo = "DeepBeepMeep/krea-2" #@param {type:"string"}
ModelFilename = "" #@param {type:"string"}
ModelRevision = "main" #@param {type:"string"}
LocalModelPath = "" #@param {type:"string"}
#@markdown 主模型文件名留空时使用所选Krea2预设；自定义权重须兼容架构。
Width = 2560 #@param {type:"integer"}
Height = 1440 #@param {type:"integer"}
Steps = 0 #@param {type:"integer"}
Guidance = -1.0 #@param {type:"number"}
#@markdown Steps=0使用预设（Turbo8/RAW20）；Guidance=-1使用预设。2K指整图。
Seed = 202612100 #@param {type:"integer"}
NegativePrompt = "" #@param {type:"string"}
AdapterStrength = 1.0 #@param {type:"number"}
TransformerPrecision = "int8" #@param ["int8", "bf16"]
EncoderPrecision = "int8" #@param ["int8", "bf16"]
BaseDirectory = "" #@param {type:"string"}
OutputDirectory = "" #@param {type:"string"}
CacheDirectory = "" #@param {type:"string"}
HFCacheDirectory = "" #@param {type:"string"}
TotalMinutes = 60 #@param {type:"integer"}
SetupMinutes = 20 #@param {type:"integer"}
MemoryProfile = "5" #@param ["1","2","3","4","5"]
GPUIndex = 0 #@param {type:"integer"}
PreloadMB = 0 #@param {type:"integer"}
ReusePython = "" #@param {type:"string"}
ReuseRepo = "" #@param {type:"string"}
Offline = False #@param {type:"boolean"}
AllowLowRAM = False #@param {type:"boolean"}
AllowOtherGPU = False #@param {type:"boolean"}
#@markdown 布尔值在Colab显示为复选框，不需要手写True/False。此单元不下载模型或推理。
from pathlib import Path
_presets={
 "krea2_turbo_identity_v2":{"int8":"Krea2Turbo_quanto_bf16_int8.safetensors","bf16":"Krea2Turbo_bf16.safetensors"},
 "krea2_raw_identity_v1_2":{"int8":"Krea2Raw_quanto_bf16_int8.safetensors","bf16":"Krea2Raw_bf16.safetensors"},
}
_source={"path":LocalModelPath} if SourceType=="Local checkpoint" else {"repo_id":ModelRepo,"filename":ModelFilename or _presets[ModelPreset][TransformerPrecision],"revision":ModelRevision}
_NATIVE_GENERAL={"platform":"auto","base_dir":BaseDirectory or str(Path.cwd()),"output_root":OutputDirectory,"cache_root":CacheDirectory,"hf_cache_root":HFCacheDirectory,
 "model_preset":ModelPreset,"model_source":{"transformer":_source},"total_timeout_minutes":TotalMinutes,"setup_timeout_minutes":SetupMinutes,
 "reuse_python":ReusePython,"reuse_repo":ReuseRepo,"offline":Offline,
 "runtime":{"transformer_quantization":TransformerPrecision,"text_encoder_quantization":EncoderPrecision,"profile":int(MemoryProfile),"gpu_index":GPUIndex,"preload_mb":PreloadMB,"allow_low_ram":AllowLowRAM,"allow_experimental_hardware":AllowOtherGPU},
 "defaults":{"width":Width,"height":Height,"steps":None if Steps==0 else Steps,"guidance":None if Guidance<0 else Guidance,"seed":Seed,"negative_prompt":NegativePrompt,"adapter_strength":AdapterStrength}}
_NATIVE_PREPARED=None
print("参数已保存；尚未准备模型或启动推理。")
'''

SOURCES='''#@markdown ## 2. 可选编码器/适配器/缓存源（留空使用默认，运行保存）
EncoderRepo = "" #@param {type:"string"}
EncoderFilename = "" #@param {type:"string"}
EncoderRevision = "main" #@param {type:"string"}
EncoderLocalPath = "" #@param {type:"string"}
IdentityRepo = "" #@param {type:"string"}
IdentityFilename = "" #@param {type:"string"}
IdentityRevision = "main" #@param {type:"string"}
IdentityLocalPath = "" #@param {type:"string"}
CacheFilesJSON = "" #@param {type:"string"}
#@markdown 主模型、编码器、身份LoRA的来源独立；更换文件不能更换其架构。不要在表单填写HF_TOKEN，使用环境/平台Secrets。
import json
if '_NATIVE_GENERAL' not in globals():raise RuntimeError("先运行模型参数单元")
for key in ('encoder','adapters'):_NATIVE_GENERAL['model_source'].pop(key,None)
if EncoderLocalPath or EncoderRepo:
 _encoder={"path":EncoderLocalPath} if EncoderLocalPath else {"repo_id":EncoderRepo,"filename":EncoderFilename,"revision":EncoderRevision}
 _NATIVE_GENERAL['model_source']['encoder']=_encoder
if IdentityLocalPath or IdentityRepo:
 _adapter={"path":IdentityLocalPath} if IdentityLocalPath else {"repo_id":IdentityRepo,"filename":IdentityFilename,"revision":IdentityRevision}
 _NATIVE_GENERAL['model_source']['adapters']=[_adapter]
_NATIVE_GENERAL['cache_files']=json.loads(CacheFilesJSON) if CacheFilesJSON.strip() else {}
_NATIVE_PREPARED=None
print('可选来源已保存；没有下载模型。')
'''

def role_source(slot,name):
    return f'''#@markdown ## 角色槽位 {slot}：填写后运行保存（可复制单元新增角色，改Slot为新编号）
Slot = {slot} #@param {{type:"integer"}}
Enabled = False #@param {{type:"boolean"}}
CharacterID = "{name.lower()}" #@param {{type:"string"}}
CharacterName = "{name}" #@param {{type:"string"}}
Reference1 = "" #@param {{type:"string"}}
Reference2 = "" #@param {{type:"string"}}
Purpose1 = "authoritative costume and hairstyle" #@param {{type:"string"}}
Purpose2 = "facial identity details of the same character" #@param {{type:"string"}}
View2 = "detail" #@param ["detail", "side", "front", "back", "unknown"]
IndependentView2 = False #@param {{type:"boolean"}}
Crop1 = "" #@param {{type:"string"}}
Crop2 = "" #@param {{type:"string"}}
#@markdown 裁切可留空，或填写归一化 left,top,right,bottom。脸部裁切不是独立角度。
Prompt = "Preserve the same character and the exact visible costume/hair arrangement from reference 1." #@param {{type:"string"}}
LockedFeatures = "" #@param {{type:"string"}}
AvoidFeatures = "" #@param {{type:"string"}}
#@markdown 具体锁定领口、肩带/袖子/裸肩、发型分缝/刘海/辫子/垂落方向。缺失侧面/背面细节仍由模型推断。
Seeds = "" #@param {{type:"string"}}
WidthOverride = 0 #@param {{type:"integer"}}
HeightOverride = 0 #@param {{type:"integer"}}
StepsOverride = 0 #@param {{type:"integer"}}
GuidanceOverride = -1.0 #@param {{type:"number"}}
#@markdown Seeds可填多个逗号分隔整数；尺寸/步数0沿用全局，guidance=-1沿用全局。
_slots=globals().setdefault('_NATIVE_ROLES',{{}})
if not isinstance(Slot,int) or Slot<1:raise ValueError('Slot必须为正整数')
if Enabled:
 def _crop(value):return [float(x.strip()) for x in value.split(',')] if value.strip() else None
 refs=[]
 if Reference1.strip():refs.append({{"path":Reference1.strip(),"purpose":Purpose1,"view":"unknown","independent":False,"crop":_crop(Crop1)}})
 if Reference2.strip():refs.append({{"path":Reference2.strip(),"purpose":Purpose2,"view":View2,"independent":IndependentView2,"crop":_crop(Crop2)}})
 params={{}}
 for key,value in [('width',WidthOverride),('height',HeightOverride),('steps',StepsOverride)]:
  if value:params[key]=value
 if GuidanceOverride>=0:params['guidance']=GuidanceOverride
 char={{"id":CharacterID,"name":CharacterName,"enabled":True,"references":refs,"prompt":Prompt,"locked_features":LockedFeatures,"avoid":AvoidFeatures,"parameters":params}}
 if Seeds.strip():char['seeds']=[int(x.strip()) for x in Seeds.split(',') if x.strip()]
 if Slot in _slots and _slots[Slot]['id']!=CharacterID:print('此槽位将替换原角色；如果是新增，请使用不同Slot编号。')
 _slots[Slot]=char
 print('已保存角色',CharacterID,'参考图数',len(refs))
else:
 _slots.pop(Slot,None)
 print('此槽位未启用；不会推理。')
_NATIVE_PREPARED=None
'''

ACTIONS='''#@markdown ## 6. 操作（选择后运行此单元）
Action = "Preview references" #@param ["Preview references", "Confirm references", "Generate", "Check runtime only", "Export last result"]
DownloadZIP = False #@param {type:"boolean"}
#@markdown Generate/Check runtime会占模型准备与GPU时间；默认Preview不下载模型。停止生成时使用Colab当前运行单元的停止按钮，后端会清理子进程。断开云端运行时需手动操作。
import copy,json
from IPython.display import display,Image as DisplayImage
if 'runner' not in globals():raise RuntimeError('先运行初始化单元')
if '_NATIVE_GENERAL' not in globals():raise RuntimeError('先填写并运行模型参数单元保存参数')
_cfg=copy.deepcopy(_NATIVE_GENERAL)
_cfg['characters']=list(globals().get('_NATIVE_ROLES',{}).values())
if not _cfg['characters']:
 print('请先填写并启用至少一个角色，再运行该角色单元。没有启动推理。')
else:
 _cfg=runner.resolve_config(_cfg)
 if Action=='Preview references':
  _NATIVE_PREPARED=runner.prepare_run(_cfg)
  for char in _NATIVE_PREPARED['characters']:
   print(char['id'])
   for ref in char['references']:display(DisplayImage(filename=ref['path'],width=350))
  print('先检查参考图，再选择Confirm references。')
 elif Action=='Confirm references':
  if not globals().get('_NATIVE_PREPARED'):raise RuntimeError('先预览当前参考图')
  _NATIVE_PREPARED=runner.confirm_references(_NATIVE_PREPARED)
  print('已确认这些准备好的参考图。')
 elif Action in ('Generate','Check runtime only'):
  if not globals().get('_NATIVE_PREPARED'):raise RuntimeError('先预览并确认参考图')
  _NATIVE_LAST=copy.deepcopy(_NATIVE_PREPARED)
  try:
   _NATIVE_RESULT=runner.execute_queue(_NATIVE_LAST,dry_run_only=Action=='Check runtime only')
   print(_NATIVE_RESULT)
   for item in _NATIVE_RESULT.get('outputs',[]):display(DisplayImage(filename=item['path'],width=900))
  finally:
   if Action=='Generate':_NATIVE_PREPARED=None
 elif Action=='Export last result':
  if not globals().get('_NATIVE_LAST'):raise RuntimeError('没有上次结果可导出')
  _NATIVE_ZIP=runner.export_archive(_NATIVE_LAST)
  if DownloadZIP:
   from google.colab import files
   files.download(str(_NATIVE_ZIP))
'''

def write_notebook(path,cells,native=False):
    for c in cells:
        if c['cell_type']=='code':compile(''.join(c['source']),c['metadata']['id'],'exec')
    nb={'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},
        'language_info':{'name':'python'},'colab':{'provenance':[],'name':path.name},
        'turnaround':{'interface':'Colab native #@param forms' if native else 'runtime ipywidgets','auto_inference':False}},
        'nbformat':4,'nbformat_minor':0 if native else 5}
    if path.exists():json.loads(path.read_text())
    path.write_text(json.dumps(nb,ensure_ascii=False,indent=1))
    return nb


def compact_loader(pin):
    base='https://raw.githubusercontent.com/'+pin['repository']+'/'+pin['commit']+'/'
    return '''# Run this cell to create the controls; opening a Viewer is not enough.
import importlib.util,sys,subprocess,urllib.request,hashlib,json,tempfile
from pathlib import Path
if importlib.util.find_spec('ipywidgets') is None:
 subprocess.check_call([sys.executable,'-m','pip','install','ipywidgets>=7.7,<9'])
_existing=globals().get('turnaround_form')
if _existing is not None:
 _thread=getattr(_existing,'thread',None)
 if _existing.busy or (_thread is not None and _thread.is_alive()):raise RuntimeError('Stop/wait for the current job before reinitializing')
 _existing.close()
_directory=Path(tempfile.mkdtemp(prefix='wangp-compact-form-'))
'''+'SOURCE_BASE = '+repr(base)+'\nSOURCE_FILES = '+repr(pin['files'])+'\n'+'''
for name,expected in SOURCE_FILES.items():
 with urllib.request.urlopen(SOURCE_BASE+name,timeout=30) as response:data=response.read()
 if hashlib.sha256(data).hexdigest()!=expected:raise RuntimeError('Published source checksum mismatch: '+name)
 (_directory/name).write_bytes(data)
def _load(name,path):
 spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
runner=_load('wangp_compact_runner',_directory/'wangp_turnaround.py')
widgets_ui=_load('wangp_compact_ui',_directory/'notebook_ui.py')
EXAMPLE_CONFIG=json.loads((_directory/'config.example.json').read_text())
turnaround_form=widgets_ui.TurnaroundForm(runner,EXAMPLE_CONFIG)
turnaround_form.display()
'''


def build():
    helper=(ROOT/'wangp_turnaround.py').read_text()
    native=[]
    native.append(md('''# WanGP · Colab 原生参数表单

这份Notebook使用社区常见的 `#@param`、`#@markdown` 与 `metadata.cellView="form"`。**在Colab打开时，参数单元应显示可填写字段，不依赖先运行ipywidgets。**

顺序：填写并运行模型参数 → 填写/启用/运行角色槽位 → 初始化轻量工作流 → 预览 → 确认 → 生成。

布尔参数是Colab复选框，不需手写True/False。先不要选Generate；所有角色默认未启用，默认操作仅Preview。此界面只适用于Colab；Kaggle应使用运行式交互入口。

[社区结构参考：TheLastBen](https://github.com/TheLastBen/fast-stable-diffusion/blob/main/fast_stable_diffusion_AUTOMATIC1111.ipynb)。只参考界面注释/元数据，不使用其安装、删除或推理代码。
''',native=True))
    native.append(code(GENERAL,native=True,form=True))
    native.append(code(SOURCES,native=True,form=True))
    for slot,name in [(1,'Elsa'),(2,'Anna'),(3,'Antagonist')]:native.append(code(role_source(slot,name),native=True,form=True))
    init='''#@markdown ## 5. 初始化工作流（运行一次；仅写入/导入轻量Python代码，不安装模型）
from pathlib import Path
import tempfile,importlib.util
_existing_form=globals().get('turnaround_form')
if _existing_form is not None:
 _thread=getattr(_existing_form,'thread',None)
 if _existing_form.busy or (_thread is not None and _thread.is_alive()):raise RuntimeError('先停止/等待正在运行的交互任务')
_directory=Path(tempfile.mkdtemp(prefix='wangp-native-forms-'))
_helper=_directory/'wangp_turnaround.py'
_helper.write_text(MODULE_SOURCE,encoding='utf-8')
_spec=importlib.util.spec_from_file_location('wangp_native_runner',_helper)
runner=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(runner)
print('工作流已初始化，没有模型下载或GPU推理。')
'''
    init_lines=init.splitlines(keepends=True)
    native.append(code(init_lines[0]+'MODULE_SOURCE = '+repr(helper)+'\n'+''.join(init_lines[1:]),native=True,form=True))
    native.append(code(ACTIONS,native=True,form=True))
    native.append(md('''## 重要边界

- 当前适配Krea2 Turbo Identity v2/RAW Identity v1.2，最多2张参考图；不同HF模型架构不能直接替换。
- 身份、发型、服装和严格三视图仍需人工验收，2K/更多步数不保证更准。
- Colab原生参数只在Colab显示；GitHub与Kaggle不会渲染相同的原生字段。只读查看不等于可运行界面。
- 在Colab如显示源码，可从单元菜单切换显示表单；本文件已按社区结构设置form视图和metadata.id。
- 新版本做源码结构和CPU测试，不声称已在云端浏览器完成视觉渲染验证。
''',native=True))
    write_notebook(ROOT/'WanGP_Colab_Native_Forms.ipynb',native,native=True)
    pin=json.loads((ROOT/'platform-source-pin.json').read_text())
    kaggle=[md('''# WanGP · Kaggle 运行式交互入口

**Kaggle不提供Colab的原生 #@param 输入框。刚打开未运行时看到代码是正常的，不能承诺此时就有可用Python表单。**

进入Edit/Copy & Edit并连接内核，运行下面唯一初始化代码单元，才会创建可填写的ipywidgets控件。初始化只获取固定版本、校验和已固定的本项目代码及轻量界面依赖，不下载模型、不启动推理。

如果你需要Colab打开即填写的参数字段，请用[Colab原生表单版](https://colab.research.google.com/github/AnnaofArendelle/wangp-character-turnaround-notebook/blob/main/WanGP_Colab_Native_Forms.ipynb)。

[Widgets官方机制](https://ipywidgets.readthedocs.io/en/stable/examples/Widget%20Basics.html)：控件位于运行单元的输出区，需要Python后台对象。
'''),code(compact_loader(pin)),md('''## 操作

出现控件后：新增角色 → 上传/填写参考图 → 预览 → 确认 → 开始生成 → 导出。

停止只终止本表单拥有的任务子进程，不自动关闭GPU运行时。真实Kaggle前端渲染仍需打开运行后确认；若出现文本对象或组件加载错误，请提供运行报错，而不是继续启动模型。

此入口需要Internet读取固定版本的本项目源文件；模型本身由表单选择HF/本地源。无需网络读取项目代码的嵌入式版本仍保留为[Universal交互Notebook](https://github.com/AnnaofArendelle/wangp-character-turnaround-notebook/blob/main/WanGP_Universal_Character_Turnaround.ipynb)，同样必须运行才能显示控件。
''')]
    write_notebook(ROOT/'WanGP_Kaggle_Interactive_Forms.ipynb',kaggle)
    print('Built Colab native forms',len(native),'cells; Kaggle runtime entry',len(kaggle),'cells')

if __name__=='__main__':build()
