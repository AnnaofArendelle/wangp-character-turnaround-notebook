from pathlib import Path
import json
import uuid
ROOT=Path(__file__).resolve().parent

def md(text):
    cid=uuid.uuid4().hex[:8]
    return {'cell_type':'markdown','id':cid,'metadata':{'id':cid},'source':text.splitlines(keepends=True)}
def code(text,hidden=False):
    cid=uuid.uuid4().hex[:8]
    metadata={'id':cid}
    if hidden:metadata['jupyter']={'source_hidden':True}
    if '#@param' in text or '#@title' in text:
        metadata['cellView']='form'
        if '#@title' not in text:text='#@title 高级配置表单（Colab）\n'+text
    return {'cell_type':'code','id':cid,'execution_count':None,
            'metadata':metadata,'outputs':[],'source':text.splitlines(keepends=True)}

def build_advanced():
    helper=(ROOT/'wangp_turnaround.py').read_text()
    cells=[]
    cells.append(md('''# WanGP 角色三视图 · Colab / Kaggle 通用 Notebook

生成多个角色的正面／侧面／背面**候选整图**，使用 WanGP 无界面后端。默认模型源是 Hugging Face。

**重要边界**
- 已验证基础路径：Kaggle Tesla T4、WanGP 固定版本、Krea2 Turbo Identity Edit v2。这个新 Notebook 的配置、缓存和控制逻辑通过离线测试；**未额外在 Colab 或 GPU 上执行整本 Notebook**。
- 当前明确适配 **Krea2 Turbo Identity v2 / Krea2 RAW Identity v1.2**。两者最多 **2 张参考图**，更多图片会报错，绝不悄悄截断。其他架构需要新增适配，不是任意 HF 模型都能替换。
- 三视图是图像模型推断，不是三维重建。身份、服装、发型和严格视角仍需人工看图验收。
- 2K 默认指整张 `2560×1440` 图，不是每个单独视图。不会用后期放大伪装原生输出。
- 默认全部执行开关关闭；“运行全部”不会自动下载模型或启动 GPU 推理。
'''))
    cells.append(md('''## 1. 平台与资源准备

**Colab**：选择 GPU 运行时。默认 T4 路线；低于 16 GiB 系统内存会停止，避免把未验证低内存环境直接当作可用。其他 GPU / 低内存尝试需明确开启实验选项。使用高 RAM 运行时、较低输出尺寸或合适缓存；不保证所有免费 Colab 运行时都足够。

**Kaggle**：选择 GPU、开启 Internet，把参考图或兼容权重 Dataset 添加到输入。路径可用 `/kaggle/input/...`，输出自动写到 `/kaggle/working/turnarounds`，大模型与环境默认放 `/tmp`，避免工作目录容量被权重占满。

**缓存复用**：同一会话优先复用模型、HF 缓存、固定源码与隔离 Python 环境。同模型的多个角色在一个进程中顺序推理，不每角色重新加载。两张 T4 的显存不会自动合并；默认只用所选一张 GPU，避免重复模型占用 RAM。

跨会话保留缓存请自行选择可写持久目录（例如已挂载的 Drive），或通过 `CACHE_FILES` 将 Kaggle 只读 Dataset 中的兼容文件链接到可写视图。不同模型的同名文件不能随便混用；旧 ComfyUI Qwen GGUF / 7B 编码器不是本 Krea2 模型的兼容缓存。
'''))
    cells.append(code('''# 所有开关默认关闭：先配置与预览，再逐步开启。
PREPARE_INPUTS = False  #@param {type:"boolean"}
CONFIRM_REFERENCES = False  #@param {type:"boolean"}
INSTALL_RUNTIME = False  #@param {type:"boolean"}
VALIDATE_WITH_WANGP = False  #@param {type:"boolean"}
RUN_GENERATION = False  #@param {type:"boolean"}
EXPORT_RESULTS = False  #@param {type:"boolean"}
DOWNLOAD_ZIP = False  #@param {type:"boolean"}

MODEL_PRESET = "krea2_turbo_identity_v2"  #@param ["krea2_turbo_identity_v2", "krea2_raw_identity_v1_2"]
MODEL_REPO = "DeepBeepMeep/krea-2"  #@param {type:"string"}
MODEL_FILENAME = ""  #@param {type:"string"}
MODEL_REVISION = "main"  #@param {type:"string"}
# 留空文件名时按预设与量化选择默认。自定义源必须填写实际兼容 checkpoint 文件名。

TRANSFORMER_QUANTIZATION = "int8"  #@param ["int8", "bf16"]
TEXT_ENCODER_QUANTIZATION = "int8"  #@param ["int8", "bf16"]
WIDTH = 2560  #@param {type:"integer"}
HEIGHT = 1440  #@param {type:"integer"}
STEPS = 0  #@param {type:"integer"}
GUIDANCE = -1.0  #@param {type:"number"}
# STEPS=0 / GUIDANCE=-1 使用预设；Turbo 默认8/0，RAW 默认20/2。
# Turbo 实际强制 guidance=0，negative_prompt 无有效 CFG 排除作用。
SEED = 202612100  #@param {type:"integer"}
ADAPTER_STRENGTH = 1.0  #@param {type:"number"}
PROFILE = 5  #@param [1,2,3,4,5] {type:"raw"}
GPU_INDEX = 0  #@param {type:"integer"}
PRELOAD_MB = 0  #@param {type:"integer"}
TOTAL_TIMEOUT_MINUTES = 60  #@param {type:"integer"}
SETUP_TIMEOUT_MINUTES = 20  #@param {type:"integer"}
CACHE_ROOT = ""  #@param {type:"string"}
HF_CACHE_ROOT = ""  #@param {type:"string"}
OUTPUT_ROOT = ""  #@param {type:"string"}
REUSE_PYTHON = ""  #@param {type:"string"}
REUSE_REPO = ""  #@param {type:"string"}
OFFLINE = False  #@param {type:"boolean"}
ALLOW_LOW_RAM = False  #@param {type:"boolean"}
ALLOW_EXPERIMENTAL_HARDWARE = False  #@param {type:"boolean"}
'''))
    cells.append(md('''## 2. 配置角色与参考图

复制一个角色字典即可新增角色；`id` 用唯一英文 ID，`name/prompt` 可用中文。`enabled=False` 可以暂时跳过。多随机种子写入 `seeds`，每个种子生成独立候选。

参考图 `crop` 是归一化 `[左,上,右,下]`，`None` 不裁切。**预览后才确认**，尤其多人图必须隔离目标人物。`purpose` 告诉模型该图负责服装／发型、脸部细节或真实侧面；同图脸部裁切不是独立第二视角。确有独立侧面时，可另加 `view="side", independent=True`；这只是用户声明，不是机器验证。

下面示例文件在完整下载包的 `references/` 中。单独下载 Notebook 时请上传自己的图片并修改路径。示例裁切仅供编辑，不能替代看图确认。

纠正保真偏差：具体写清裸肩／袖子／领口／肩带、披风与裙身是否分离、头发分缝／刘海／编发结构／垂落方向。不要只写“粉裙”和“栗色头发”；尽量使用同一服装、同一发型的独立正侧参考。角色专名可能诱导模型回到常见造型，仍需细节约束。
'''))
    cells.append(code('''from pathlib import Path
BASE_DIR = Path.cwd()  # 修改为解压示例包/存放参考图的目录；参考图也可以使用绝对路径。

CHARACTERS = [
    {
        "id": "elsa", "name": "Elsa", "enabled": True,
        "references": [
            {"path": "references/elsa_fullbody_new.jpg", "purpose": "authoritative full-body costume and hairstyle; isolate the target if another person is visible", "crop": None},
            {"path": "references/elsa_face.jpg", "purpose": "facial identity only; do not replace image 1 hairstyle", "crop": None},
        ],
        "prompt": "Create a turnaround of the same adult animated woman. Preserve the costume construction and hair arrangement from image 1; image 2 supplies face detail only.",
        "locked_features": "A pink/magenta strapless bodice whose neckline stays below the shoulder line. Bare shoulders and upper arms, no sleeves or shoulder straps. The transparent cape is a separate sheer layer, not an opaque dress neckline on the shoulders. Match the hairstyle in image 1 exactly.",
        "avoid": "opaque fabric rising onto the shoulders, added sleeves or shoulder straps, replacing the reference hairstyle with a familiar default hairstyle",
        "parameters": {},
        # "seeds": [202612100, 202612101],
    },
    {
        "id": "anna", "name": "Anna", "enabled": True,
        "references": [
            {"path": "references/anna_fullbody.jpg", "purpose": "authoritative white-gown construction and hairstyle", "crop": None},
            {"path": "references/anna_fullbody.jpg", "purpose": "same-source face detail crop, not an independent side angle", "crop": [0.15, 0.0, 0.85, 0.43]},
        ],
        "prompt": "Create a turnaround of the same adult animated woman. Preserve the actual white gown and auburn hair arrangement in image 1, not the character's common costume or hair from other scenes.",
        "locked_features": "Keep the long auburn hair placement, parting, fringe, side-swept loose lengths and tiara arrangement from the reference. Keep the gown's actual neckline, sleeves and floral embroidery.",
        "avoid": "default twin braids, a different braid arrangement, a generic simplified white dress, new hair accessories",
        "parameters": {},
    },
    {
        "id": "antagonist", "name": "Antagonist", "enabled": True,
        "references": [
            {"path": "references/antagonist_fullbody.jpg", "purpose": "authoritative full-body costume and hairstyle", "crop": None},
            {"path": "references/antagonist_fullbody.jpg", "purpose": "same-source face and crown detail crop, not an independent side angle", "crop": [0.15, 0.0, 0.85, 0.43]},
        ],
        "prompt": "Create a turnaround of the same adult animated antagonist. Match the reference face, short black hair, crown, dark gown, crystalline shoulder structure and cape.",
        "locked_features": "Preserve the dark costume silhouette, precise visible collar construction, blue-purple crystal shards and cape shape from image 1. The crown and hair must remain identical across the views.",
        "avoid": "changing the crown, replacing crystal shards with feathers, adding unrelated accessories",
        "parameters": {},
    },
]
# 新角色可采用：
# {"id":"character_04", "enabled":True, "references":[
#     {"path":"/absolute/front.png","purpose":"authoritative front costume and hairstyle"},
#     {"path":"/absolute/side.png","purpose":"independent side profile of the same outfit and hair","view":"side","independent":True}],
#  "prompt":"...", "locked_features":"...", "avoid":"...", "parameters":{"width":1344,"height":768}, "seeds":[123]}
'''))
    cells.append(md('''### 可选：Colab 上传参考图

Kaggle 推荐通过 Add Input 挂载图片 Dataset 并填绝对路径。下面上传功能仅在 Colab 中启用；上传后把打印出的路径放入上面的角色配置，再重新运行配置／预览。
'''))
    cells.append(code('''UPLOAD_REFERENCES_IN_COLAB = False  #@param {type:"boolean"}
if UPLOAD_REFERENCES_IN_COLAB:
    import uuid
    from google.colab import files
    uploaded = files.upload()
    destination = BASE_DIR / "uploaded_references" / uuid.uuid4().hex[:8]
    destination.mkdir(parents=True, exist_ok=False)
    for name, data in uploaded.items():
        if Path(name).name != name:
            raise ValueError("Unsafe upload filename")
        target = destination / name
        target.write_bytes(data)
        print(str(target))
'''))
    cells.append(md('''## 3. 模型源、兼容镜像与缓存

`MODEL_REPO / MODEL_FILENAME / MODEL_REVISION` 控制主模型。编码器、身份 LoRA、VAE 和 processor 配置**是独立来源**，不会因主仓库改变而自动改变；需要时在 `MODEL_SOURCE_OVERRIDES` 逐项配置。

每个 HF 源填写 `repo_id, filename, revision`，可选 `sha256`。本地源填写 `path`（辅助配置还可指定正确的 `target`）。主权重、编码器、LoRA 必须与选定架构兼容；Qwen 20B 三视图 LoRA 不能套到 Krea2。

`CACHE_FILES` 是你显式指定的兼容文件映射，不会盲扫同名文件。推荐附带 SHA256，或用 `owner/repo@revision:filename` 精确键。HF 自身缓存按仓库／版本隔离，模型视图也按资产与配置隔离。

私有／受限模型使用当前环境的 `HF_TOKEN`，不要写到配置、URL或提示词。首次安装与模型下载也消耗当前云端会话时间。
'''))
    cells.append(code('''MODEL_SOURCE_OVERRIDES = {
    # "encoder": {"repo_id":"DeepBeepMeep/Fibo2", "filename":"Qwen3-VL-4B-Instruct/Qwen3-VL-4B-Instruct_int8_convrot.safetensors", "revision":"main"},
    # "adapters": [{"repo_id":"DeepBeepMeep/krea-2", "filename":"krea2_identity_edit_v2.safetensors", "revision":"main"}],
    # "auxiliary": [...],  # 高级完整镜像：必须包含兼容processor五文件和默认Qwen VAE两文件。
}
CACHE_FILES = {
    # "Krea2Turbo_quanto_bf16_int8.safetensors": {"path":"/kaggle/input/your-compatible-cache/Krea2Turbo_quanto_bf16_int8.safetensors", "sha256":"64位sha256"},
    # "Qwen3-VL-4B-Instruct/Qwen3-VL-4B-Instruct_int8_convrot.safetensors": "/absolute/cached/encoder.safetensors",
}
# 如果同一会话中这些旧目录仍存在，可显式复用（新VM不保证保留/tmp）：
# REUSE_PYTHON = "/tmp/wangp-turnarounds-2k-formal/venv/bin/python"
# REUSE_REPO = "/tmp/wangp-turnarounds-2k-formal/WanGP"
# 可选持久HF缓存：HF_CACHE_ROOT = "/content/drive/MyDrive/wangp_hf_cache"
# CACHE_ROOT默认保留本地/tmp或/content，用于venv和可写模型视图。Drive/FUSE可能不支持环境软链接，直接读大权重也可能很慢。
# 本Notebook不会自动挂载Drive或获取账号授权。
'''))
    cells.append(md('''## 4. 载入内嵌运行器（无需外部 helper 文件）

此单元格只写入一个小的 Python helper 并导入，不安装 ML 库、不下载模型、不推理。展开后可审查源码。完整包另外提供相同源码和离线测试。
'''))
    bootstrap='''import importlib.util, tempfile, sys
_HELPER_DIR = Path(tempfile.mkdtemp(prefix="wangp-turnaround-notebook-"))
_HELPER_FILE = _HELPER_DIR / "wangp_turnaround.py"
_HELPER_FILE.write_text(MODULE_SOURCE, encoding="utf-8")
_spec = importlib.util.spec_from_file_location("wangp_turnaround_notebook", _HELPER_FILE)
runner = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(runner)
print("Embedded runner loaded; no GPU work started.")
'''
    cells.append(code('MODULE_SOURCE = '+repr(helper)+'\n'+bootstrap,hidden=True))
    cells.append(code('''import copy
from IPython.display import display, Image as DisplayImage, Markdown
_preset = runner.CATALOG[MODEL_PRESET]
_source = copy.deepcopy(MODEL_SOURCE_OVERRIDES)
_source["transformer"] = {"repo_id":MODEL_REPO, "filename":MODEL_FILENAME or _preset["transformer"][TRANSFORMER_QUANTIZATION], "revision":MODEL_REVISION}
CONFIG = {
    "platform":"auto", "base_dir":str(BASE_DIR), "cache_root":CACHE_ROOT, "hf_cache_root":HF_CACHE_ROOT, "output_root":OUTPUT_ROOT,
    "repo_revision":runner.WANGP_REVISION, "model_preset":MODEL_PRESET, "model_source":_source,
    "cache_files":CACHE_FILES, "offline":OFFLINE, "reuse_python":REUSE_PYTHON, "reuse_repo":REUSE_REPO,
    "total_timeout_minutes":TOTAL_TIMEOUT_MINUTES, "setup_timeout_minutes":SETUP_TIMEOUT_MINUTES, "max_jobs":12,
    "runtime":{"transformer_quantization":TRANSFORMER_QUANTIZATION, "text_encoder_quantization":TEXT_ENCODER_QUANTIZATION,
               "profile":PROFILE, "gpu_index":GPU_INDEX, "preload_mb":PRELOAD_MB, "attention":"sdpa", "inputs_chunker":"auto",
               "allow_low_ram":ALLOW_LOW_RAM, "allow_experimental_hardware":ALLOW_EXPERIMENTAL_HARDWARE},
    "defaults":{"width":WIDTH,"height":HEIGHT,"steps":None if STEPS==0 else STEPS,
                "guidance":None if GUIDANCE<0 else GUIDANCE,"seed":SEED,"negative_prompt":"",
                "adapter_strength":ADAPTER_STRENGTH,"append_layout_prompt":True},
    "characters":copy.deepcopy(CHARACTERS),
}
LOAD_JSON_CONFIG = False  #@param {type:"boolean"}
JSON_CONFIG_PATH = "config.example.json"  #@param {type:"string"}
if LOAD_JSON_CONFIG:
    import json
    _config_path = Path(JSON_CONFIG_PATH).expanduser()
    if not _config_path.is_absolute():
        _config_path = BASE_DIR / _config_path
    CONFIG = json.loads(_config_path.read_text())
CONFIG = runner.resolve_config(CONFIG, BASE_DIR)
PREPARED = None
RUNTIME_READY = None
print("Platform:", CONFIG["platform"], "cache:",CONFIG["cache_root"], "output:",CONFIG["output_root"])
print("Model preset:",CONFIG["model_preset"],"main checkpoint:",runner.model_sources(CONFIG)["transformer"])
print("Preparation, installation and generation remain gated by their separate switches.")
'''))
    cells.append(md('''## 5. 纯 CPU 预检、裁切与参考图预览

开启 `PREPARE_INPUTS` 并运行本单元格。它检查文件、尺寸、参数、参考数量，创建唯一运行目录并记录原图／裁切图哈希。**不会加载 PyTorch、下载模型或启动 GPU 推理。**

认真检查每张预览：是否同一人物、同一服装和发型，是否裁掉了脸、头发、手臂或披风，是否混入旁人。参考冲突时不要直接继续。
'''))
    cells.append(code('''if PREPARE_INPUTS:
    PREPARED = runner.prepare_run(CONFIG, BASE_DIR)
    for character in PREPARED["characters"]:
        if not character.get("enabled",True):
            continue
        display(Markdown("### "+character.get("name",character["id"])))
        for index, reference in enumerate(character["references"],1):
            print("Image",index,reference.get("purpose","unspecified"),reference["path"])
            display(DisplayImage(filename=reference["path"],width=320))
else:
    print("Set PREPARE_INPUTS=True after configuring your references; no files prepared.")
'''))
    cells.append(md('''## 6. 明确确认参考图

只有看过上面的预览后再开启 `CONFIRM_REFERENCES`。确认绑定到实际准备好的文件哈希；如果图片被替换或顺序改变，需要重新准备／预览。这个确认不是自动视觉识别，也不证明服装或视角已正确。
'''))
    cells.append(code('''if CONFIRM_REFERENCES:
    if PREPARED is None:
        raise RuntimeError("Run the preparation/preview cell first")
    PREPARED = runner.confirm_references(PREPARED)
    print("Reference confirmation recorded for this exact prepared input set.")
else:
    print("References not confirmed; inference remains blocked.")
'''))
    cells.append(md('''## 7. 可选预装／复用运行环境

默认关闭。开启后安装或复用固定 WanGP 源码、Python 3.11 隔离环境及验证栈；不下载生成模型、不执行生成，但安装会占当前会话时间。主模型在生成／WanGP预检时按显式来源准备。

如果跳过这一单元格，生成单元格会在总时限内自动完成必要安装。若你单独预装，安装使用独立 `SETUP_TIMEOUT_MINUTES`；之后生成时限从生成单元格启动时计算。临时目录不保证跨新VM持久。
'''))
    cells.append(code('''if INSTALL_RUNTIME:
    if PREPARED is None:
        raise RuntimeError("Prepare references first")
    RUNTIME_READY = runner.setup_runtime(PREPARED)
    print("Runtime ready:",RUNTIME_READY)
else:
    print("No install started. Existing cache/runtime will be reused when possible during execution.")
'''))
    cells.append(md('''## 8. 可选 WanGP 运行时预检

与纯 CPU 静态预检不同：这个阶段会初始化 GPU、准备权重并调用 `wgp.py --dry-run`，**会占 GPU 会话时间**。它验证队列，不保证模型 tensor 兼容、VRAM 足够或成图正确。需要时开启，默认跳过，避免为测试而额外烧额度。
'''))
    cells.append(code('''if VALIDATE_WITH_WANGP:
    if PREPARED is None:
        raise RuntimeError("Prepare and confirm references first")
    _dry_result = runner.execute_queue(PREPARED,RUNTIME_READY,dry_run_only=True)
    print(_dry_result)
else:
    print("WanGP runtime preflight skipped.")
'''))
    cells.append(md('''## 9. 执行多角色三视图推理

开启 `RUN_GENERATION`。模型在同一进程中顺序处理角色与种子，实时输出加载／编码／采样和GPU心跳。总时限包括本阶段需要的安装、模型下载与推理；超时终止整个进程组，父进程保留已经保存的结果与失败记录。

首次先关闭其他角色，使用 `1344×768` 测试；符合预期再切换原生2K。双参考2K计算量明显高于单参考低分辨率，不能按像素线性估算耗时。不自动降尺寸、重试或多GPU并行。

重试必须重新运行准备单元格创建新run，避免把旧PNG误判为新成功。
'''))
    cells.append(code('''RESULT = None
if RUN_GENERATION:
    if PREPARED is None:
        raise RuntimeError("Prepare and confirm references first")
    try:
        RESULT = runner.execute_queue(PREPARED,RUNTIME_READY)
        print(RESULT["status"],"outputs:",len(RESULT["outputs"]),"expected:",RESULT["expected_count"])
    except Exception as exc:
        print("Generation stopped:",type(exc).__name__,str(exc))
        print("Check failure.json, session.log and result-manifest.json in",PREPARED["run_dir"])
        raise
else:
    print("RUN_GENERATION=False: no GPU inference started.")
'''))
    cells.append(md('''## 10. 输出校验与人工视觉验收

文件检查只确认：本轮新文件、能解码、原生尺寸、非黑图／近均匀图及SHA256。状态 `generated_candidates` **不是人物／三视图视觉验收**。

逐张检查：
- 裙身是否无意升到肩膀／增加肩带或袖子？透明披风是否被画成不透明裙身？
- 头发分缝、刘海、编发、垂落方向、皇冠与参考一致吗？
- 是否真的正／严格侧／背三视图，背面有没有回头？
- 衣服构造、花纹、颜色、比例、手脚是否一致；全身是否被裁切？

失败时先检查冲突参考与具体特征描述，再比较模型／种子。Turbo并非越多步越准；RAW可试但更慢且当前Notebook未另做RAW GPU验证。禁止自动把像素检查当成质量打分。
'''))
    cells.append(code('''if PREPARED is not None:
    import json
    _manifest_path = Path(PREPARED["run_dir"]) / "result-manifest.json"
    if _manifest_path.exists():
        RESULT = json.loads(_manifest_path.read_text())
        print("File-validation status:",RESULT["status"])
        print("Errors:",RESULT["errors"])
        for item in RESULT["outputs"]:
            print(item["filename"],item["size"],item["sha256"])
            display(DisplayImage(filename=item["path"],width=960))
    else:
        print("No generation manifest yet.")
else:
    print("No prepared run.")
'''))
    cells.append(md('''## 11. 可选人工定位分视图

默认关闭。只有实际检查了成图布局后才能给出裁切框。`VIEW_BOXES` 为每个输出文件的归一化 `[left,top,right,bottom]`，不要盲目按三等份裁切。分视图保持原始像素，不放大伪称每个视图2K。
'''))
    cells.append(code('''EXPORT_VERIFIED_VIEW_CROPS = False  #@param {type:"boolean"}
VIEW_BOXES = {
    # "elsa-seed-202612100-turnaround.png": {
    #     "front": [0.0,0.0,0.333,1.0], "side": [0.333,0.0,0.667,1.0], "back": [0.667,0.0,1.0,1.0]
    # }  # 这里只是格式示例，必须按实际图像调整。
}
if EXPORT_VERIFIED_VIEW_CROPS:
    from PIL import Image
    if PREPARED is None or RESULT is None:
        raise RuntimeError("Generate and visually review outputs first")
    _out = Path(PREPARED["run_dir"])/"verified-view-crops"
    _out.mkdir(exist_ok=True)
    for item in RESULT["outputs"]:
        for label, box in VIEW_BOXES.get(item["filename"],{}).items():
            if label not in ("front","side","back") or len(box)!=4 or not (0<=box[0]<box[2]<=1 and 0<=box[1]<box[3]<=1):
                raise ValueError("Invalid reviewed view box")
            with Image.open(item["path"]) as im:
                bounds=(round(box[0]*im.width),round(box[1]*im.height),round(box[2]*im.width),round(box[3]*im.height))
                target=_out/(Path(item["filename"]).stem+"-"+label+".png")
                if target.exists():
                    raise RuntimeError("View crop already exists; choose a new run for changed crops")
                im.crop(bounds).save(target)
                print(target)
'''))
    cells.append(md('''## 12. 导出与下载

ZIP包含已保存图片、参考裁切、参数、模型／参考来源、校验清单与日志，不包含模型权重或账号密钥。部分失败也可以导出，状态明确标记partial/failed；不能把它当完整成功。

Colab可选择下载ZIP；Kaggle在输出目录中下载文件。用于H3时将角色表明确指定为对应人物的外观参考，而不是场景首帧。每角色一个sheet通常先占一个参考槽；若拆图，先验证边界和视图。
'''))
    cells.append(code('''ARCHIVE = None
if EXPORT_RESULTS:
    if PREPARED is None:
        raise RuntimeError("No prepared run to export")
    ARCHIVE = runner.export_archive(PREPARED)
    print("Saved:",ARCHIVE)
    if DOWNLOAD_ZIP and CONFIG["platform"]=="colab":
        from google.colab import files
        files.download(str(ARCHIVE))
else:
    print("Export not requested.")
'''))
    nb={'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},
        'language_info':{'name':'python','version':'3.11'},'colab':{'name':'WanGP_Advanced_Config.ipynb','provenance':[]},
        'turnaround':{'backend':'WanGP','default_source':'Hugging Face','gpu_execution_verified':'Underlying Kaggle/T4 recipe only; notebook changes tested offline'}},'nbformat':4,'nbformat_minor':5}
    for cell in cells:
        if cell['cell_type']=='code':compile(''.join(cell['source']),cell['id'],'exec')
    target=ROOT/'WanGP_Advanced_Config.ipynb'
    if target.exists():
        old=json.loads(target.read_text())
        print('Rebuilding existing generated notebook; previous cells',len(old['cells']))
    target.write_text(json.dumps(nb,ensure_ascii=False,indent=1))
    print('Built',target,'cells',len(cells),'bytes',target.stat().st_size)
    return target



def build():
    build_advanced()
    helper=(ROOT/'wangp_turnaround.py').read_text()
    ui=(ROOT/'notebook_ui.py').read_text()
    example=json.loads((ROOT/'config.example.json').read_text())
    cells=[md("""# WanGP 三视图 · 嵌入式运行控件（需要初始化）

**此版本不是打开即填写的Colab原生参数表单。** 控件需要运行下面两个初始化单元后才创建。

如果你希望Colab刚打开就有参数输入框，请使用[Colab原生表单版](https://colab.research.google.com/github/AnnaofArendelle/wangp-character-turnaround-notebook/blob/main/WanGP_Colab_Native_Forms.ipynb)。Kaggle请用[简短运行式入口](https://www.kaggle.com/code/kexinan2/wangp-universal-character-turnaround)，同样需要先运行初始化。

创建控件后无需修改True/False或角色代码字典，可以在输入框/下拉框填写，再用按钮操作。

流程：**新增角色 → 上传/填写参考图 → 预览 → 确认 → 开始生成 → 导出/下载**。

- 初始化只载入界面，必要时安装轻量 ipywidgets；不会下载模型或启动推理。
- 默认Krea2 Turbo Identity v2（8步）/可选RAW Identity v1.2（20步），每角色最多2张参考图；不同HF权重必须兼容架构。
- 2K指整张2560×1440三视图候选，发型、服装和正/侧/背仍需人工验收。
- GitHub/Kaggle发布副本不包含用户参考图或运行结果。
"""),md("""## 1. 初始化表单依赖（运行一次）

Colab可使用原生#@param表单，但Kaggle不会自动把它渲染成同样的表单。本版用ipywidgets提供共同的交互界面。

若下方显示原始Widget文字而不是控件，先重启/刷新Notebook前端并重新运行初始化单元；Kaggle需进入编辑模式并连接内核，不能在只读Viewer中操作。此处只安装/导入界面依赖，不安装模型。
"""),code("""#@title 初始化表单依赖（不加载模型）
import importlib.util, sys, subprocess
from pathlib import Path
if importlib.util.find_spec('ipywidgets') is None:
    subprocess.check_call([sys.executable,'-m','pip','install','ipywidgets>=7.7,<9'])
import ipywidgets as widgets
if Path('/content').is_dir() and not Path('/kaggle/working').is_dir():
    try:
        from google.colab import output
        output.enable_custom_widget_manager()
    except ImportError:
        pass
    except Exception as exc:
        print('Colab组件管理器初始化提示：',str(exc))
print('表单依赖已就绪。接下来运行显示表单单元格。')
"""),md("""## 2. 显示表单（运行一次）

所有模型/参考/提示词/参数通过界面填写。可以点击“载入示例角色”，但图片必须自行上传或填写路径。Kaggle可填已挂载Dataset路径，Colab可直接上传。

“开始生成”只有在预览并确认后才启用。字段改变会使确认失效。运行时锁定编辑，仅保留停止按钮；再次生成需要重新预览一个新run。运行中禁止重跑初始化；空闲时重建表单会重置输入，建议先保存配置。
""")]
    bootstrap="""from pathlib import Path
import tempfile, importlib.util
_existing_form=globals().get('turnaround_form')
if _existing_form is not None:
    _thread=getattr(_existing_form,'thread',None)
    if getattr(_existing_form,'busy',False) or (_thread is not None and _thread.is_alive()):
        raise RuntimeError('请先停止或等待当前任务完成；运行时不能重新初始化表单')
    if hasattr(_existing_form,'close'):_existing_form.close()
    else:_existing_form.widget.close()
_HELPER_DIR=Path(tempfile.mkdtemp(prefix='wangp-form-notebook-'))
_HELPER_FILE=_HELPER_DIR/'wangp_turnaround.py'
_HELPER_FILE.write_text(MODULE_SOURCE,encoding='utf-8')
_UI_FILE=_HELPER_DIR/'notebook_ui.py'
_UI_FILE.write_text(UI_SOURCE,encoding='utf-8')
def _load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
runner=_load('wangp_turnaround_notebook',_HELPER_FILE)
widgets_ui=_load('wangp_turnaround_form',_UI_FILE)
turnaround_form=widgets_ui.TurnaroundForm(runner,EXAMPLE_CONFIG)
turnaround_form.display()
"""
    cells.append(code('#@title 显示可填写表单（不启动推理）\nMODULE_SOURCE = '+repr(helper)+'\nUI_SOURCE = '+repr(ui)+'\nEXAMPLE_CONFIG = '+repr(example)+'\n'+bootstrap,hidden=True))
    cells.append(md("""## 表单使用说明

1. 选择Turbo或RAW模型，默认HF主源；自定义镜像填repo/file/revision。编码器与身份适配器来源在高级选项中分别配置。
2. 每个角色填写唯一ID、名称、提示词、服装/发型锁定和不要新增的细节；点击新增/删除角色管理队列。
3. 每角色1–2张参考图。上传或填绝对/相对路径，选择用途；独立侧面需要明确标注，脸部裁切不是新角度。可用裁切控件隔离多人图中的目标。
4. 点击预览，认真检查人物、发型、衣服和裁切。确认后才能启动。
5. 运行时检查也会准备模型并占GPU时间，非必须。开始生成会在固定WanGP后端中顺序处理角色，复用模型与缓存；不会自建网页服务器。
6. 日志和GPU进度显示在界面，超时或停止保留已经保存的文件/错误说明。完成后仍需看图验收，不把像素检查当作质量评分。
7. 导出保存ZIP。Colab下载按钮发起浏览器下载；Kaggle请通过输出面板下载。

**停止按钮只停止本表单的推理子进程，不会自动断开GPU运行时。** 不用时请手动断开Colab/Kaggle运行时，避免继续占用资源。

默认先试一个角色1344×768；2K双参考负载更高。低RAM/非T4需明确实验选项。表单不会保证模型准确还原服装或严格几何三视图。
"""))
    cells.append(md("""## 高级配置与验证边界

[高级配置Notebook（Colab原生表单/JSON）](https://github.com/AnnaofArendelle/wangp-character-turnaround-notebook/blob/main/WanGP_Advanced_Config.ipynb)保留更多来源/角色参数和可选人工分视图裁切；主Notebook使用上面的跨平台表单。

界面状态、配置、上传格式、取消/时限和默认初始化安全性可以离线测试；真实Colab/Kaggle前端交互与新版本GPU推理尚未端到端验证。基础Kaggle/T4/WanGP路径此前已跑通，但生成图的细节仍需要人工验收。

完整包包含Notebook、源码、测试、示例配置和参考图；远端发布只包含代码/配置，不带用户图片。HF_TOKEN请使用环境或平台Secrets，不要填写到JSON、提示词或保存的表单字段。
"""))
    nb={'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},
        'language_info':{'name':'python'},'colab':{'name':'WanGP_Universal_Character_Turnaround.ipynb','provenance':[]},
        'turnaround':{'interface':'ipywidgets form','backend':'WanGP','default_source':'Hugging Face','auto_inference':False}},'nbformat':4,'nbformat_minor':5}
    for cell in cells:
        if cell['cell_type']=='code':compile(''.join(cell['source']),cell['id'],'exec')
    target=ROOT/'WanGP_Universal_Character_Turnaround.ipynb'
    if target.exists():json.loads(target.read_text())
    target.write_text(json.dumps(nb,ensure_ascii=False,indent=1))
    print('Built widget-first Notebook:',target,'cells',len(cells),'bytes',target.stat().st_size)
    return target

if __name__=='__main__':build()
