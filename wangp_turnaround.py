"""Portable, bounded WanGP character-turnaround runner.

The default Krea2 path is based on a validated Kaggle/T4 run. Notebook
portability and new configuration logic are tested offline, not a claim that
all GPUs, model sources or visual outputs have been validated.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import threading
import time
import urllib.parse
import uuid

WANGP_REVISION = 'f1fcb1e169d86abfcefe6aeb72cd670c25090456'
UV_VERSION = '0.8.22'
_COMMAND_CONTROL = threading.local()
_ACTIVE_PROCESS_GROUPS = {}
_PROCESS_LOCK = threading.RLock()


def set_command_control(output_callback=None, cancel_event=None):
    """Bind UI progress/cancellation to this orchestration thread only."""
    _COMMAND_CONTROL.output_callback = output_callback
    _COMMAND_CONTROL.cancel_event = cancel_event


def stop_active_processes(cancel_event=None):
    """Stop only tracked child sessions, never the notebook/kernel process group."""
    import signal
    if cancel_event is not None:
        cancel_event.set()
    with _PROCESS_LOCK:
        tracked = list(_ACTIVE_PROCESS_GROUPS.items())
    stopped = []
    for pid, (process, owner_event) in tracked:
        if cancel_event is not None and owner_event is not cancel_event:
            continue
        if pid <= 1 or pid == os.getpgrp() or process.pid != pid:
            raise RuntimeError('Refusing to signal an unowned process group')
        if process.poll() is not None:
            continue
        try:
            os.killpg(pid, signal.SIGKILL)
            stopped.append(pid)
        except ProcessLookupError:
            pass
    return stopped

CATALOG = {
    'krea2_turbo_identity_v2': {
        'default_id': 'krea2_turbo_identity_edit_v2', 'architecture': 'krea2_turbo_edit',
        'steps': 8, 'guidance': 0, 'max_refs': 2, 'alignment': 16,
        'pixel_budget': 2048 * 2048,
        'transformer': {'int8': 'Krea2Turbo_quanto_bf16_int8.safetensors', 'bf16': 'Krea2Turbo_bf16.safetensors'},
        'adapter': 'krea2_identity_edit_v2.safetensors',
    },
    'krea2_raw_identity_v1_2': {
        'default_id': 'krea2_raw_edit', 'architecture': 'krea2_raw_edit',
        'steps': 20, 'guidance': 2, 'max_refs': 2, 'alignment': 16,
        'pixel_budget': 2048 * 2048,
        'transformer': {'int8': 'Krea2Raw_quanto_bf16_int8.safetensors', 'bf16': 'Krea2Raw_bf16.safetensors'},
        'adapter': 'krea2_identity_edit_v1_2.safetensors',
    },
}
LAYOUT_PROMPT = (
    'Create ONE character turnaround sheet of the SAME character in all reference images. '
    'Exactly three evenly spaced full-body views: FRONT on the left, a strict 90-degree '
    'LEFT-facing SIDE PROFILE in the middle, and a true BACK view on the right. '
    'The back view faces away without looking over the shoulder. Preserve one consistent '
    'identity, hairstyle, costume construction, accessories, colors and proportions. '
    'Use a neutral relaxed standing pose, empty hands slightly away from the torso, '
    'the same character height and baseline in each view, and generous margins around '
    'the entire head, costume hem and feet. Plain white background, soft even lighting. '
    'No additional people, scenery, lettering, borders, props or additional views.'
)


def write_json(path, data):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')


def digest_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def config_hash(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:20]


def detect_platform(requested='auto'):
    if requested not in ('auto', 'colab', 'kaggle', 'local'):
        raise ValueError('platform must be auto, colab, kaggle or local')
    if requested != 'auto':
        return requested
    if Path('/kaggle/working').is_dir():
        return 'kaggle'
    if Path('/content').is_dir():
        return 'colab'
    return 'local'


def resolve_config(config, base_dir=None):
    c = copy.deepcopy(config)
    base = Path(base_dir or c.get('base_dir') or os.getcwd()).expanduser().resolve()
    kind = detect_platform(c.get('platform', 'auto'))
    c['platform'] = kind
    c['base_dir'] = str(base)
    default_cache = '/tmp/wangp_turnaround_cache' if kind == 'kaggle' else '/content/wangp_turnaround_cache' if kind == 'colab' else str(base / 'wangp_cache')
    default_output = '/kaggle/working/turnarounds' if kind == 'kaggle' else '/content/turnarounds' if kind == 'colab' else str(base / 'turnarounds')
    for key, default in [('cache_root', default_cache), ('output_root', default_output)]:
        p = Path(c.get(key) or default).expanduser()
        c[key] = str((base / p).resolve() if not p.is_absolute() else p.resolve())
    hf = Path(c.get('hf_cache_root') or Path(c['cache_root']) / 'huggingface').expanduser()
    c['hf_cache_root'] = str((base / hf).resolve() if not hf.is_absolute() else hf.resolve())
    c.setdefault('repo_url', 'https://github.com/deepbeepmeep/WanGP.git')
    c.setdefault('repo_revision', WANGP_REVISION)
    c.setdefault('model_preset', 'krea2_turbo_identity_v2')
    if c['model_preset'] not in CATALOG:
        raise ValueError('Unsupported model architecture. This notebook currently adapts Krea2 Identity Edit only; arbitrary HF models are not interchangeable.')
    c.setdefault('model_source', {})
    c.setdefault('cache_files', {})
    c.setdefault('offline', False)
    c.setdefault('reuse_python', '')
    c.setdefault('reuse_repo', '')
    c.setdefault('total_timeout_minutes', 60)
    c.setdefault('setup_timeout_minutes', 20)
    c.setdefault('max_jobs', 12)
    c.setdefault('defaults', {})
    d = c['defaults']
    for key, value in {'width': 2560, 'height': 1440, 'steps': None, 'guidance': None, 'seed': 202612100,
                       'negative_prompt': '', 'adapter_strength': 1.0, 'append_layout_prompt': True}.items():
        d.setdefault(key, value)
    c.setdefault('runtime', {})
    r = c['runtime']
    for key, value in {'transformer_quantization': 'int8', 'text_encoder_quantization': 'int8',
                       'profile': 5, 'gpu_index': 0, 'preload_mb': 0, 'attention': 'sdpa',
                       'max_ram_gb': None, 'inputs_chunker': 'auto', 'cuda_wheels': 'cu130',
                       'allow_low_ram': False, 'allow_experimental_hardware': False}.items():
        r.setdefault(key, value)
    c.setdefault('characters', [])
    return c


def source_spec(value):
    if not isinstance(value, dict):
        raise ValueError('A source must be an HF {repo_id, filename, revision} object or a {path} object')
    s = copy.deepcopy(value)
    if 'strength' in s:
        raise ValueError('Adapter strength is set globally in defaults.adapter_strength, not in a source object')
    if s.get('sha256') and not re.fullmatch(r'[0-9a-fA-F]{64}', str(s['sha256'])):
        raise ValueError('sha256 must contain exactly 64 hexadecimal characters')
    if any(k.lower() in ('token', 'api_key', 'password') for k in s):
        raise ValueError('Do not put credentials into notebook config; use HF_TOKEN environment or notebook secrets')
    if s.get('path'):
        s['kind'] = 'local'
        return s
    repo = s.get('repo_id', '')
    name = s.get('filename', '')
    if not re.fullmatch(r'[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+', repo):
        raise ValueError('HF repo_id must be owner/repository')
    if not name or Path(name).is_absolute() or '..' in Path(name).parts or '\\' in name:
        raise ValueError('Specify a safe checkpoint filename, not just a model repository')
    s.setdefault('revision', 'main')
    s['kind'] = 'huggingface'
    return s


def model_sources(c):
    preset = CATALOG[c['model_preset']]
    q = c['runtime']['transformer_quantization']
    eq = c['runtime']['text_encoder_quantization']
    if q not in ('int8', 'bf16') or eq not in ('int8', 'bf16'):
        raise ValueError('quantization must be int8 or bf16')
    supplied = c['model_source']
    trans = supplied.get('transformer') or {'repo_id': 'DeepBeepMeep/krea-2', 'filename': preset['transformer'][q], 'revision': 'main'}
    encoder_name = 'Qwen3-VL-4B-Instruct_int8_convrot.safetensors' if eq == 'int8' else 'Qwen3-VL-4B-Instruct_bf16.safetensors'
    enc = supplied.get('encoder') or {'repo_id': 'DeepBeepMeep/Fibo2', 'filename': 'Qwen3-VL-4B-Instruct/' + encoder_name, 'revision': 'main'}
    adapters = supplied.get('adapters')
    if adapters is None:
        adapters = [{'repo_id': 'DeepBeepMeep/krea-2', 'filename': preset['adapter'], 'revision': 'main'}]
    aux = supplied.get('auxiliary')
    if aux is None:
        aux = [{'repo_id': 'DeepBeepMeep/krea-2', 'filename': 'Qwen3-VL-4B-Instruct/' + name, 'revision': 'main'}
               for name in ['config.json', 'tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja', 'preprocessor_config.json']]
        aux += [{'repo_id': 'DeepBeepMeep/Qwen_image', 'filename': name, 'revision': 'main'}
                for name in ['qwen_vae.safetensors', 'qwen_vae_config.json']]
    return {'transformer': source_spec(trans), 'encoder': source_spec(enc),
            'adapters': [source_spec(s) for s in adapters], 'auxiliary': [source_spec(s) for s in aux]}


def validate_config(c, check_files=True):
    def reject_secrets(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if str(key).lower() in ('token', 'hf_token', 'api_key', 'password'):
                    raise ValueError('Credentials must stay in environment/notebook secrets, not saved config')
                reject_secrets(item)
        elif isinstance(value, list):
            for item in value:
                reject_secrets(item)
    reject_secrets(c)
    preset = CATALOG[c['model_preset']]
    r = c['runtime']
    if r['attention'] != 'sdpa':
        raise ValueError('This portable tested recipe uses SDPA; other attention modes need a separate hardware validation')
    if r['profile'] not in (1, 2, 3, 4, 5) or not isinstance(r['gpu_index'], int) or r['gpu_index'] < 0:
        raise ValueError('Invalid memory profile or GPU index')
    if not isinstance(r['preload_mb'], (int, float)) or r['preload_mb'] < 0:
        raise ValueError('preload_mb must be nonnegative')
    if r['inputs_chunker'] not in ('auto', 'on', 'off', 'extreme'):
        raise ValueError('Invalid inputs_chunker mode')
    if r['cuda_wheels'] != 'cu130' and not c.get('reuse_python'):
        raise ValueError('Bundled install recipe is cu130; another CUDA stack requires reuse_python')
    if not 1 <= float(c['setup_timeout_minutes']) <= 120:
        raise ValueError('Setup timeout must be bounded to 1..120 minutes')
    strength = c['defaults']['adapter_strength']
    if not isinstance(strength, (int, float)) or not math.isfinite(strength) or not 0 < strength <= 2:
        raise ValueError('Global adapter_strength must be >0 and <=2')
    if not re.fullmatch(r'[0-9a-f]{40}', c['repo_revision']):
        raise ValueError('Pin WanGP to a full 40-character commit SHA')
    if not 1 <= float(c['total_timeout_minutes']) <= 240:
        raise ValueError('Set a bounded total budget between 1 and 240 minutes')
    sources = model_sources(c)
    required_aux={f'Qwen3-VL-4B-Instruct/{name}' for name in ['config.json','tokenizer.json','tokenizer_config.json','chat_template.jinja','preprocessor_config.json']} | {'qwen_vae.safetensors','qwen_vae_config.json'}
    aliases={spec.get('target') or spec.get('filename') or Path(spec['path']).name for spec in sources['auxiliary']}
    if not required_aux.issubset(aliases):
        raise ValueError('Auxiliary sources must include the complete compatible processor and VAE files before runtime setup')
    if r.get('max_ram_gb') is not None and (not isinstance(r['max_ram_gb'],(int,float)) or not math.isfinite(r['max_ram_gb']) or r['max_ram_gb']<=0):
        raise ValueError('RAM budget must be a finite positive number')
    if not sources['adapters'] and not c.get('allow_no_identity_adapter', False):
        raise ValueError('Identity Edit requires a compatible identity adapter; disabling it is experimental and must be explicit')
    warnings = []
    enabled = [x for x in c['characters'] if x.get('enabled', True)]
    if not enabled:
        raise ValueError('Enable at least one character')
    ids = set()
    jobs = 0
    for char in enabled:
        cid = char.get('id', '')
        if not re.fullmatch(r'[A-Za-z][A-Za-z0-9_-]{0,63}', cid) or cid in ids:
            raise ValueError('Each character needs a unique safe id, e.g. elsa or character_02')
        ids.add(cid)
        refs = char.get('references', [])
        if not 1 <= len(refs) <= preset['max_refs']:
            raise ValueError(f'{cid}: this architecture supports 1..{preset["max_refs"]} image references; extra images are never silently dropped')
        for i, ref in enumerate(refs):
            if not isinstance(ref, dict) or not ref.get('path'):
                raise ValueError(f'{cid}: each reference requires path and optional crop/purpose')
            p = Path(ref['path']).expanduser()
            if not p.is_absolute():
                p = Path(c['base_dir']) / p
            if check_files and not p.is_file():
                raise FileNotFoundError(f'{cid} reference {i+1} missing: {p}')
            crop = ref.get('crop')
            if crop is not None and (len(crop) != 4 or not all(isinstance(x, (int, float)) for x in crop)
                                    or not (0 <= crop[0] < crop[2] <= 1 and 0 <= crop[1] < crop[3] <= 1)):
                raise ValueError(f'{cid}: crop must be normalized [left, top, right, bottom] within 0..1')
        if set(char.get('parameters', {})) - set(c['defaults']):
            raise ValueError(f'{cid}: unknown per-character parameter; use the documented fields')
        if 'adapter_strength' in char.get('parameters', {}):
            raise ValueError(f'{cid}: adapter strength is global for one queue; change defaults.adapter_strength and prepare a new run')
        params = dict(c['defaults'], **char.get('parameters', {}))
        w, h = params['width'], params['height']
        if not isinstance(w, int) or not isinstance(h, int) or min(w, h) < 256 or w % preset['alignment'] or h % preset['alignment']:
            raise ValueError(f'{cid}: image dimensions must be integers >=256 and divisible by {preset["alignment"]}')
        if w * h > preset['pixel_budget']:
            raise ValueError(f'{cid}: {w}x{h} exceeds the tested model pixel budget; no automatic downscaling is performed')
        steps = params['steps'] if params['steps'] is not None else preset['steps']
        if not isinstance(steps, int) or not 1 <= steps <= 100:
            raise ValueError(f'{cid}: steps must be 1..100')
        if c['model_preset'].startswith('krea2_turbo') and steps != 8:
            warnings.append(f'{cid}: Turbo defaults to 8 steps; another count is experimental, not guaranteed better')
        guidance = params['guidance'] if params['guidance'] is not None else preset['guidance']
        if not isinstance(guidance, (int, float)) or not 0 <= guidance <= 20:
            raise ValueError(f'{cid}: invalid guidance')
        if c['model_preset'].startswith('krea2_turbo') and (guidance != 0 or params.get('negative_prompt')):
            warnings.append(f'{cid}: Krea2 Turbo forces guidance 0; negative prompts are not an effective exclusion mechanism')
        seeds = char.get('seeds', [params['seed']])
        if not isinstance(seeds, list) or not seeds or len(set(seeds)) != len(seeds) or any(not isinstance(s, int) or not 0 <= s < 2**63 for s in seeds):
            raise ValueError(f'{cid}: seeds must be a nonempty list of unique nonnegative integers')
        jobs += len(seeds)
        purposes = [ref.get('purpose', '') for ref in refs]
        has_declared_side = any(ref.get('view') in ('side', 'profile') and ref.get('independent') is True for ref in refs)
        if not has_declared_side:
            warnings.append(f'{cid}: no reference explicitly declared as an independent side/profile; unseen side/back details will be inferred')
        if any('crop' in p.lower() or 'detail' in p.lower() for p in purposes):
            warnings.append(f'{cid}: a detail crop can improve attention to a face but is not a new independent angle')
    if jobs > int(c['max_jobs']):
        raise ValueError(f'{jobs} jobs exceed max_jobs={c["max_jobs"]}; expand the budget deliberately')
    return {'characters': len(enabled), 'jobs': jobs, 'warnings': warnings, 'sources': sources}


def prepare_run(config, base_dir=None):
    from PIL import Image, ImageOps
    c = resolve_config(config, base_dir)
    check = validate_config(c)
    run_id = time.strftime('%Y%m%d-%H%M%S', time.gmtime()) + '-' + uuid.uuid4().hex[:8]
    run = Path(c['output_root']) / run_id
    run.mkdir(parents=True, exist_ok=False)
    refdir = run / 'references'
    refdir.mkdir()
    prepared = copy.deepcopy(c)
    prepared['run_id'] = run_id
    prepared['run_dir'] = str(run)
    provenance = []
    for char in prepared['characters']:
        if not char.get('enabled', True):
            continue
        for index, ref in enumerate(char['references'], 1):
            original = Path(ref['path']).expanduser()
            if not original.is_absolute():
                original = Path(c['base_dir']) / original
            original = original.resolve()
            with Image.open(original) as src:
                im = ImageOps.exif_transpose(src).convert('RGB')
            before = im.size
            box = None
            if ref.get('crop') is not None:
                l, t, r, b = ref['crop']
                box = [round(l * im.width), round(t * im.height), round(r * im.width), round(b * im.height)]
                if box[2] <= box[0] or box[3] <= box[1]:
                    raise ValueError('Reference crop collapses at source resolution')
                im = im.crop(box)
            maximum = int(ref.get('max_side', 1024))
            if maximum < 128 or maximum > 4096:
                raise ValueError('max_side must be 128..4096; large refs cost memory')
            im.thumbnail((maximum, maximum), Image.Resampling.LANCZOS)
            target = refdir / f'{char["id"]}-ref-{index:02d}.png'
            im.save(target)
            provenance.append({'character_id': char['id'], 'reference_number': index,
                               'purpose': ref.get('purpose', 'unspecified'), 'view': ref.get('view', 'unknown'),
                               'independent': ref.get('independent', False), 'original_path': str(original),
                               'source_sha256': digest_file(original), 'source_size': list(before),
                               'crop_xyxy': box, 'prepared_path': str(target), 'prepared_size': list(im.size),
                               'prepared_sha256': digest_file(target)})
            ref['path'] = str(target)
            ref.pop('crop', None)
    prepared['references_confirmed'] = False
    write_json(run / 'config.json', prepared)
    write_json(run / 'reference-provenance.json', provenance)
    write_json(run / 'static-preflight.json', check)
    print(f'Prepared {check["jobs"]} jobs in {run}; no GPU inference or model download started.')
    for warning in check['warnings']:
        print('WARNING:', warning)
    return prepared


def reference_confirmation_hash(c):
    provenance = json.loads((Path(c['run_dir']) / 'reference-provenance.json').read_text())
    expected = {(r['character_id'], r['reference_number']): r for r in provenance}
    current = []
    for char in c['characters']:
        if not char.get('enabled', True):
            continue
        for i, ref in enumerate(char['references'], 1):
            rec = expected.get((char['id'], i))
            if rec is None or str(Path(ref['path']).resolve()) != str(Path(rec['prepared_path']).resolve()):
                raise ValueError('Reference set changed after preparation; prepare and preview a new run')
            sha = digest_file(ref['path'])
            if sha != rec['prepared_sha256']:
                raise ValueError('Prepared reference content changed; preview is no longer valid')
            current.append({'id': char['id'], 'index': i, 'sha256': sha, 'purpose': ref.get('purpose', ''),
                            'view': ref.get('view', 'unknown'), 'independent': ref.get('independent', False)})
    return config_hash(current)


def confirm_references(c):
    """Record explicit user confirmation after the notebook displayed the references."""
    c = copy.deepcopy(c)
    c['confirmation_hash'] = reference_confirmation_hash(c)
    c['references_confirmed'] = True
    write_json(Path(c['run_dir']) / 'confirmed-config.json', c)
    return c


def make_tasks(c, model_id):
    preset = CATALOG[c['model_preset']]
    tasks = []
    for char in c['characters']:
        if not char.get('enabled', True):
            continue
        p = dict(c['defaults'], **char.get('parameters', {}))
        purpose = ' '.join(f'Image {i}: {ref.get("purpose", "appearance reference")} of the same character.' for i, ref in enumerate(char['references'], 1))
        prompt = char.get('prompt', '').strip()
        if char.get('locked_features', '').strip():
            prompt += '\nRequired appearance details: ' + char['locked_features'].strip()
        if char.get('avoid', '').strip():
            prompt += '\nDo not introduce these features: ' + char['avoid'].strip()
        if p.get('append_layout_prompt', True):
            prompt = purpose + '\n' + prompt + '\n' + LAYOUT_PROMPT
        for seed in char.get('seeds', [p['seed']]):
            filename = f'{char["id"]}-seed-{seed}-turnaround.png'
            tasks.append({'model_type': model_id, 'base_model_type': preset['architecture'],
                          'image_mode': 1, 'video_length': 1, 'video_prompt_type': 'I',
                          'image_prompt_type': '', 'image_refs': [ref['path'] for ref in char['references']],
                          'resolution': f'{p["width"]}x{p["height"]}',
                          'num_inference_steps': preset['steps'] if p['steps'] is None else p['steps'],
                          'guidance_scale': preset['guidance'] if p['guidance'] is None else p['guidance'],
                          'negative_prompt': p.get('negative_prompt', ''), 'seed': seed,
                          'denoising_strength': 1, 'masking_strength': 1, 'model_mode': 0,
                          'NAG_scale': 1, 'batch_size': 1, 'repeat_generation': 1,
                          'activated_loras': [], 'loras_multipliers': '', 'prompt_enhancer': '',
                          'remove_background_images_ref': 0, 'spatial_upsampling': '',
                          'temporal_upsampling': '', 'film_grain_intensity': 0,
                          'output_filename': filename, 'prompt': prompt})
    return tasks


def command(argv, deadline, cwd=None, env=None, log_path=None):
    """Forward progress, honor cancellation and terminate only owned child groups."""
    import signal
    callback = getattr(_COMMAND_CONTROL, 'output_callback', None)
    cancel = getattr(_COMMAND_CONTROL, 'cancel_event', None)
    if cancel is not None and cancel.is_set():
        raise InterruptedError('Operation cancelled before command start')
    if time.monotonic() >= deadline:
        raise TimeoutError('Runtime budget expired before command start')
    worker = '--worker' in sys.argv or '--setup' in sys.argv
    header = 'RUN: ' + ' '.join(map(str, argv)) + '\n'
    print(header, end='', flush=True)
    if callback:
        callback(header)
    if cancel is not None and cancel.is_set():
        raise InterruptedError('Operation cancelled before subprocess launch')
    log = Path(log_path).open('a', encoding='utf-8', buffering=1) if log_path else None
    try:
        p = subprocess.Popen(list(map(str, argv)), cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             errors='replace', bufsize=1, start_new_session=not worker)
    except BaseException:
        if log:log.close()
        raise
    if not worker:
        with _PROCESS_LOCK:
            _ACTIVE_PROCESS_GROUPS[p.pid] = (p, cancel)
    def forward():
        for line in p.stdout:
            print(line, end='', flush=True)
            if log:
                log.write(line)
            if callback:
                try:callback(line)
                except Exception:pass
    reader = threading.Thread(target=forward, daemon=True)
    reader.start()
    try:
        while True:
            if cancel is not None and cancel.is_set():
                raise InterruptedError('Operation cancelled by user')
            left = deadline - time.monotonic()
            if left <= 0:
                raise subprocess.TimeoutExpired(argv, 0)
            try:
                code = p.wait(timeout=min(0.25, left))
                break
            except subprocess.TimeoutExpired:
                continue
    except BaseException:
        try:os.killpg(os.getpgrp() if worker else p.pid, signal.SIGKILL)
        except ProcessLookupError:pass
        p.wait()
        raise
    finally:
        if not worker:
            with _PROCESS_LOCK:
                _ACTIVE_PROCESS_GROUPS.pop(p.pid, None)
        reader.join(timeout=10)
        if p.stdout is not None:p.stdout.close()
        if log:log.close()
    if cancel is not None and cancel.is_set():
        raise InterruptedError('Operation cancelled by user')
    if code:
        raise subprocess.CalledProcessError(code, argv)


def runtime_env(c):
    cache = Path(c['cache_root'])
    env = os.environ.copy()
    env.update({'HF_HOME': c['hf_cache_root'], 'HF_HUB_DISABLE_TELEMETRY': '1',
                'UV_CACHE_DIR': str(cache / 'uv-cache'), 'UV_PYTHON_INSTALL_DIR': str(cache / 'python'),
                'PIP_CACHE_DIR': str(cache / 'pip-cache'), 'TMPDIR': str(cache / 'tmp'),
                'GRADIO_TEMP_DIR': str(cache / 'gradio'), 'PYTHONUNBUFFERED': '1',
                'CUDA_VISIBLE_DEVICES': str(c['runtime']['gpu_index']), 'TOKENIZERS_PARALLELISM': 'false',
                'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2', 'GIT_TERMINAL_PROMPT': '0',
                'UV_CONCURRENT_BUILDS': '1', 'UV_CONCURRENT_INSTALLS': '2',
                'UV_CONCURRENT_DOWNLOADS': '8', 'HF_HUB_DOWNLOAD_TIMEOUT': '30'})
    if c['offline']:
        env.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    for folder in [cache, cache / 'tmp', cache / 'gradio']:
        folder.mkdir(parents=True, exist_ok=True)
    return env


def ensure_repo(c, deadline, env):
    revision = c['repo_revision']
    repo = Path(c['cache_root']) / 'repositories' / revision
    if not (repo / '.git').is_dir():
        local = c.get('reuse_repo')
        if local:
            local = str(Path(local).expanduser().resolve())
            if not (Path(local) / '.git').is_dir():
                raise ValueError('reuse_repo must point to an existing WanGP Git checkout')
        elif c['offline']:
            raise RuntimeError('Offline mode requires a cached WanGP checkout or reuse_repo')
        source = local or c['repo_url']
        parsed = urllib.parse.urlsplit(source)
        if parsed.username or parsed.password or parsed.query:
            raise ValueError('Do not embed credentials or query tokens in repository URLs')
        repo.parent.mkdir(parents=True, exist_ok=True)
        command(['git', 'clone', '--filter=blob:none', '--no-checkout', source, repo], deadline, env=env)
        command(['git', 'checkout', '--detach', revision], deadline, cwd=repo, env=env)
    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip()
    if head != revision:
        raise RuntimeError('Cached checkout does not match pinned revision; choose a fresh cache namespace')
    if not (repo / 'wgp.py').is_file():
        raise RuntimeError('The selected repository is not a compatible WanGP checkout')
    return repo


def ensure_python(c, repo, deadline, env):
    import tarfile
    import urllib.request
    import shutil
    cache = Path(c['cache_root'])
    candidate = c.get('reuse_python')
    if candidate:
        python = Path(candidate).expanduser().absolute()
    else:
        python = cache / 'environments' / (c['repo_revision'][:12] + '-' + c['runtime']['cuda_wheels']) / 'bin' / 'python'
    stamp = python.parent.parent / 'turnaround-runtime.json'
    signature = {'revision': c['repo_revision'], 'torch': '2.10.0', 'transformers': '4.54.0',
                 'cuda_wheels': c['runtime']['cuda_wheels'], 'python': '3.11'}
    compatible = False
    if python.is_file():
        probe = subprocess.run([str(python), '-c',
            'import sys,torch,transformers,gradio,huggingface_hub,torchvision,torchaudio,triton,wgpkernels; from importlib.metadata import version; '
            'assert sys.version_info[:2]==(3,11); assert torch.__version__.startswith("2.10.0"); '
            'assert torchvision.__version__.startswith("0.25.0"); assert torchaudio.__version__.startswith("2.10.0"); '
            'assert triton.__version__=="3.2.0"; assert version("wgpkernels").startswith("1.5.1"); '
            'assert transformers.__version__=="4.54.0"'], env=env, capture_output=True, timeout=30)
        compatible = probe.returncode == 0
    if compatible and (candidate or (stamp.is_file() and json.loads(stamp.read_text()) == signature)):
        print('Reusing compatible isolated Python environment:', python, flush=True)
        return python
    if candidate:
        raise RuntimeError('reuse_python failed version/import checks; no modifications made to that environment')
    if c['offline']:
        raise RuntimeError('Offline mode requires a compatible preinstalled Python environment')
    if platform.machine() not in ('x86_64', 'amd64'):
        raise RuntimeError('Cloud install recipe targets Linux x86_64; use CPU preflight only on other hosts')
    uv = cache / 'uv-x86_64-unknown-linux-gnu' / 'uv'
    if not uv.is_file():
        archive = cache / ('uv-' + UV_VERSION + '.tar.gz')
        url = f'https://github.com/astral-sh/uv/releases/download/{UV_VERSION}/uv-x86_64-unknown-linux-gnu.tar.gz'
        with urllib.request.urlopen(url, timeout=30) as response, archive.open('wb') as out:
            shutil.copyfileobj(response, out)
        with tarfile.open(archive) as bundle:
            for member in bundle.getmembers():
                target = (cache / member.name).resolve()
                if not target.is_relative_to(cache.resolve()) or member.issym() or member.islnk():
                    raise RuntimeError('Unsafe runtime archive member')
            bundle.extractall(cache, filter='data')
        uv.chmod(0o755)
    python.parent.parent.parent.mkdir(parents=True, exist_ok=True)
    command([uv, 'python', 'install', '3.11'], deadline, env=env)
    if not python.is_file():
        command([uv, 'venv', '--python', '3.11', '--seed', python.parent.parent], deadline, env=env)
    constraints = python.parent.parent / 'constraints.txt'
    constraints.write_text('torch==2.10.0\ntorchvision==0.25.0\ntorchaudio==2.10.0\n')
    command([uv, 'pip', 'install', '--python', python, 'torch==2.10.0', 'torchvision==0.25.0',
             'torchaudio==2.10.0', '--index-url', 'https://download.pytorch.org/whl/' + c['runtime']['cuda_wheels']], deadline, env=env)
    requirements = python.parent.parent / 'requirements-headless.txt'
    lines = (repo / 'requirements.txt').read_text().splitlines()
    requirements.write_text('\n'.join(line for line in lines if not line.strip().startswith(('flash-linear-attention', 'jax'))) + '\n')
    command([uv, 'pip', 'install', '--python', python, '-r', requirements, '--constraint', constraints], deadline, env=env)
    command([uv, 'pip', 'install', '--python', python, '--no-deps', 'triton==3.2.0'], deadline, env=env)
    wheels = c['runtime']['cuda_wheels']
    if wheels == 'cu130':
        command([uv, 'pip', 'install', '--python', python, '--no-deps',
                 'https://github.com/deepbeepmeep/WGPKernels/releases/download/v1.5.1/wgpkernels-1.5.1%2Bcu130-py3-none-linux_x86_64.whl'], deadline, env=env)
    else:
        raise RuntimeError('Only the validated cu130 recipe is bundled; supply a compatible reuse_python for another CUDA stack')
    write_json(stamp, signature)
    return python


def setup_runtime(c, deadline_override=None):
    c = resolve_config(c)
    validate_config(c)
    env = runtime_env(c)
    deadline = time.monotonic() + float(c['setup_timeout_minutes']) * 60
    if deadline_override is not None:
        deadline = min(deadline, deadline_override)
    if deadline <= time.monotonic():
        raise TimeoutError('No remaining budget for runtime setup')
    folder = Path(c.get('run_dir') or Path(c['cache_root']) / 'setup-jobs')
    folder.mkdir(parents=True, exist_ok=True)
    job = uuid.uuid4().hex
    configpath = folder / ('setup-' + job + '.json')
    resultpath = folder / ('runtime-ready-' + job + '.json')
    payload = copy.deepcopy(c)
    payload['setup_seconds'] = max(0.01, deadline - time.monotonic() - 2)
    payload['setup_result_path'] = str(resultpath)
    write_json(configpath, payload)
    command([sys.executable, str(Path(__file__).resolve()), '--setup', str(configpath)], deadline,
            env=env, log_path=folder / ('setup-' + job + '.log'))
    return json.loads(resultpath.read_text())


def setup_worker(c):
    env = runtime_env(c)
    deadline = time.monotonic() + float(c['setup_seconds'])
    repo = ensure_repo(c, deadline, env)
    python = ensure_python(c, repo, deadline, env)
    write_json(c['setup_result_path'], {'repo': str(repo), 'python': str(python)})


def fetch_source(spec, c):
    """Use HF's repo/revision cache or an explicitly mapped local file, never a blind basename hit."""
    from huggingface_hub import hf_hub_download
    spec = source_spec(spec)
    alias = spec.get('target') or spec.get('filename') or Path(spec['path']).name
    if Path(alias).is_absolute() or '..' in Path(alias).parts:
        raise ValueError('Asset target must be a relative path inside the managed model view')
    source_key = (spec['repo_id'] + '@' + spec['revision'] + ':' + spec['filename']) if spec['kind'] == 'huggingface' else 'local:' + str(Path(spec['path']).expanduser().absolute())
    declared = c.get('cache_files', {}).get(source_key) or c.get('cache_files', {}).get(alias)
    expected = spec.get('sha256')
    if declared:
        if isinstance(declared, dict):
            cache_expected = declared.get('sha256')
            if expected and cache_expected and expected.lower() != cache_expected.lower():
                raise ValueError('Source SHA256 and explicit cache SHA256 conflict')
            expected = expected or cache_expected
            path = Path(declared['path']).expanduser().resolve()
        else:
            path = Path(declared).expanduser().resolve()
        origin = 'explicit cache_files mapping for this source'
    elif spec['kind'] == 'local':
        path = Path(spec['path']).expanduser()
        if not path.is_absolute():
            path = Path(c['base_dir']) / path
        path = path.resolve()
        origin = 'explicit local source'
    else:
        path = Path(hf_hub_download(repo_id=spec['repo_id'], filename=spec['filename'], revision=spec['revision'],
                                   cache_dir=str(Path(c['hf_cache_root']) / 'hub'),
                                   local_files_only=c['offline'])).absolute()
        origin = 'huggingface repo/revision/file cache'
    if not path.is_file():
        raise FileNotFoundError(f'Declared asset does not exist: {path}')
    fingerprint = {'path': str(path), 'size': path.stat().st_size, 'mtime_ns': path.stat().st_mtime_ns}
    index_dir = Path(c['cache_root']) / 'asset-index'
    index_dir.mkdir(parents=True, exist_ok=True)
    key = config_hash({'spec': spec, 'file': fingerprint})
    index = index_dir / (key + '.json')
    if index.is_file():
        data = json.loads(index.read_text())
        digest = data['sha256']
    else:
        digest = digest_file(path)
        write_json(index, {'source': spec, **fingerprint, 'sha256': digest})
    if expected and digest.lower() != expected.lower():
        raise RuntimeError(f'Checkpoint SHA256 mismatch: {alias}')
    revision = spec.get('revision')
    if spec['kind'] == 'huggingface' and 'snapshots' in path.parts:
        revision = path.parts[path.parts.index('snapshots') + 1]
    return path, {'source': spec, 'resolved_revision': revision, 'origin': origin, 'alias': alias,
                  'size': fingerprint['size'], 'sha256': digest}


def link_asset(target, source, root):
    target, source, root = Path(target), Path(source), Path(root).resolve()
    if not target.parent.resolve().is_relative_to(root):
        raise RuntimeError('Asset target escapes the managed cache view')
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() or target.is_symlink():
        if not target.is_symlink() or target.resolve() != source.resolve():
            raise RuntimeError('Refusing to overwrite an existing conflicting cache asset: ' + str(target))
    else:
        target.symlink_to(source)


def assemble_model(c, repo):
    sources = model_sources(c)
    entries = []
    paths = {}
    for kind in ('transformer', 'encoder'):
        source, record = fetch_source(sources[kind], c)
        entries.append((kind, source, record))
    for kind in ('adapters', 'auxiliary'):
        for i, spec in enumerate(sources[kind]):
            source, record = fetch_source(spec, c)
            entries.append((kind + ':' + str(i), source, record))
    scope = config_hash({'assets': [{'kind': k, **r} for k, _, r in entries],
                         'architecture': CATALOG[c['model_preset']]['architecture'],
                         'preset': c['model_preset'], 'adapter_strength': c['defaults']['adapter_strength']})
    view = Path(c['cache_root']) / 'models' / scope / 'view'
    view.mkdir(parents=True, exist_ok=True)
    (view / 'loras' / 'krea2').mkdir(parents=True, exist_ok=True)
    records = []
    adapters = []
    for kind, source, record in entries:
        if kind == 'transformer':
            relative = Path('transformer') / Path(record['alias']).name
        elif kind == 'encoder':
            relative = Path('Qwen3-VL-4B-Instruct') / Path(record['alias']).name
        elif kind.startswith('adapters:'):
            relative = Path('loras/krea2') / (record['sha256'][:10] + '-' + Path(record['alias']).name)
        else:
            relative = Path(record['alias'])
        target = view / relative
        link_asset(target, source, view)
        records.append({'kind': kind, 'view_path': str(target), **record})
        if kind.startswith('adapters:'):
            adapters.append(str(target))
        else:
            paths[kind] = str(target)
    required = [view / 'Qwen3-VL-4B-Instruct' / n for n in ['config.json', 'tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja', 'preprocessor_config.json']]
    required += [view / 'qwen_vae.safetensors', view / 'qwen_vae_config.json']
    if any(not p.is_file() for p in required):
        raise RuntimeError('Auxiliary source override must include the complete compatible Krea2 processor and default Qwen VAE assets')
    preset = CATALOG[c['model_preset']]
    definition = json.loads((Path(repo) / 'defaults' / (preset['default_id'] + '.json')).read_text())
    model = definition['model']
    model.update(name='Notebook Turnaround ' + scope, architecture=preset['architecture'],
                 URLs=[paths['transformer']], text_encoder_URLs=[paths['encoder']],
                 loras=adapters, loras_multipliers=[c['defaults']['adapter_strength']] * len(adapters))
    model_id = 'notebook_turnaround_' + scope
    definition_path = Path(repo) / 'finetunes' / (model_id + '.json')
    if definition_path.exists():
        if json.loads(definition_path.read_text()) != definition:
            raise RuntimeError('Custom model ID collision; no existing definition overwritten')
    else:
        write_json(definition_path, definition)
    handler = Path(repo) / 'models/krea2/krea2_handler.py'
    text = handler.read_text()
    signature = '    def query_model_files(computeList, base_model_type, model_def=None):\n'
    marker = '        # Notebook: default image-only asset inventory; stock loader unchanged.\n'
    inventory = [{'repoId': 'DeepBeepMeep/krea-2', 'sourceFolderList': ['Qwen3-VL-4B-Instruct'],
                  'fileList': [['config.json', 'tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja', 'preprocessor_config.json']]},
                 {'repoId': 'DeepBeepMeep/Qwen_image', 'sourceFolderList': [''],
                  'fileList': [['qwen_vae.safetensors', 'qwen_vae_config.json']]}]
    if marker not in text:
        if text.count(signature) != 1:
            raise RuntimeError('Pinned Krea2 handler changed; do not apply a speculative patch')
        handler.write_text(text.replace(signature, signature + marker + '        return ' + repr(inventory) + '\n', 1))
    write_json(Path(c['run_dir']) / 'model-provenance.json', {'scope': scope, 'model_id': model_id, 'assets': records})
    return model_id, view


def resource_info():
    memory = None
    try:
        for line in Path('/proc/meminfo').read_text().splitlines():
            if line.startswith('MemTotal:'):
                memory = int(line.split()[1]) * 1024
        for name in ('/sys/fs/cgroup/memory.max', '/sys/fs/cgroup/memory/memory.limit_in_bytes'):
            p = Path(name)
            if p.is_file() and p.read_text().strip().isdigit():
                value = int(p.read_text().strip())
                if value > 0:
                    memory = min(memory or value, value)
    except OSError:
        pass
    return {'platform': platform.platform(), 'machine': platform.machine(), 'memory_limit_bytes': memory}


def worker(c):
    import torch
    run = Path(c['run_dir'])
    deadline = time.monotonic() + float(c['worker_timeout_seconds'])
    if not torch.cuda.is_available():
        raise RuntimeError('No GPU is connected. Select a GPU runtime in Colab/Kaggle; this notebook does not allocate one by API.')
    prop = torch.cuda.get_device_properties(0)
    info = resource_info()
    info.update(gpu=prop.name, vram_bytes=prop.total_memory, capability=list(torch.cuda.get_device_capability(0)), torch=torch.__version__)
    write_json(run / 'runtime-resources.json', info)
    if info['memory_limit_bytes'] and info['memory_limit_bytes'] < 16 * 2**30 and not c['runtime']['allow_low_ram']:
        raise RuntimeError('Less than 16 GiB system RAM: the 2K reference-edit path is not validated here. Use a high-RAM runtime or explicitly enable experimental low-RAM execution.')
    cap = tuple(info['capability'])
    if cap != (7, 5) and not c['runtime']['allow_experimental_hardware']:
        raise RuntimeError('Validated GPU is Tesla T4. For L4/A100/other GPUs inspect resources, then explicitly enable experimental hardware.')
    import shutil
    if not shutil.which('ffmpeg') or not shutil.which('ffprobe'):
        raise RuntimeError('WanGP offline startup requires ffmpeg and ffprobe on PATH')
    model_id, view = assemble_model(c, c['runtime_ready']['repo'])
    tasks = make_tasks(c, model_id)
    taskfile = run / 'generation_settings.json'
    write_json(taskfile, tasks)
    configdir = run / 'config'
    configdir.mkdir(exist_ok=True)
    ram = c['runtime']['max_ram_gb']
    if ram is None:
        ram = min(27, (info['memory_limit_bytes'] or 32 * 2**30) / 1e9 * 0.85)
    server = {'transformer_types': [model_id], 'transformer_quantization': c['runtime']['transformer_quantization'],
              'text_encoder_quantization': c['runtime']['text_encoder_quantization'], 'attention_mode': c['runtime']['attention'],
              'compile': 'disabled', 'profile': c['runtime']['profile'], 'image_profile': c['runtime']['profile'],
              'video_profile': c['runtime']['profile'], 'audio_profile': c['runtime']['profile'], 'clear_file_list': 5,
              'deepy_enabled': 0, 'enhancer_enabled': 0, 'preload_model_policy': [], 'checkpoints_paths': [str(view)],
              'loras_root': str(view / 'loras'), 'save_path': str(run / 'outputs'), 'image_save_path': str(run / 'outputs'),
              'image_output_codec': 'png', 'keep_models_loaded': True, 'video_preload_mode': 'default',
              'inputs_chunker': c['runtime']['inputs_chunker'], 'vae_config': 3, 'int8_kernels': 'auto',
              'kernel_precision': 'strict', 'notification_sound_enabled': 0, 'background_video_save': False,
              'ram_allocator': 'mmgp', 'vram_allocator': 'vmm_spill'}
    write_json(configdir / 'wgp_config.json', server)
    argv = [sys.executable, 'wgp.py', '--config', str(configdir), '--settings', str(run / 'settings'),
            '--loras', str(view / 'loras'), '--process', str(taskfile), '--profile', str(c['runtime']['profile']),
            '--attention', c['runtime']['attention'], '--max-ram', str(round(ram, 2)), '--perc-reserved-mem-max', '0.05',
            '--preload', str(c['runtime']['preload_mb']), '--output-dir', str(run / 'outputs'), '--offline']
    env = runtime_env(c)
    stop = threading.Event()
    def monitor():
        with (run / 'resources.jsonl').open('a', buffering=1) as f:
            while not stop.is_set():
                result = subprocess.run(['nvidia-smi', '--query-gpu=index,name,memory.used,memory.total,utilization.gpu', '--format=csv,noheader'], capture_output=True, text=True, timeout=10)
                record = {'time': time.time(), 'gpu': result.stdout.strip()}
                f.write(json.dumps(record) + '\n')
                print('RESOURCE_HEARTBEAT', json.dumps(record), flush=True)
                stop.wait(60)
    thread = threading.Thread(target=monitor, daemon=True)
    thread.start()
    try:
        command(argv + ['--dry-run'], deadline, cwd=c['runtime_ready']['repo'], env=env, log_path=run / 'worker.log')
        if c.get('dry_run_only'):
            return
        command(argv, deadline, cwd=c['runtime_ready']['repo'], env=env, log_path=run / 'worker.log')
    finally:
        stop.set()
        thread.join(timeout=12)


def validate_outputs(c, process_success):
    from PIL import Image, ImageStat
    run = Path(c['run_dir'])
    model_id = 'placeholder'
    taskpath = run / 'generation_settings.json'
    tasks = json.loads(taskpath.read_text()) if taskpath.is_file() else make_tasks(c, model_id)
    valid, errors = [], []
    for task in tasks:
        p = run / 'outputs' / task['output_filename']
        try:
            if not p.is_file():
                raise FileNotFoundError('No new image for this task')
            with Image.open(p) as image:
                image.load()
                w, h = map(int, task['resolution'].split('x'))
                if image.format != 'PNG':
                    raise ValueError('Expected a lossless PNG output')
                if image.size != (w, h):
                    raise ValueError('Output resolution differs from requested native dimensions')
                stats = ImageStat.Stat(image.convert('RGB')).stddev
                if max(stats) < 3:
                    raise ValueError('Uniform/black image is not a valid output')
            valid.append({'filename': p.name, 'path': str(p), 'size': [w, h], 'seed': task['seed'],
                          'sha256': digest_file(p), 'pixel_stddev': stats, 'visual_review': 'pending'})
        except Exception as exc:
            errors.append({'filename': p.name, 'type': type(exc).__name__, 'message': str(exc)})
    successful = process_success and not errors and len(valid) == len(tasks)
    result = {'run_id': c['run_id'], 'status': 'generated_candidates' if successful else 'partial' if valid else 'failed',
              'process_success': process_success, 'expected_count': len(tasks), 'outputs': valid, 'errors': errors,
              'visual_review': 'Not automated: verify identity, costume, hairstyle, anatomy and actual front/profile/back layout.'}
    write_json(run / 'result-manifest.json', result)
    return result


def execute_queue(c, runtime_ready=None, dry_run_only=False):
    c = copy.deepcopy(c)
    validate_config(c)
    if not c.get('references_confirmed'):
        raise RuntimeError('Preview every prepared reference first, then call confirm_references explicitly')
    if c.get('confirmation_hash') != reference_confirmation_hash(c):
        raise RuntimeError('Reference confirmation no longer matches; prepare and preview a new run')
    run = Path(c['run_dir'])
    marker = run / 'execution-started.json'
    if marker.exists():
        raise RuntimeError('This run was already executed. Prepare a NEW run before retrying; old outputs must not count as fresh results.')
    if not dry_run_only and (run / 'outputs').is_dir() and any(p.is_file() for p in (run / 'outputs').rglob('*.png')):
        raise RuntimeError('Run contains preexisting output images. Prepare a new run; old files cannot be counted as generation results.')
    if not dry_run_only:
        write_json(marker, {'run_id': c['run_id'], 'started_utc_seconds': time.time()})
    start = time.monotonic()
    deadline = start + float(c['total_timeout_minutes']) * 60
    success = False
    try:
        ready = runtime_ready or setup_runtime(c, deadline_override=deadline - 20)
        c['runtime_ready'] = ready
        c['dry_run_only'] = dry_run_only
        seconds = deadline - time.monotonic() - 20
        if seconds <= 0:
            raise TimeoutError('Setup exhausted the total run budget; generation not started')
        c['worker_timeout_seconds'] = seconds
        configpath = run / ('worker-config-' + uuid.uuid4().hex[:8] + '.json')
        write_json(configpath, c)
        env = runtime_env(c)
        command([ready['python'], str(Path(__file__).resolve()), '--worker', str(configpath)], deadline,
                env=env, log_path=run / 'session.log')
        success = True
    except BaseException as exc:
        write_json(run / 'failure.json', {'type': type(exc).__name__, 'message': str(exc), 'elapsed_seconds': time.monotonic() - start})
        raise
    finally:
        if not dry_run_only:
            result = validate_outputs(c, success)
            result['elapsed_seconds'] = round(time.monotonic() - start, 2)
            write_json(run / 'result-manifest.json', result)
    return {'status': 'dry_run_completed', 'run_dir': str(run)} if dry_run_only else result


def export_archive(c):
    import zipfile
    run = Path(c['run_dir'])
    manifest = json.loads((run / 'result-manifest.json').read_text())
    archive = run / ('turnaround-' + c['run_id'] + '.zip')
    if archive.exists():
        raise RuntimeError('Export already exists; do not overwrite an earlier delivery')
    names = [p for p in run.rglob('*') if p.is_file() and p != archive and p.suffix.lower() in ('.png', '.json', '.jsonl', '.log', '.txt')]
    with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED) as z:
        for p in names:
            z.write(p, arcname=str(p.relative_to(run)))
    with zipfile.ZipFile(archive) as z:
        if z.testzip():
            raise RuntimeError('Export ZIP integrity validation failed')
    print('Archive:', archive, 'status:', manifest['status'])
    return archive


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker', type=Path)
    parser.add_argument('--setup', type=Path)
    args = parser.parse_args()
    if args.setup:
        setup_worker(json.loads(args.setup.read_text()))
        return
    if args.worker:
        c = json.loads(args.worker.read_text())
        try:
            worker(c)
        except BaseException as exc:
            write_json(Path(c['run_dir']) / 'worker-failure.json', {'type': type(exc).__name__, 'message': str(exc)})
            raise


if __name__ == '__main__':
    main()
