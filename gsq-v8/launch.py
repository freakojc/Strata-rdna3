"""Windows GSQ V8 reference launcher; all machine-specific paths are arguments."""
import argparse
import ctypes
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TIERS = {128: (131072, 5, 64, 4096), 256: (262144, 5, 96, 7168),
         512: (524288, 3, 64, 8192)}

def free_ram_mib():
    class Status(ctypes.Structure):
        _fields_ = [('length', ctypes.c_uint32), ('load', ctypes.c_uint32)] + [
            (name, ctypes.c_uint64) for name in ('total_phys','avail_phys','total_page',
                'avail_page','total_virtual','avail_virtual','avail_ext')]
    m = Status()
    m.length = ctypes.sizeof(m)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
        raise OSError('GlobalMemoryStatusEx failed')
    return m.avail_phys // 1048576

def make_config(a):
    c = json.loads((HERE/'config.template.json').read_text(encoding='utf-8-sig'))
    variables = dict(root=ROOT, model=a.model_dir.resolve(), shared=a.shared_dir.resolve(),
                     engine=a.engine.resolve(), vision=a.vision_exe.resolve(), log=a.log.resolve())
    def expand(v):
        if isinstance(v, str):
            return v.format_map(variables) if '{' in v else v
        if isinstance(v, list):
            return [expand(x) for x in v]
        if isinstance(v, dict):
            return {k: expand(x) for k,x in v.items()}
        return v
    c = expand(c)
    ctx, workers, short, cache = TIERS[a.context]
    for flag,val in {'--max-context':ctx,'--pool-workers':workers,'--short-read':short,
                     '--conversation-cache-mib':cache,'--vram-reserve-mib':a.reserve}.items():
        c['args'][c['args'].index(flag)+1] = str(val)
    c['gpu'] = [a.gpu]
    c['port'] = a.port
    c['model_name'] = a.model_name
    if a.vision == 'off':
        c.pop('vision',None)
    elif '--vision' not in c['args']:
        c['args'].append('--vision')
    return c

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model-dir', type=Path, required=True, help='Prepared trunk40.gguf and pack/')
    p.add_argument('--shared-dir', type=Path, required=True, help='PLE, MTP runtime, optional mmproj')
    p.add_argument('--sdk', type=Path, default=os.environ.get('HIP_PATH') or os.environ.get('ROCM_PATH'))
    p.add_argument('--engine', type=Path, default=ROOT/'build-win'/'strata.exe')
    p.add_argument('--vision-exe', type=Path, default=ROOT/'build-vision'/'strata-vision.exe')
    p.add_argument('--gpu', type=int, required=True, help='Physical HIP ordinal of discrete gfx1100 GPU')
    p.add_argument('--context', type=int, choices=TIERS, default=256)
    p.add_argument('--reserve', type=int, choices=(512,1024,1536), default=1024)
    p.add_argument('--vision', choices=('on','off'), default='on')
    p.add_argument('--port', type=int, default=38081)
    p.add_argument('--model-name', default='qwen4-35b-a3b-gsq-rco')
    p.add_argument('--log', type=Path, default=ROOT/'local-logs'/'runtime.log')
    p.add_argument('--show-config', action='store_true')
    p.add_argument('--check', action='store_true', help='Validate paths only; no model load')
    a = p.parse_args()
    if a.gpu < 0 or not 1 <= a.port <= 65535:
        p.error('Invalid GPU ordinal or port')
    c = make_config(a)
    if a.show_config:
        print(json.dumps(c,indent=2))
        return 0
    if not a.sdk or not (a.sdk/'bin').is_dir():
        p.error('Set HIP_PATH or --sdk to a compatible ROCm 10.2 SDK')
    paths = [c['exe'],c['cwd'],c['tokenizer'],c['env']['STRATA_HIPBLASLT_TUNING']]
    for flag in ('--pack','--native','--native-dense-gguf','--ple-gguf','--expert-profile','--mtp','--mtp-draft-vocab'):
        paths.append(c['args'][c['args'].index(flag)+1])
    if a.vision == 'on':
        paths.extend(c['vision'][k] for k in ('exe','mmproj','model'))
    missing = [x for x in paths if not Path(x).exists()]
    if missing:
        p.error('Missing paths: '+'; '.join(missing))
    if a.check:
        print('Path/config check passed (not a GPU acceptance test).')
        return 0
    if sys.platform != 'win32':
        p.error('This reference profile targets Windows')
    with socket.socket() as s:
        s.settimeout(.5)
        if s.connect_ex(('127.0.0.1',a.port)) == 0:
            p.error('Local API port already in use')
    for name in ('strata.exe','strata-vision.exe','llama-server.exe'):
        q = subprocess.run(['tasklist','/FI','IMAGENAME eq '+name,'/NH'],
                           capture_output=True,text=True,errors='replace')
        if q.returncode or name in q.stdout.lower():
            p.error('Close other inference engines first: '+name)
    if free_ram_mib() < 10000:
        p.error('At least 10000 MiB available physical RAM required for reference profile')
    a.log.resolve().parent.mkdir(parents=True,exist_ok=True)
    env = os.environ.copy()
    for key in list(env):
        if key.startswith('STRATA_') or key in ('ROCR_VISIBLE_DEVICES','HIP_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'):
            env.pop(key)
    env.update(HIP_PATH=str(a.sdk.resolve()),ROCM_PATH=str(a.sdk.resolve()),HIP_PLATFORM='amd',
               HIP_VISIBLE_DEVICES=str(a.gpu),PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1',
               PATH=str(a.sdk.resolve()/'bin')+os.pathsep+env.get('PATH',''))
    env.update(c['env'])
    with tempfile.TemporaryDirectory(prefix='strata-gsq-v8-') as tmp:
        cfg = Path(tmp)/'config.json'
        cfg.write_text(json.dumps(c,indent=2),encoding='utf-8')
        print(f"API http://127.0.0.1:{a.port}/v1 | {a.context}K | GPU {a.gpu}",flush=True)
        return subprocess.call([sys.executable,'-u','-m','serve.server','--engine','strata',
            '--config',str(cfg),'--host','127.0.0.1','--port',str(a.port),'--offline'],cwd=ROOT,env=env)
if __name__ == '__main__':
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
