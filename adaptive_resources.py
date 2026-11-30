"""Conservative, dependency-free VRAM planning for *local* N.E.K.O model workers.

Only user-verified models are eligible. No download, Windows global dependency,
LLM notifications or recording occurs in this module. Measurements use
NVIDIA's own `nvidia-smi`; a missing/failed probe is explicitly unknown.

A CPU decision means unload the CUDA worker and RELOAD weights on the CPU;
never attempt to swap CUDA allocations directly into system RAM.
"""
from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import time
from pathlib import Path

TIERS = ('low', 'medium', 'high', 'ultra')
DOMAINS = ('video', 'singing', 'stem')
DEFAULT_RESERVE_MIB = 2048


def free_system_ram_mib():
    """Best-effort actual available RAM, not total installed RAM.

    Windows GlobalMemoryStatusEx is read-only. If unavailable, *do not*
    guess that a GPU+RAM split is safe. Never count swap/pagefile as RAM.

    A-6：这只是「物理内存」视图，用来决定 GPU+RAM 权重分层是否可行；
    **不要**用它判断「还能不能再加载一个模型」——那种情况要看提交内存
    余量，用 :func:`can_load_more` / ``analysis_bridge.commit_headroom_mib``。
    """
    try:
        if os.name == 'nt':
            return int(_memory_status()['ullAvailPhys'] // 1048576)
        # POSIX only for local tests/developer preview, not Windows behavior.
        if Path('/proc/meminfo').is_file():
            for line in Path('/proc/meminfo').read_text('ascii').splitlines():
                if line.startswith('MemAvailable:'):
                    return int(line.split()[1])//1024
    except (OSError,ValueError,AttributeError,TypeError):
        pass
    return None


_MEMORY_STATUS_STRUCT = None


def _memory_status() -> dict:
    """Read GlobalMemoryStatusEx once per call; shared by RAM and commit probes."""
    global _MEMORY_STATUS_STRUCT
    if os.name != 'nt':
        raise OSError('GlobalMemoryStatusEx is Windows-only')
    if _MEMORY_STATUS_STRUCT is None:
        from ctypes import wintypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ('dwLength', wintypes.DWORD), ('dwMemoryLoad', wintypes.DWORD),
                ('ullTotalPhys', ctypes.c_ulonglong), ('ullAvailPhys', ctypes.c_ulonglong),
                ('ullTotalPageFile', ctypes.c_ulonglong), ('ullAvailPageFile', ctypes.c_ulonglong),
                ('ullTotalVirtual', ctypes.c_ulonglong), ('ullAvailVirtual', ctypes.c_ulonglong),
                ('ullAvailExtendedVirtual', ctypes.c_ulonglong)]
        _MEMORY_STATUS_STRUCT = MEMORYSTATUSEX
    info = _MEMORY_STATUS_STRUCT()
    info.dwLength = ctypes.sizeof(info)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(info)):
        raise OSError('GlobalMemoryStatusEx failed')
    return {name: int(getattr(info, name)) for name, _ in info._fields_}


def gpu_memory(timeout=2.0, runner=None, executable=None):
    """Return GPU 0's free memory, never guess on unavailable systems.

    `nvidia-smi --query-gpu=...` reports global free VRAM, *not* VRAM held by
    just this plugin. This is sufficient for a conservative resource guard,
    but not for attributing GPU load to a particular app/game.
    """
    clock = time.time()
    name = executable if executable is not None else shutil.which('nvidia-smi')
    if not name:
        return {'available': False, 'free_mib': None, 'total_mib': None,
                'reason': 'nvidia-smi_not_found', 'updated_at': clock}
    try:
        proc = (runner or subprocess.run)(
            [name, '--query-gpu=memory.free,memory.total', '--format=csv,noheader,nounits', '-i', '0'],
            capture_output=True, text=True, timeout=max(.5, min(4., float(timeout))),
            check=False)
        if proc.returncode != 0:
            raise ValueError('nvidia-smi_unavailable')
        first = proc.stdout.splitlines()[0].strip().split(',')
        free, total = (int(first[0].strip()), int(first[1].strip()))
        if free < 0 or total < 256 or free > total or total > 1048576:
            raise ValueError('invalid_GPU_memory')
        return {'available': True, 'free_mib': free, 'total_mib': total,
                'reason': 'nvidia_smi_gpu0', 'updated_at': clock}
    except (OSError, subprocess.TimeoutExpired, ValueError, IndexError, TypeError):
        return {'available': False, 'free_mib': None, 'total_mib': None,
                'reason': 'nvidia-smi_probe_failed', 'updated_at': clock}


def select_model(*, preferred_tier, preferred_device, installed, requirements,
                 free_mib=None, reserve_mib=DEFAULT_RESERVE_MIB,
                 released_vram_mib=0, allow_cpu=False, enabled=True,
                 allow_hybrid=False, hybrid_tiers=(), free_ram_mib=None):
    """Pick <= preferred tier, never a missing model or silent CPU fallback.

    `released_vram_mib` is an *estimate* of this plugin's resident checkpoints
    which will be terminated BEFORE loading the replacement. This is explicitly
    not a guaranteed available amount; real model preflight is still required.
    """
    if preferred_tier not in TIERS or preferred_device not in ('cuda', 'cpu'):
        raise ValueError('invalid preferred tier/device')
    if not isinstance(installed, dict) or not isinstance(requirements, dict):
        raise ValueError('invalid model inventory')
    reserve = max(512, min(8192, int(reserve_mib)))
    if not installed.get(preferred_tier, False):
        return {'state': 'model_missing', 'quality': None, 'device': None,
                'reason': 'selected_model_not_verified', 'requires_cpu_consent': False}
    if preferred_device == 'cpu':
        return {'state': 'ready', 'quality': preferred_tier, 'device': 'cpu',
                'reason': 'user_selected_ram_cpu', 'requires_cpu_consent': False}
    if not enabled or free_mib is None:
        return {'state': 'ready', 'quality': preferred_tier, 'device': 'cuda',
                'reason': 'gpu_unmeasured' if free_mib is None else 'automatic_disabled',
                'requires_cpu_consent': False}
    available = max(0, int(free_mib) + max(0, int(released_vram_mib)) - reserve)
    # Never upgrade above the user's preferred tier, never download implicitly.
    i = TIERS.index(preferred_tier)
    for tier in reversed(TIERS[:i+1]):
        if installed.get(tier, False) and int(requirements.get(tier, 10**12)) <= available:
            return {'state': 'ready', 'quality': tier, 'device': 'cuda',
                    'reason': ('gpu_budget_ok' if tier == preferred_tier else 'vram_pressure_downshift'),
                    'requires_cpu_consent': False}
    # Experimental Qwen/Accelerate weight offload: preserve CUDA for the
    # GPU-resident layers while keeping SOME weights in RAM. It is NOT
    # Windows WDDM shared-GPU allocation and is never available to ONNX/CT2.
    # Requires real RAM measurement and a GPU budget for activations/kernels.
    if (allow_hybrid and preferred_tier in hybrid_tiers and
            isinstance(free_ram_mib,int) and free_ram_mib >= 6144 and
            available >= 1536):
        gpu_budget=min(available, int(requirements[preferred_tier])-512)
        cpu_budget=min(32768,free_ram_mib-2048)
        return {'state':'ready','quality':preferred_tier,'device':'cuda',
                'placement':'gpu_ram_weights', 'gpu_budget_mib':gpu_budget,
                'cpu_budget_mib':cpu_budget,
                'reason':'experimental_qwen_gpu_ram_weight_offload',
                'requires_cpu_consent':False}
    if allow_cpu:
        return {'state': 'ready', 'quality': preferred_tier, 'device': 'cpu',
                'reason': 'vram_pressure_user_approved_cpu', 'requires_cpu_consent': False}
    return {'state': 'insufficient_vram', 'quality': None, 'device': None,
            'reason': 'no_verified_tier_fits_gpu', 'requires_cpu_consent': True}


class PressureTracker:
    """Two low-VRAM samples to avoid one-frame churn; stable-recovery delay.

    Pressure only triggers *decisions* at safe clip boundaries. It never kills
    an in-flight model inference or steals memory from other applications.
    """
    def __init__(self, reserve_mib=DEFAULT_RESERVE_MIB):
        self.reserve_mib = max(512, min(8192, int(reserve_mib)))
        self.low_hits = 0
        self.last_pressure = 0.
        self.latest = {'available': False, 'free_mib': None,
                       'total_mib': None, 'reason': 'not_sampled'}

    def update(self, sample, now=None):
        now = time.monotonic() if now is None else float(now)
        self.latest = dict(sample)
        free = sample.get('free_mib') if sample.get('available') else None
        if isinstance(free, int) and free < self.reserve_mib:
            self.low_hits += 1
            if self.low_hits >= 2:
                self.last_pressure = now
        else:
            self.low_hits = 0
        return self.pressured(now)

    def pressured(self, now=None):
        now = time.monotonic() if now is None else float(now)
        # Do not auto-upgrade during the first 60 seconds after low-VRAM alert.
        return self.low_hits >= 2 or (self.last_pressure > 0 and
                                     now - self.last_pressure < 60.)


# ---------------------------------------------------------------------------
# A-5 / A-6：整曲分析隔离 + 统一的「还能不能再加载」判断口径
# ---------------------------------------------------------------------------

#: 整曲分析子进程启动前要求的最小提交余量。整曲分析用的是同一套
#: librosa/OpenBLAS 栈，限线程后实测峰值约 235 MiB，这里留足安全边界。
SONG_ANALYSIS_MIN_COMMIT_MIB = 1024


def commit_headroom_mib_compat():
    """提交内存余量；实现留在 analysis_bridge，这里只做转发。

    审核要求不要各写一份。``analysis_bridge`` 已经实现了
    ``commit_headroom_mib()``（读 ``GlobalMemoryStatusEx.ullAvailPageFile``），
    本模块不重复实现，导入失败时返回 ``None``（表示无法测量）。
    """
    try:
        from .analysis_bridge import commit_headroom_mib
    except ImportError:  # 单独执行本模块（无包上下文）时
        try:
            from analysis_bridge import commit_headroom_mib  # type: ignore
        except ImportError:
            return None
    return commit_headroom_mib()


def can_load_more(mib_needed: int, *, margin_mib: int = 1024):
    """统一的「还能不能再加载」判断：看提交余量，不看物理内存。

    返回 ``(ok, headroom_mib, reason)``。``headroom_mib`` 为 ``None`` 表示
    探针不可用，此时按「可以加载」处理并在 reason 里说明，不凭空禁止。
    """
    needed = max(0, int(mib_needed)) + max(0, int(margin_mib))
    headroom = commit_headroom_mib_compat()
    if headroom is None:
        return True, None, '无法读取提交内存余量，按可用继续'
    if headroom >= needed:
        return True, headroom, ''
    return False, headroom, (
        f'提交内存余量不足：需要约 {needed} MiB，当前只有 {headroom} MiB')


def analyze_song_isolated(path, *, python_exe, vendor, plugin_dir, options,
                          timeout=900, creationflags=0):
    """在限线程的独立进程里做整曲分析，返回 engine 的 report 字典。

    宿主进程内调用 ``engine.analyze_audio`` 实测峰值 1881 MiB（无线程上限），
    与分析子进程是同一个失效机制。这里复用它已经限线程的解释器。
    """
    import subprocess
    env = _isolated_env()
    worker = str(Path(plugin_dir) / 'song_worker.py')
    if not Path(worker).is_file():
        raise RuntimeError('整曲分析入口 song_worker.py 不存在')
    argv = [str(python_exe), '-I', '-S', worker, str(vendor), str(plugin_dir),
            _json_dumps(options)]
    try:
        proc = subprocess.run(argv, capture_output=True, timeout=timeout,
                              env=env, creationflags=creationflags)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f'整曲分析超过 {timeout} 秒，已终止') from exc
    except OSError as exc:
        raise RuntimeError('无法启动独立整曲分析进程') from exc
    if proc.returncode:
        detail = proc.stderr.decode('utf-8', 'replace').strip().splitlines()
        tail = detail[-1] if detail else ''
        stage = [line.partition(':')[2].strip() for line in detail if line.startswith('SONG_STAGE:')]
        where = stage[-1] if stage else 'unknown'
        raise RuntimeError(f'整曲分析失败（最后阶段={where}）：{tail[:400]}')
    try:
        payload = _json_loads(proc.stdout.decode('utf-8'))
    except (UnicodeDecodeError, ValueError) as exc:
        raise RuntimeError('整曲分析返回的 JSON 无效') from exc
    report = payload.get('report') if isinstance(payload, dict) else None
    if not isinstance(report, dict):
        raise RuntimeError('整曲分析没有返回可用结果')
    return report


def _isolated_env():
    import os
    env = os.environ.copy()
    for key in ('PYTHONPATH', 'PYTHONHOME', 'PYTHONSTARTUP', 'PYTHONEXECUTABLE',
                'VIRTUAL_ENV', 'CONDA_PREFIX'):
        env.pop(key, None)
    env['PYTHONUTF8'] = '1'
    # Same limits analysis_bridge applies: each BLAS thread reserves its own
    # scratch buffers, which is what made a 20 s clip cost 1725 MiB.
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                'NUMBA_NUM_THREADS'):
        env[key] = '1'
    return env


def _json_dumps(obj):
    import json
    return json.dumps(obj, ensure_ascii=False, separators=(',', ':'))


def _json_loads(text):
    import json
    return json.loads(text)
