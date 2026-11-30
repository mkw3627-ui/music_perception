"""Regression for the OOM resilience of the out-of-process music analyzer.

Synthetic process fixtures; no real N.E.K.O installation, internet, Windows
sound device or model download required. These tests do not capture audio.
"""
from __future__ import annotations

import sys
from pathlib import Path

import music_perception as mp
import numpy as np
import pytest
from music_perception import analysis_bridge
from music_perception.analysis_bridge import (
    AnalysisWorkerMemoryPressure,
    analyze_pcm_isolated,
    commit_headroom_mib,
)

ROOT = Path(__file__).resolve().parents[1]


def _args(tmp_path):
    return {'samples': np.zeros(16000, dtype=np.float32),
            'python_exe': sys.executable, 'vendor': tmp_path,
            'worker_script': ROOT / 'analysis_worker.py', 'options': {},
            'diagnostic_file': tmp_path / 'analysis_diagnostics.log'}


def _fake_popen_ok(env_holder):
    class Child:
        returncode = 0

        def communicate(self, input, timeout):
            return b'{"version":1,"spectrum":{},"report":{}}', b''

    def fake_popen(argv, stdin, stdout, stderr, env, creationflags):
        env_holder['env'] = env
        return Child()

    return fake_popen


def test_worker_env_limits_math_threads(monkeypatch, tmp_path):
    """每个 numpy/OpenBLAS 线程都预留缓冲，子进程必须限定为单线程。"""
    captured = {}
    monkeypatch.setattr(analysis_bridge.subprocess, 'Popen',
                        _fake_popen_ok(captured))
    analyze_pcm_isolated(**_args(tmp_path))
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
        assert captured['env'][key] == '1', key


def test_commit_headroom_mib_returns_int_or_none():
    """Windows 上返回整型 MiB；探测不可用时宁可返回 None 也不猜安全值。"""
    value = commit_headroom_mib()
    assert value is None or isinstance(value, int)


def test_low_commit_headroom_skips_before_spawn(monkeypatch, tmp_path):
    """提交内存余量不足时，必须在启动子进程之前跳过。"""
    monkeypatch.setattr(analysis_bridge, 'commit_headroom_mib', lambda: 100)

    def forbidden(*a, **k):
        raise AssertionError('余量不足时不得启动分析子进程')

    monkeypatch.setattr(analysis_bridge.subprocess, 'Popen', forbidden)
    with pytest.raises(AnalysisWorkerMemoryPressure, match='余量不足'):
        analyze_pcm_isolated(**_args(tmp_path), min_headroom_mib=1024)


def test_sufficient_commit_headroom_still_spawns(monkeypatch, tmp_path):
    """余量充足时正常启动子进程，不误伤正常路径。"""
    captured = {}
    monkeypatch.setattr(analysis_bridge, 'commit_headroom_mib', lambda: 4096)
    monkeypatch.setattr(analysis_bridge.subprocess, 'Popen',
                        _fake_popen_ok(captured))
    result = analyze_pcm_isolated(**_args(tmp_path), min_headroom_mib=1024)
    assert result['version'] == 1


def test_oom_error_detection():
    """MemoryError / OpenBLAS / LLVM OOM 都识别为内存不足，普通错误不算。"""
    assert mp._is_oom_error(AnalysisWorkerMemoryPressure('余量不足'))
    assert mp._is_oom_error(MemoryError('Unable to allocate 4.90 MiB'))
    assert mp._is_oom_error(RuntimeError('OpenBLAS error: Memory allocation still failed'))
    assert mp._is_oom_error(RuntimeError('LLVM ERROR: out of memory'))
    assert not mp._is_oom_error(ValueError('invalid audio'))


def test_backoff_steps_grow_and_cap():
    """退避 30s→60s→120s→300s，之后保持在 5 分钟上限。"""
    steps = mp.ANALYSIS_OOM_BACKOFF_STEPS
    assert steps[0] == 30.0
    assert steps[-1] == 300.0
    assert list(steps) == sorted(steps)


def test_enter_analysis_backoff_advances_and_logs_once():
    """每次 OOM 只进入一档退避并记一条日志；计数随连续 OOM 递增。"""
    import time as _time

    plugin = object.__new__(mp.MusicPerceptionPlugin)
    plugin._analysis_backoff_count = 0
    plugin._analysis_backoff_until = 0.0
    logs = []

    class FakeLogger:
        def error(self, *args, **kwargs):
            logs.append(args)

    plugin.logger = FakeLogger()
    before = _time.monotonic()
    plugin._enter_analysis_backoff()
    assert plugin._analysis_backoff_count == 1
    assert plugin._analysis_backoff_until >= before + 30.0
    assert len(logs) == 1
    assert '内存不足' in logs[0][0]


def test_glance_verdict_frames_kept_small():
    """锁定 GLANCE 帧数修复：10 帧会超出 40s RPC 超时，必须保持小帧数。"""
    assert mp.GLANCE_VERDICT_FRAMES == 3


def test_vision_review_uses_isolated_loop_not_threadsafe():
    """视觉复核线程必须用 asyncio.run 独立事件循环，避免 Event loop is closed。

    其他位置仍可能合法使用 run_coroutine_threadsafe 做同步桥接，故这里只锁定
    视觉复核线程的具体修复：它在线程自己的事件循环里跑完再睡。
    """
    src = (ROOT / '__init__.py').read_text('utf-8')
    assert 'asyncio.run(self._vision_review_tick())' in src
    # 视觉复核线程不得把协程提交到宿主事件循环。
    assert 'run_coroutine_threadsafe' not in src.split('def _start_vision_review_thread')[1].split('def _vision_review_note_skip')[0]


def test_list_app_processes_has_no_none_browser_identity():
    """锁定 list_application_sources 修复：不再有 browser_identity.get()。"""
    src = (ROOT / 'app_channels.py').read_text('utf-8')
    assert 'browser_identity' not in src
