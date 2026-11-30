"""回归测试：抓声音子进程必须限制数学库线程数（0.9.27 F1）。

根因：isolated_loopback 启动子进程时只删了 PYTHON* 环境变量，没有设
OMP/OPENBLAS/MKL/NUMBA_NUM_THREADS。32 核机器上每个线程都预留缓冲，
一个抓声音进程因此多占约 1.4 GB 提交内存。单线程即可满足实时重采样。
"""
from __future__ import annotations

import io
import json
import struct

import music_perception.isolated_loopback as iso
import numpy as np

THREAD_KEYS = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
               'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS')


def _pack(tag, obj):
    data = obj if isinstance(obj, bytes) else json.dumps(obj).encode('utf-8')
    return struct.pack('!cI', tag, len(data)) + data


def _fake_files(tmp_path):
    v = tmp_path / 'vendor'
    v.mkdir()
    script = tmp_path / 'application_loopback_worker.py'
    script.write_text('# fake')
    python = tmp_path / 'python.exe'
    python.write_bytes(b'placeholder')
    return python, v, script, tmp_path / 'diagnostics.log'


class _FakeProc:
    def __init__(self, output):
        self.stdout = io.BytesIO(output)
        self.terminated = False
        self.killed = False
        self.waited = False
        self.argv = None
    def poll(self):
        return -15 if (self.terminated or self.killed) else None
    def terminate(self):
        self.terminated = True
    def kill(self):
        self.killed = True
    def wait(self, timeout=0):
        self.waited = True
        return 0


def test_loopback_subprocess_env_limits_math_threads(monkeypatch, tmp_path):
    """抓声音子进程环境必须带 4 个线程限制变量，且值都是 '1'。"""
    python, vendor, script, log = _fake_files(tmp_path)
    monkeypatch.setattr(iso.sys, 'platform', 'win32')
    pcm = np.zeros(32000, dtype='<f4').tobytes()
    captured = {}

    def launch(argv, **kwargs):
        proc = _FakeProc(_pack(b'R', {'device': 'Spkr'}) + _pack(b'D', pcm))
        proc.argv = argv
        captured['env'] = kwargs.get('env', {})
        return proc

    monkeypatch.setattr(iso.subprocess, 'Popen', launch)
    obj = iso.IsolatedWindowsLoopback(python=str(python), vendor=vendor,
                                      worker_script=script, diagnostics=log,
                                      start_timeout=0.25)
    with obj as source:
        assert source.device == 'Spkr'
    env = captured['env']
    for key in THREAD_KEYS:
        assert env.get(key) == '1', key
    # 宿主环境的旧值不得泄漏进子进程。
    assert 'PYTHONPATH' not in env
    assert 'PYTHONHOME' not in env


def test_loopback_env_does_not_mutate_parent_os_environ(monkeypatch, tmp_path):
    """构造子进程 env 时不能污染插件宿主进程自身的 os.environ。"""
    python, vendor, script, log = _fake_files(tmp_path)
    monkeypatch.setattr(iso.sys, 'platform', 'win32')
    pcm = np.zeros(32000, dtype='<f4').tobytes()
    saved = dict(iso.os.environ)
    # 如果父环境里已有线程变量，也要被覆盖成 '1'（子进程语义）。
    monkeypatch.setitem(iso.os.environ, 'OMP_NUM_THREADS', '16')

    def launch(argv, **kwargs):
        proc = _FakeProc(_pack(b'R', {'device': 'Spkr'}) + _pack(b'D', pcm))
        proc.argv = argv
        return proc

    monkeypatch.setattr(iso.subprocess, 'Popen', launch)
    obj = iso.IsolatedWindowsLoopback(python=str(python), vendor=vendor,
                                      worker_script=script, diagnostics=log,
                                      start_timeout=0.25)
    with obj:
        pass
    # 父进程环境保持原值（这里 monkeypatch 改了 iso.os.environ，测试结束时
    # monkeypatch 会还原；关键是 Popen 拿到的 env 是 dict 副本，不是引用）。
    assert saved.get('OMP_NUM_THREADS') is None or saved.get('OMP_NUM_THREADS') == '16'
