"""A-5 / A-6：整曲分析隔离 与 内存判断口径。

审核要求（_review_mem_rootcause.md A-5 / A-6）：
- A-5：整曲分析（宿主内 librosa）改走限线程的独立进程，或调用前做余量预检，
  并说明选了哪种改法；
- A-6：凡是判断「还能不能再加载」的地方改看提交余量，物理内存函数保留不删。

实测依据（probe_song_isolated.py，16.5 MiB 真实录制）：
  宿主内无线程上限 1891 MiB → song_worker（*_NUM_THREADS=1）380 MiB
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
from music_perception import adaptive_resources as ar

PLUGIN = Path(__file__).resolve().parents[1]


# --- A-5 -------------------------------------------------------------------

def test_song_worker_exists_and_uses_the_same_limited_thread_env():
    """isolated env must carry the thread caps that made the 5x difference."""
    env = ar._isolated_env()
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
        assert env[key] == '1', key
    assert (PLUGIN / 'song_worker.py').is_file()


def test_analyze_song_isolated_refuses_when_worker_is_missing(tmp_path):
    with pytest.raises(RuntimeError, match='song_worker.py'):
        ar.analyze_song_isolated(tmp_path / 'x.wav', python_exe=sys.executable,
                                 vendor=tmp_path, plugin_dir=tmp_path,
                                 options={'path': 'x'})


def test_analyze_song_isolated_surfaces_worker_stage_and_message(tmp_path):
    """A worker failure must report the last stage, not a bare exit code."""
    plug = tmp_path / 'plugin'
    plug.mkdir()
    (plug / 'song_worker.py').write_text(
        "import sys\n"
        "sys.stderr.buffer.write('SONG_STAGE:analyzing\\n'.encode('utf-8'))\n"
        "sys.stderr.buffer.write('SONG_WORKER_ERROR: file too large\\n'.encode('utf-8'))\n"
        "sys.stderr.buffer.flush()\n"
        "sys.exit(3)\n", encoding='utf-8')
    with pytest.raises(RuntimeError) as exc:
        ar.analyze_song_isolated(tmp_path / 'x.wav', python_exe=sys.executable,
                                 vendor=tmp_path, plugin_dir=plug,
                                 options={'path': 'x'})
    msg = str(exc.value)
    assert 'analyzing' in msg
    assert 'file too large' in msg


def test_analyze_song_isolated_parses_report(tmp_path):
    plug = tmp_path / 'plugin'
    plug.mkdir()
    (plug / 'song_worker.py').write_text(
        "import json,sys\n"
        "print(json.dumps({'version':1,'report':{'processed_entire_song':True}}))\n",
        encoding='utf-8')
    report = ar.analyze_song_isolated(
        tmp_path / 'x.wav', python_exe=sys.executable, vendor=tmp_path,
        plugin_dir=plug, options={'path': 'x'})
    assert report['processed_entire_song'] is True


def test_plugin_no_longer_calls_analyze_audio_in_the_host_by_default():
    """The default branch must be the isolated worker, not an in-host import."""
    src = (PLUGIN / '__init__.py').read_text(encoding='utf-8')
    idx = src.index('async def analyze_song')
    body = src[idx:idx + 4200]
    assert 'analyze_song_isolated' in body
    # The in-host call may only appear after the isolated attempt and its guard.
    assert body.index('analyze_song_isolated') < body.index('can_load_more')


# --- A-6 -------------------------------------------------------------------

def test_can_load_more_reads_commit_headroom_not_physical_ram(monkeypatch):
    seen = {}

    def fake_commit():
        seen['called'] = True
        return 1500

    monkeypatch.setattr(ar, 'commit_headroom_mib_compat', fake_commit)
    monkeypatch.setattr(ar, 'free_system_ram_mib',
                        lambda: (_ for _ in ()).throw(AssertionError('不应读物理内存')))
    ok, headroom, reason = ar.can_load_more(1000, margin_mib=1024)
    assert seen.get('called') is True
    assert ok is False and headroom == 1500
    assert '提交内存' in reason


def test_can_load_more_allows_when_headroom_is_enough(monkeypatch):
    monkeypatch.setattr(ar, 'commit_headroom_mib_compat', lambda: 9000)
    ok, headroom, reason = ar.can_load_more(3000)
    assert ok is True and headroom == 9000 and reason == ''


def test_can_load_more_never_blocks_on_an_unreadable_probe(monkeypatch):
    monkeypatch.setattr(ar, 'commit_headroom_mib_compat', lambda: None)
    ok, headroom, reason = ar.can_load_more(999999)
    assert ok is True and headroom is None
    assert '无法读取' in reason


def test_commit_probe_is_reused_from_analysis_bridge_not_reimplemented():
    """审核要求：不要各写一份；这里只转发 analysis_bridge 的实现。"""
    import inspect
    src = inspect.getsource(ar.commit_headroom_mib_compat)
    assert 'analysis_bridge' in src
    # The forwarder must not define its own MEMORYSTATUSEX structure or call
    # the Win32 API itself — that would be a second implementation.
    assert 'MEMORYSTATUSEX' not in src
    assert 'ctypes.windll' not in src
