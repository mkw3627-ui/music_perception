"""A-2：加载歌词/歌声模型前的提交余量预检。

审核要求（_review_mem_rootcause.md A-2）：
- 余量 < 「该档预估常驻 + 1024 MiB」就拒绝加载；
- 面板给出可读原因；旧模型继续用；
- **拒绝不能触发 B 包的分析退避**（否则歌词加载失败会连带片段分析停 5 分钟）。
"""
from __future__ import annotations

import music_perception
from music_perception import commit_precheck


class _PluginStub:
    """只挂载被测方法需要的属性，避免启动整个插件生命周期。"""

    _begin_lyrics_switch = music_perception.MusicPerceptionPlugin._begin_lyrics_switch

    def __init__(self):
        import threading
        self._lyrics_switch_lock = threading.RLock()
        self._lyrics_switch_token = 0
        self._lyrics_preparing_session = None
        self._lyrics_switch_state = {'status': 'idle'}
        self._lyrics_switch_thread = None
        self._analysis_backoff_until = 0.0
        self._analysis_backoff_count = 0


def test_precheck_rejects_when_commit_headroom_is_below_estimate(monkeypatch):
    monkeypatch.setattr(music_perception, 'commit_headroom_mib', lambda: 900)
    out = commit_precheck('small', 'cpu')
    assert out['ok'] is False
    assert out['required_mib'] == 2500 + 1024
    assert out['headroom_mib'] == 900
    # 面板文本必须是中文且说清「差多少、怎么办」
    assert '提交内存余量不足' in out['reason']
    assert '旧模型继续工作' in out['reason']


def test_precheck_allows_when_headroom_is_sufficient(monkeypatch):
    monkeypatch.setattr(music_perception, 'commit_headroom_mib', lambda: 20000)
    assert commit_precheck('sing-qwen-0.6b', 'cpu')['ok'] is True


def test_precheck_never_blocks_when_probe_is_unavailable(monkeypatch):
    """读不到余量时不能凭空禁止用户加载模型。"""
    monkeypatch.setattr(music_perception, 'commit_headroom_mib', lambda: None)
    out = commit_precheck('large-v3-turbo', 'cpu')
    assert out['ok'] is True
    assert '无法读取' in out['reason']


def test_cuda_estimate_is_smaller_because_weights_live_in_vram():
    cpu = commit_precheck('sing-qwen-1.7b', 'cpu')
    cuda = commit_precheck('sing-qwen-1.7b', 'cuda')
    assert cuda['estimate_mib'] < cpu['estimate_mib']
    assert cuda['estimate_mib'] >= 1024


def test_switch_is_refused_without_starting_a_worker(monkeypatch):
    import threading
    monkeypatch.setattr(music_perception, 'commit_headroom_mib', lambda: 700)
    started = []
    monkeypatch.setattr(threading, 'Thread',
                        lambda *a, **kw: started.append(kw.get('name')) or _Noop())
    plugin = _PluginStub()
    out = plugin._begin_lyrics_switch(quality='high', device='cpu')

    assert out['ok'] is False
    assert out['switch_status'] == 'insufficient_memory'
    assert started == [], '余量不足时不应启动预热线程'
    assert plugin._lyrics_switch_state['status'] == 'insufficient_memory'
    # 旧模型与切换令牌都没被改动
    assert plugin._lyrics_switch_token == 0


def test_refusal_does_not_enter_analysis_backoff(monkeypatch):
    """关键回归：歌词加载被拒 ≠ 分析 OOM，不能连坐暂停片段分析。"""
    import threading
    monkeypatch.setattr(music_perception, 'commit_headroom_mib', lambda: 500)
    monkeypatch.setattr(threading, 'Thread',
                        lambda *a, **kw: _Noop())
    plugin = _PluginStub()
    plugin._begin_lyrics_switch(quality='ultra', device='cpu')

    # 分析退避状态保持原样
    assert plugin._analysis_backoff_until == 0.0
    assert plugin._analysis_backoff_count == 0
    # 而且退回的文案明确说明不会暂停分析
    assert '片段分析不会暂停' in _last_note(plugin)


def _last_note(plugin):
    # _begin_lyrics_switch 的返回值里带 note；这里重放一次拿文本
    import threading
    plugin._lyrics_switch_lock = threading.RLock()
    return plugin._begin_lyrics_switch(quality='ultra', device='cpu').get('note', '')


class _Noop:
    def start(self):
        pass

    def is_alive(self):
        return False
