"""A-4：歌词识别进程的生命周期。

审核要求（_review_mem_rootcause.md A-4）：
- 切换成功后**定时**回收旧会话（不依赖下一次请求），30 s 内完成；
- 同时存活数硬上限 2；
- 插件停止 / 暂停时歌词进程同样 kill 兜底。

这三条同时回答计划第 2.3 节漏答的 Q4（旧 worker 回收）、Q6（分析/识别
并发）、Q8（停止后残留）。
"""
from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import music_perception
from music_perception import MusicPerceptionPlugin


class _FakeSession:
    """记录自己被关了几次、在哪个线程被关。"""

    def __init__(self, name='s'):
        self.name = name
        self.closed = 0
        self.closed_in = []

    def close(self):
        self.closed += 1
        self.closed_in.append(threading.current_thread().name)

    @property
    def _closed(self):
        return self.closed > 0


def _plugin(**over):
    p = SimpleNamespace()
    p._lyrics_switch_lock = threading.RLock()
    p._lyrics_switch_token = 0
    p._lyrics_preparing_session = None
    p._lyrics_retired_sessions = []
    p._lyrics_session = None
    p._lyrics_retire_timer = None
    p._analysis_children_lock = threading.Lock()
    p._analysis_children = set()
    p._lyrics_retire_grace_seconds = 0.15  # 测试里不真的等 20 s
    p._lyrics_switch_state = {'status': 'idle'}
    for k, v in over.items():
        setattr(p, k, v)
    for name in ('_reap_retired_lyrics_sessions', '_schedule_lyrics_retire_reap',
                 '_cancel_lyrics_retire_reap', '_enforce_lyrics_session_cap',
                 '_force_stop_registered_children', '_lyrics_retire_grace_s'):
        setattr(p, name, getattr(MusicPerceptionPlugin, name).__get__(p))
    return p


def test_retired_session_is_reaped_by_timer_without_a_new_request():
    """没有任何后续识别请求，旧会话也必须被定时回收。"""
    old = _FakeSession('old')
    p = _plugin()
    p._lyrics_retired_sessions.append(old)

    p._schedule_lyrics_retire_reap()
    assert old.closed == 0, '宽限期内不应立刻关闭（在途片段还要用）'

    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline and old.closed == 0:
        time.sleep(0.02)

    assert old.closed == 1, '定时器没有回收旧歌词会话'
    assert 'neko-lyrics-retire-reaper' in old.closed_in[0]
    assert p._lyrics_retired_sessions == []
    assert p._lyrics_retire_timer is None


def test_cap_keeps_at_most_two_sessions_and_prefers_dropping_retired():
    current = _FakeSession('current')
    pending = _FakeSession('pending')
    retired = [_FakeSession(f'r{i}') for i in range(3)]
    p = _plugin(_lyrics_session=current, _lyrics_preparing_session=pending,
                _lyrics_retired_sessions=list(retired))

    dropped = p._enforce_lyrics_session_cap()

    # 5 个会话（current + pending + 3 个待回收）压到上限 2：先砍待回收。
    live = 1 + 1 + len(p._lyrics_retired_sessions)
    assert live <= music_perception.LYRICS_MAX_LIVE_SESSIONS
    assert p._lyrics_session is current
    assert p._lyrics_preparing_session is pending
    assert len(dropped) == 3
    assert all(s.closed == 1 for s in dropped)


def test_cap_prefers_dropping_retired_over_the_serving_pair():
    """current + pending 占满名额时，多出来的待回收先被砍，不动服务中的会话。"""
    current = _FakeSession('current')
    pending = _FakeSession('pending')
    p = _plugin(_lyrics_session=current, _lyrics_preparing_session=pending,
                _lyrics_retired_sessions=[_FakeSession('old')])

    dropped = p._enforce_lyrics_session_cap()

    assert len(dropped) == 1
    assert dropped[0].name == 'old'
    assert current.closed == 0
    assert pending.closed == 0
    assert p._lyrics_session is current
    assert p._lyrics_preparing_session is pending


def test_cap_closes_pending_only_when_no_retired_session_is_left():
    """待回收清空后仍然超员，才牺牲待命会话（它还没对外服务）。"""
    current = _FakeSession('current')
    pending = _FakeSession('pending')
    p = _plugin(_lyrics_session=current, _lyrics_preparing_session=pending,
                _lyrics_retired_sessions=[])

    # current + pending = 2，正好等于上限，不应关闭任何东西。
    assert p._enforce_lyrics_session_cap() == []

    # 人为突破上限（模拟第三个会话登记进来），此时只剩待命可牺牲。
    p._lyrics_retired_sessions = [_FakeSession('a'), _FakeSession('b')]
    dropped = p._enforce_lyrics_session_cap()
    assert len(dropped) == 2
    names = sorted(s.name for s in dropped)
    assert names == ['a', 'b']
    assert current.closed == 0


def test_stop_path_cancels_timer_and_kills_registered_children():
    class _Child:
        def __init__(self, pid):
            self.pid = pid
            self.terminated = 0
            self.killed = 0
            self._alive = True

        def poll(self):
            return None if self._alive else 0

        def terminate(self):
            self.terminated += 1
            self._alive = False

        def kill(self):
            self.killed += 1
            self._alive = False

        def wait(self, timeout=None):
            return 0

    kids = [_Child(101), _Child(102)]
    old = _FakeSession('old')
    p = _plugin(_lyrics_retired_sessions=[old])
    p._analysis_children = set(kids)
    p._lyrics_retire_timer = threading.Timer(60, lambda: None)
    p._lyrics_retire_timer.daemon = True
    p._lyrics_retire_timer.start()
    p._lyrics_stop = threading.Event()
    p._lyrics_session = None
    p._release_lyrics_model = lambda: None
    p._background_stop = None
    p._stem_session = None
    p._lyrics_worker_thread = None
    p._background_worker = None
    p._background_queue = None
    p._stop_background_processor = (
        MusicPerceptionPlugin._stop_background_processor.__get__(p))

    p._stop_background_processor()

    assert p._lyrics_retire_timer is None
    assert p._lyrics_stop.is_set()
    assert all(k.terminated == 1 for k in kids), '停止后歌词/分析子进程必须被结束'
    assert p._analysis_children == set()


def test_force_stop_reports_lingering_pids():
    class _Stubborn:
        pid = 999

        def poll(self):
            return None

        def terminate(self):
            pass

        def kill(self):
            pass

        def wait(self, timeout=None):
            raise TimeoutError('still alive')

    p = _plugin()
    p._analysis_children = {_Stubborn()}
    lingering = p._force_stop_registered_children()
    assert lingering == [999]
