"""0.9.27 · 人声分离必须关闭 ONNX CPU 内存池。

审核要求（`_review_prep_and_0927.md` 第 2 节末行）：
新增测试至少覆盖 —— `SessionOptions.enable_cpu_mem_arena is False`（用假的
ort 对象断言）。

背景：arena 是只增不减的缓存层。实测（真实 `TwoStemMDX` + 真实 MDX 模型）
连跑 4 段 20 s 音乐后，常驻提交停在 4407 MiB 不再下降，且整个会话都在；
关掉 arena 后同样负载是 174 MiB。关掉不改变任何算术，只改变分配策略。
"""
from __future__ import annotations

import sys
import types

import pytest
from music_perception import stem_mdx


class _FakeInput:
    name = 'input'
    shape = [1, 4, 3072, 256]


class _FakeSession:
    """Minimal InferenceSession double: records the options it was given."""

    def __init__(self, path, sess_options=None, providers=None):
        self.path = path
        self.sess_options = sess_options
        self.providers = providers or ['CPUExecutionProvider']

    def get_inputs(self):
        return [_FakeInput()]

    def get_providers(self):
        return list(self.providers)


@pytest.fixture()
def fake_ort(monkeypatch):
    """Install a stub `onnxruntime` module and capture the SessionOptions used."""
    captured = {}

    class SessionOptions:
        def __init__(self):
            # Mirrors the real defaults so the test can detect a missing override.
            self.intra_op_num_threads = 0
            self.inter_op_num_threads = 0
            self.graph_optimization_level = None
            self.enable_cpu_mem_arena = True
            self.enable_profiling = False
            self.profile_file_prefix = ''

    class GraphOptimizationLevel:
        ORT_ENABLE_ALL = 'all'

    def InferenceSession(path, sess_options=None, providers=None):
        captured['options'] = sess_options
        captured['providers'] = providers
        return _FakeSession(path, sess_options=sess_options, providers=providers)

    stub = types.SimpleNamespace(
        SessionOptions=SessionOptions,
        GraphOptimizationLevel=GraphOptimizationLevel,
        InferenceSession=InferenceSession,
        get_available_providers=lambda: ['CPUExecutionProvider'],
        __version__='1.26.0',
    )
    monkeypatch.setitem(sys.modules, 'onnxruntime', stub)
    monkeypatch.setattr(stem_mdx, 'verify_model', lambda _: True)
    return captured


def test_cpu_session_disables_the_onnx_arena(fake_ort, tmp_path):
    stem_mdx.TwoStemMDX(tmp_path / 'fake.onnx', request_gpu=False)

    options = fake_ort['options']
    assert options is not None, 'SessionOptions 没有被传给 InferenceSession'
    assert options.enable_cpu_mem_arena is False, (
        'CPU arena 仍然开启：长时听歌会把常驻内存堆到 4 GB（实测 4407 MiB）')


def test_thread_limits_are_still_applied_alongside_the_arena_change(fake_ort, tmp_path):
    """关闭 arena 不能把已有的线程限制弄丢。"""
    stem_mdx.TwoStemMDX(tmp_path / 'fake.onnx', request_gpu=False)

    options = fake_ort['options']
    assert options.intra_op_num_threads == 2
    assert options.inter_op_num_threads == 1


def test_gpu_request_also_disables_the_cpu_arena(fake_ort, tmp_path):
    """GPU 路径同样不该保留只增不减的 *CPU* 池。"""
    ort = sys.modules['onnxruntime']
    ort.get_available_providers = lambda: ['CUDAExecutionProvider',
                                           'CPUExecutionProvider']

    def session(path, sess_options=None, providers=None):
        fake_ort['options'] = sess_options
        fake_ort['providers'] = providers
        return _FakeSession(path, sess_options=sess_options,
                            providers=['CUDAExecutionProvider'])

    ort.InferenceSession = session

    stem_mdx.TwoStemMDX(tmp_path / 'fake.onnx', request_gpu=True)

    options = fake_ort['options']
    assert options.enable_cpu_mem_arena is False
