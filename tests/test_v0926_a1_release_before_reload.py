"""A-1：CUDA→CPU 回退必须回收旧实例，且换进程（而不是同进程换模型）。

审核要求（_review_mem_rootcause.md A-1）：回退过程峰值 ≤ max(CUDA-only,
CPU-only) + 300 MiB，并用假 factory 断言建新模型之前旧实例已被释放。

实测依据（probe_fallback_trace.py，Whisper small）：
  加载 CUDA 后 983 MiB → 推理后 1808 MiB → 丢模型 + gc 后 1024 MiB
  （CUDA 驱动上下文在 Windows 上按进程记账，丢不掉约 780 MiB）
  → 同进程再加载 CPU 峰值 3620 MiB，超出目标。
所以修复是：CUDA 解码失败时清空缓存、抛 CudaFallbackRequired、让 worker
退出，由宿主起新的 CPU-only 子进程；单进程峰值 = max(1808, 2454)。
"""
from __future__ import annotations

import gc
import weakref

import numpy as np
import pytest
from music_perception import lyrics_backend
from music_perception.lyrics_backend import (
    CudaFallbackRequired,
    free_model_memory,
    transcribe_singing_candidate,
)


def _pcm(seconds=6):
    t = np.arange(16000 * seconds, dtype=np.float32) / 16000
    return (0.08 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


class _Segment:
    text = '候选'
    start = 0.3
    end = 1.4
    avg_logprob = -0.2
    no_speech_prob = 0.05
    words = []
    compression_ratio = 1.1


class _Info:
    language = 'zh'


class _CudaModel:
    def __init__(self):
        self.device = 'cuda'

    def transcribe(self, *a, **kw):
        raise RuntimeError('cuDNN failure at first inference')


class _CpuModel:
    def __init__(self):
        self.device = 'cpu'

    def transcribe(self, *a, **kw):
        return ([_Segment()], _Info())


def test_cuda_failure_raises_for_worker_restart_and_drops_the_instance():
    """解码失败时必须放弃本进程，且缓存里不再留着坏掉的 GPU 实例。"""
    cuda_ref = {}
    built = []

    def factory(name, **kw):
        built.append(kw['device'])
        if kw.get('device') == 'cuda':
            model = _CudaModel()
            cuda_ref['weak'] = weakref.ref(model)
            return model
        return _CpuModel()

    cache = {}
    with pytest.raises(CudaFallbackRequired):
        transcribe_singing_candidate(
            _pcm(), model_dir='/tmp/a1-whisper', model_factory=factory,
            device_policy='cuda', model_cache=cache)

    # Only the CUDA model was ever built: no CPU weights allocated in a process
    # that still owns the CUDA driver context.
    assert built == ['cuda'], built
    # The broken instance is not handed to the caller's cache.
    assert cache == {}, '回退后仍把 CUDA 实例留在 model_cache 里'
    gc.collect()
    assert cuda_ref['weak']() is None, 'CUDA 实例仍然可达，说明没有断开引用'


def test_cpu_only_path_never_builds_a_cuda_model():
    seen = []

    def factory(name, **kw):
        seen.append(kw['device'])
        return _CpuModel()

    result = transcribe_singing_candidate(_pcm(), model_dir='/tmp/a1-whisper',
                                          model_factory=factory, device_policy='cpu')
    assert seen == ['cpu']
    assert result['device'] == 'cpu'
    assert result['gpu_fallback'] is False


def test_free_model_memory_is_a_noop_without_torch_and_does_not_raise():
    free_model_memory()
    assert 'torch' not in lyrics_backend.sys.modules
