"""A-7：插件运行版本号必须能从外部读到。

审核结论（_review_mem_rootcause.md 第 4 节 A12）：宿主还在跑旧版本时，
`48915/plugin/execute` 会返回 `Plugin music_perception not found`，
所以验收不能用它读版本。

实测可用的通道是**插件服务端口 48916**：
    GET http://127.0.0.1:48916/plugins/music_perception
    -> {"plugin": {"id": "music_perception", "version": "0.9.24", ...}}

本测试把这些事实固化下来，避免以后又退回到读不出版本的状态。
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

PLUGIN = Path(__file__).resolve().parents[1]
SAMPLER = Path(__file__).resolve().parents[3] / '_probe' / 'live_session_sampler.py'
# 采样脚本是本机验收工具，不随插件发布：市场 CI 和其他目录布局里没有它
needs_sampler = pytest.mark.skipif(not SAMPLER.is_file(), reason='本机验收采样脚本不在这个布局里')


def _manifest_version() -> str:
    text = (PLUGIN / 'plugin.toml').read_text(encoding='utf-8')
    return re.search(r'^version\s*=\s*"([^"]+)"', text, re.M).group(1)


def test_both_manifests_declare_the_same_version():
    pyproject = (PLUGIN / 'pyproject.toml').read_text(encoding='utf-8')
    py_ver = re.search(r'^version\s*=\s*"([^"]+)"', pyproject, re.M).group(1)
    assert py_ver == _manifest_version()


@needs_sampler
def test_version_is_readable_from_the_plugin_service_endpoint():
    """采样脚本必须用 48916 的 /plugins/<id>，而不是 48915/plugin/execute。"""
    assert SAMPLER.is_file(), '验收采样脚本缺失'
    src = SAMPLER.read_text(encoding='utf-8')
    assert '48916' in src, '应从插件服务端口读版本'
    assert '/plugins/{PLUGIN_ID}' in src or '/plugins/' in src
    assert '48915' not in src, '48915/plugin/execute 读不到这个插件'


@needs_sampler
def test_sampler_reports_the_fields_the_acceptance_run_needs():
    src = SAMPLER.read_text(encoding='utf-8')
    for field in ('commit_avail_mib', 'lyrics_workers', 'plugin_version',
                  'top15_total_mib', 'plugin_tree_mib'):
        assert field in src, field
    # 验收线：整机提交余量 ≥ 2 GB
    assert 'MIN_FREE_COMMIT_MIB = 2048' in src
