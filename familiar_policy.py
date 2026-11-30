"""使魔（nekopower 任务代理）能看见哪些入口 —— 各插件各带一份同样的规则。

2026-12-01 主人定：**写操作不给使魔**。使魔只做查、看、读；发帖 / 评论 / 点赞 / 关注 / 私信 /
删除、郊狼设备、唱歌上台、锁机关机、改设置、装卸下载训练这类会改变外部世界或她自己状态的事，
只能她在对话里亲自做（对话里的工具不受这里影响）。面板专用、诊断、安装这类内部入口也不进使魔
清单——对任务没用，还会挤占挑选。

主程序（nekopower/host/selection.py）把 metadata 里 ``agent_hidden=True`` 的入口排出使魔清单；
这里算出该不该藏，并把标记写进入口 metadata。旧主程序不认这个键，加了没有影响。
在插件 startup 末尾（动态入口、LLM 工具都注册完以后）调用 ``apply_to_plugin(self)``。
"""

from __future__ import annotations

import re
from typing import Any, Iterable

FAMILIAR_POLICY_REV = "fp1"

# 会改变外部世界 / 她自己状态的动作（入口 id 里的词）
_WRITE = re.compile(
    r"(^|_)(post|reply|comment|like|unlike|follow|unfollow|send|delete|del|remove|recall|"
    r"upload|publish|repost|retweet|unretweet|bookmark|unbookmark|favorite|coin|triple|banana|"
    r"rate|subscribe|unsubscribe|join|leave|pin|react|forward|edit|update|save|set|write|"
    r"create|add|crosspost|sign|agree|mark|login|logout|auth|unlock|verify|lock|shutdown|"
    r"sing|play|stop|start|pause|resume|stage|train|adopt|discard|install|uninstall|"
    r"cancel|reset|clear|purge|apply|enable|disable|toggle|kill|end|close|launch|"
    r"intensity|coyote|control|choose|commit|import|export|migrate|restore|"
    r"download|dl|switch|select|pick|bind|schedule|remind|push|speak|say|tts|activate|"
    r"focus|pin|awaken|summon|together|repair|prepare|camera|capture|record|listen|"
    r"rollback|trash|empty|delete_files|empty_trash|reprocess|recover|keep|redownload|"
    r"process|split|generate|preview|split|lips|show|studio|open|browse|step|do|scroll|"
    r"glance|observe|inspect|test|budget|tick|exclusive|creator|inbox|knowledge|camera)(_|$)",
    re.I,
)
# 面板 / 诊断 / 运维入口
_INTERNAL = re.compile(
    r"(^|_)(panel|ui|schema|settings|setup|onboarding|selftest|diag|diagnose|diagnostics|debug|"
    r"probe|log|logs|log_tail|speedtest|hw|gpu|vram|env|deploy|catalog|plan|cache|"
    r"accounts?|actions|audit|nonce|policy|limits|tier|identity|corpus|runs?|job|job_events|"
    r"base|model|models|loras?|voices?|checkpoint|nodes?|upload_begin|upload_chunk|upload_end|"
    r"chunk|begin|read_audio|track_audio|audition|pick_result|browse_dir|check_path|scan_audio|"
    r"overview|feature|capability|cog|setup_status|install_check|dl_status|dl_settings)(_|$)",
    re.I,
)
# 明确只读、对任务有用的入口（白名单优先）
_READ_OK = re.compile(
    r"(^|_)(search|query|info|me|feed|timeline|hot|rank|trending|trends|comments|replies|"
    r"messages|dialogs|followers|following|relations|user_info|user_videos|user_posts|"
    r"user_tweets|user_dynamics|video|video_info|tweet|detail|status_detail|summary|captions|"
    r"channel|channel_videos|playlist_items|my_playlists|my_subscriptions|notifications|unread|"
    r"mentions|stories|hashtag|forum_info|my_forums|threads?|ats_to_me|replies_to_me|"
    r"hot_search|hot_timeline|home_timeline|reposts|danmaku|comment_replies|dm_sessions|"
    r"dm_messages|dm_history|dm_threads|favorite_folders|live_room|post_info|search_users|"
    r"lyrics|now_playing|playing|recent_two_songs|inspect_segment|analyze_song|scan_music|"
    r"history|insight|insights|ranking|notes|watchlist|presence|media_scene|"
    r"mood|together_stats|social_life|taskbook|status)(_|$)",
    re.I,
)


def hidden_for_familiar(entry_id: str, *, kind: str = "", show: Iterable[str] = (),
                        hide: Iterable[str] = ()) -> bool:
    """这个入口要不要对使魔藏起来。

    kind：插件自己知道的动作类型（social 的 read/write/danger/auth），有就以它为准。
    show / hide：插件按名字判不准时的显式名单（show 优先）。
    """
    eid = str(entry_id or "")
    if eid in set(show):
        return False
    if eid in set(hide):
        return True
    k = str(kind or "").lower()
    if k:
        return k != "read"
    bare = eid[len("__llm_tool__"):] if eid.startswith("__llm_tool__") else eid
    if _READ_OK.search(bare) and not _WRITE.search(bare.replace("status", "")):
        return False
    if _INTERNAL.search(bare) or _WRITE.search(bare):
        return True
    return False


def _mark(meta: Any) -> bool:
    current = dict(getattr(meta, "metadata", None) or {})
    if current.get("agent_hidden") is True:
        return False
    current["agent_hidden"] = True
    try:
        meta.metadata = current
        return True
    except Exception:  # noqa: BLE001 - 只读 meta：放弃，入口照常可见
        return False


def apply_to_plugin(plugin: Any, *, kinds: dict | None = None, show: Iterable[str] = (),
                    hide: Iterable[str] = ()) -> dict:
    """给一个插件的全部入口（静态 + 动态 + LLM 工具）打标记，返回统计。"""
    kinds = kinds or {}
    show, hide = set(show), set(hide)
    hidden, shown = [], []
    dyn = getattr(plugin, "_dynamic_entries", None) or {}
    notify = getattr(plugin, "_notify_dynamic_entry_registered", None)
    # 静态入口：装饰器把 meta 挂在函数上（类级别，stamp_class 在 import 时已标过一遍）；
    # 动态入口 / LLM 工具：只在实例的 _dynamic_entries 里，标完要重新通知主程序才会进 /plugins。
    try:
        entries = plugin.collect_entries(wrap_with_hooks=False)
    except TypeError:
        entries = plugin.collect_entries()
    except Exception:  # noqa: BLE001
        entries = {}
    ids = list(dict.fromkeys(list((entries or {}).keys()) + list(dyn.keys())))
    for eid in ids:
        h = hidden_for_familiar(eid, kind=kinds.get(eid, ""), show=show, hide=hide)
        (hidden if h else shown).append(eid)
        if not h:
            continue
        item = dyn.get(eid)
        if isinstance(item, dict) and item.get("meta") is not None:
            if _mark(item["meta"]) and callable(notify):
                try:
                    notify(eid, item["meta"], enabled=bool(item.get("enabled", True)))
                except Exception:  # noqa: BLE001
                    pass
            continue
        handler = (entries or {}).get(eid)
        meta = getattr(handler, "meta", None)
        if meta is not None:
            _mark(meta)
    return {"rev": FAMILIAR_POLICY_REV, "hidden": len(hidden), "shown": len(shown), "shown_ids": shown}


def stamp_class(cls: Any, *, kinds: dict | None = None, show: Iterable[str] = (),
                hide: Iterable[str] = ()) -> int:
    """在类定义之后（import 时）给静态入口打标记。

    主程序扫描插件元数据是在独立进程里 import 插件类、读装饰器挂在函数上的 meta，**不跑 startup**；
    所以静态入口必须在 import 时就标好。返回藏起来的入口数。用法（插件 __init__.py 末尾）：

        from .familiar_policy import stamp_class
        stamp_class(MyPlugin, hide=..., show=...)
    """
    import inspect
    try:
        from plugin.sdk.shared.constants import EVENT_META_ATTR
    except Exception:  # noqa: BLE001
        return 0
    kinds = kinds or {}
    n = 0
    for _name, member in inspect.getmembers(cls):
        fn = getattr(member, "__func__", member)
        meta = getattr(fn, EVENT_META_ATTR, None)
        if meta is None or (getattr(meta, "event_type", None) or "plugin_entry") != "plugin_entry":
            continue
        eid = str(getattr(meta, "id", "") or _name)
        if hidden_for_familiar(eid, kind=kinds.get(eid, ""), show=show, hide=hide) and _mark(meta):
            n += 1
    return n
