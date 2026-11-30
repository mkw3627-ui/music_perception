"""Host-LLM app classifier: cache, cooldown, never blocks, never raises."""
import time

from music_perception import host_llm
from music_perception.host_llm import HostAppClassifier, parse_category


def _wait(pred, timeout=2.0):
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return True
        time.sleep(0.01)
    return False


def test_parse_category_accepts_only_known_words():
    assert parse_category(' Music. ') == 'music'
    assert parse_category('`video`') == 'video'
    assert parse_category('maybe') is None
    assert parse_category(None) is None


def test_first_call_returns_none_then_cached_answer_is_used():
    calls = []

    async def completion(prompt, timeout):
        calls.append(prompt)
        return 'music'

    clf = HostAppClassifier(completion=completion)
    assert clf({'name': 'Mystery.exe'}) is None  # never blocks on the model
    assert _wait(lambda: clf.cached('mystery.exe') == 'music')
    assert clf({'name': 'mystery.exe'}) == 'music'
    assert len(calls) == 1
    assert 'mystery.exe' in calls[0]


def test_failure_enters_cooldown_and_is_not_retried_immediately():
    calls = []
    now = [1000.0]

    async def completion(prompt, timeout):
        calls.append(1)
        raise RuntimeError('provider down')

    clf = HostAppClassifier(completion=completion, clock=lambda: now[0])
    clf({'name': 'x.exe'})
    assert _wait(lambda: len(calls) == 1 and not clf._pending)
    clf({'name': 'x.exe'})
    time.sleep(0.05)
    assert len(calls) == 1  # still inside cooldown
    now[0] += host_llm.FAILURE_COOLDOWN_S + 1
    clf({'name': 'x.exe'})
    assert _wait(lambda: len(calls) == 2)


def test_invalid_answer_is_treated_as_failure():
    async def completion(prompt, timeout):
        return 'banana'

    clf = HostAppClassifier(completion=completion)
    clf({'name': 'y.exe'})
    assert _wait(lambda: not clf._pending)
    assert clf.cached('y.exe') is None


def test_empty_name_never_calls_model():
    def completion(prompt, timeout):
        raise AssertionError('must not call')

    assert HostAppClassifier(completion=completion)({'name': ''}) is None


class _FakeModels:
    """Stands in for the host's ``ctx.models`` (Plugin API gateway)."""

    def __init__(self, answer=None, error=None):
        self.answer, self.error, self.requests, self.closed = answer, error, [], 0

    async def get_client(self):
        models = self

        class _Completions:
            async def create(self, **kwargs):
                models.requests.append(kwargs)
                if models.error:
                    raise models.error

                class _Msg:
                    content = models.answer

                class _Choice:
                    message = _Msg()

                class _Resp:
                    choices = [_Choice()]
                return _Resp()

        class _Chat:
            completions = _Completions()

        class _Client:
            chat = _Chat()
        return _Client()

    async def aclose(self):
        self.closed += 1


def test_plugin_api_is_asked_first_with_the_declared_usage(monkeypatch):
    async def host(prompt, timeout):
        raise AssertionError('host config must not be used when the Plugin API answered')

    monkeypatch.setattr(host_llm, '_host_completion', host)
    models = _FakeModels(answer='video')
    clf = HostAppClassifier(models=lambda: models)
    clf({'name': 'potplayer.exe'})
    assert _wait(lambda: clf.cached('potplayer.exe') == 'video')
    assert models.requests[0]['model'] == host_llm.PLUGIN_API_USAGE
    assert models.closed == 1


def test_unbound_plugin_api_usage_falls_back_to_host_config(monkeypatch):
    async def host(prompt, timeout):
        return 'music'

    monkeypatch.setattr(host_llm, '_host_completion', host)
    models = _FakeModels(error=RuntimeError('usage not bound'))
    clf = HostAppClassifier(models=lambda: models)
    clf({'name': 'foobar2000.exe'})
    assert _wait(lambda: clf.cached('foobar2000.exe') == 'music')


def test_host_without_plugin_api_uses_host_config(monkeypatch):
    async def host(prompt, timeout):
        return 'other'

    monkeypatch.setattr(host_llm, '_host_completion', host)
    clf = HostAppClassifier(models=lambda: None)
    clf({'name': 'game.exe'})
    assert _wait(lambda: clf.cached('game.exe') == 'other')
