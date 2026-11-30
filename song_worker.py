"""Offline whole-song analysis in the plugin's own limited-thread CPython.

`music_perception_analyze_song` used to call `engine.analyze_audio` inside the
frozen N.E.K.O host, where nothing limits numpy/OpenBLAS/numba threads. Measured
on a 16.5 MiB real capture that cost 1881 MiB of commit memory in the host
process — the same mechanism that made the live music analyzer fail with
`OpenBLAS error: Memory allocation still failed`.

This worker runs the same `engine.analyze_audio` in the managed interpreter
(where `analysis_bridge` already sets `*_NUM_THREADS=1`) and returns one JSON
document on stdout. The audio file is read from the path the host already
validated; no PCM is transferred and nothing is written to disk.

Run as: python -I -S song_worker.py <VENDOR> <PLUGIN_DIR> <OPTIONS_JSON>
"""
from __future__ import annotations

import json
import pathlib
import sys
import types


def _utf8_line(stream, message: str) -> None:
    stream.buffer.write((message + '\n').encode('utf-8', errors='replace'))
    stream.buffer.flush()


def _stage(name: str) -> None:
    _utf8_line(sys.stderr, 'SONG_STAGE:' + name)


def _fail(message: str, *, exit_code: int = 2):
    _utf8_line(sys.stderr, 'SONG_WORKER_ERROR: ' + message[:1600])
    raise SystemExit(exit_code)


def main() -> None:
    _stage('worker_entered')
    if len(sys.argv) != 4:
        _fail('expected <vendor> <plugin_dir> <options-json>')
    vendor = pathlib.Path(sys.argv[1]).resolve()
    plugin_dir = pathlib.Path(sys.argv[2]).resolve()
    if not vendor.is_dir():
        _fail('isolated vendor directory does not exist')
    if not (plugin_dir / 'engine.py').is_file():
        _fail('plugin source directory is missing engine.py')
    _stage('vendor_ready')
    sys.path.insert(0, str(vendor))
    sys.path.insert(0, str(plugin_dir.parent))
    package = types.ModuleType('music_perception')
    package.__path__ = [str(plugin_dir)]
    package.__package__ = 'music_perception'
    sys.modules['music_perception'] = package

    try:
        options = json.loads(sys.argv[3])
        if not isinstance(options, dict):
            raise ValueError('options must be a JSON object')
        _stage('import_engine')
        from music_perception.engine import AudioAnalysisError, analyze_audio
    except Exception as exc:
        _fail(f'isolated import: {type(exc).__name__}: {exc}')

    path = str(options.get('path') or '')
    if not path:
        _fail('missing audio path')
    _stage('analyzing')
    try:
        report = analyze_audio(
            pathlib.Path(path),
            segment_seconds=int(options.get('segment_seconds', 10)),
            max_seconds=int(options.get('max_seconds', 900)),
            emotion_mode=str(options.get('emotion_mode', 'fast')),
            emotion_models_dir=str(options.get('emotion_models_dir', '')),
            beat_this_checkpoint=str(options.get('beat_this_checkpoint', '')),
        )
    except AudioAnalysisError as exc:
        # A user-facing, expected failure (bad file / too long): report it as a
        # clean error so the host can show the message instead of a traceback.
        _stage('user_error')
        _fail(str(exc)[:800], exit_code=3)
    except MemoryError as exc:
        _stage('out_of_memory')
        _fail('系统内存不足，整曲分析已中止：' + str(exc)[:400], exit_code=4)
    except Exception as exc:
        _stage('failed')
        _fail(f'{type(exc).__name__}: {str(exc)[:700]}')

    _stage('write_result')
    try:
        wire = json.dumps({'version': 1, 'report': report}, ensure_ascii=False,
                          allow_nan=False, separators=(',', ':')).encode('utf-8')
        sys.stdout.buffer.write(wire + b'\n')
        sys.stdout.buffer.flush()
    except Exception as exc:
        _fail(f'JSON output: {type(exc).__name__}: {exc}')


if __name__ == '__main__':
    try:
        main()
    except SystemExit:
        raise
    except Exception as exc:
        _fail(f'unexpected {type(exc).__name__}: {exc}')
