"""No model needed: audio reading, piece cutting, the registry and the engine library of the installed wheel."""
import struct

import numpy as np
import pytest

import miskal
from miskal import hub
from miskal.audio import as_mono, parse_wav
from miskal.model import engine_version, loud, pieces


def wav(data, code, channels, rate, bits):
    fmt = struct.pack('<HHIIHH', code, channels, rate, rate * channels * bits // 8, channels * bits // 8, bits)
    body = b'fmt ' + struct.pack('<I', len(fmt)) + fmt + b'data' + struct.pack('<I', len(data)) + data
    return b'RIFF' + struct.pack('<I', len(body) + 4) + b'WAVE' + body


def test_wav_encodings():
    values = np.array([0, .5, -.5, -1], np.float32)
    encoded = {(1, 16): (values * 32768).astype('<i2').tobytes(), (1, 32): (values.astype(np.float64) * 2**31).astype('<i4').tobytes(),
               (1, 24): b''.join(int(v * 2**23).to_bytes(3, 'little', signed=True) for v in values),
               (1, 8): (values * 128 + 128).astype(np.uint8).tobytes(), (3, 32): values.astype('<f4').tobytes(),
               (3, 64): values.astype('<f8').tobytes()}
    for (code, bits), data in encoded.items():
        x, rate = parse_wav(wav(data, code, 1, 8000, bits))
        assert rate == 8000 and x.dtype == np.float32 and np.allclose(x, values, atol=1e-2), (code, bits)
    stereo, _ = parse_wav(wav(np.array([16384, 0, -16384, 0], '<i2').tobytes(), 1, 2, 16000, 16))
    assert np.allclose(stereo, [.25, -.25])
    assert parse_wav(wav(b'\0\0', 7, 1, 8000, 8)) is None and parse_wav(b'ID3 not a wav') is None


def test_arrays():
    assert np.allclose(as_mono(np.array([16384, -32768], np.int16)), [.5, -1])
    assert np.allclose(as_mono(np.array([[1., 0.], [0., -1.]])), [.5, -.5])
    with pytest.raises(ValueError): as_mono(np.zeros((2, 2, 2)))


def test_pieces_and_silence():
    assert pieces(np.zeros(16000 * 40, np.float32), 16000) == [(0, 16000 * 40)]
    wave = (0.1 * np.random.default_rng(0).standard_normal(8000 * 100)).astype(np.float32)
    wave[8000 * 33:8000 * 33 + 800] = 0
    cut = pieces(wave, 8000)
    assert cut[0] == (0, 8000 * 33 + 400) and cut[-1][1] == len(wave)
    assert all(b == c for (_, b), (c, _) in zip(cut, cut[1:])) and all(25 * 8000 <= b - a <= 40 * 8000 for a, b in cut[:-1])
    assert not loud(np.zeros(1600, np.float32)) and loud(np.full(1600, 1e-3, np.float32))


def test_registry_and_engine(tmp_path):
    assert miskal.__version__ and set(hub.MODELS) == {'miskal-en', 'miskal-en-lm'}
    assert hub.files('miskal-en') == ['miskal-en.fry', 'spm-en-1024-v1.model']
    with pytest.raises(ValueError, match='unknown model'): miskal.load('miskal-xx')
    with pytest.raises(FileNotFoundError): miskal.load('miskal-en', model_dir=tmp_path)
    assert engine_version().count('.') == 2
    for f in hub.files('miskal-en'): (tmp_path / f).write_bytes(b'not a model')
    with pytest.raises(ValueError, match='LCT2'): miskal.load('miskal-en', model_dir=tmp_path)


def test_live_boundaries():
    def decode(wave, rate):
        assert rate == 8000
        return str(len(wave)) if np.any(wave) else ''

    audio = np.r_[np.full(3200, 16384), np.zeros(1600), np.full(4111, 16384)].astype('<i2')
    def feed(n):
        stream = miskal.LiveStream(decode, 8000, chunk=.2, endpoint=.2, max_segment=.5)
        events = []
        for i in range(0, len(audio), n):
            events.extend(stream.accept(audio[i:i+n].tobytes()))
        events.extend(stream.finish())
        assert stream.transcript() == '4000 4000 911'
        assert events[-1]['end'] == len(audio) / 8000
        assert stream.finish() == []
        return events
    assert feed(79) == feed(len(audio))


def test_live_pause_and_validation():
    stream = miskal.LiveStream(lambda wave, rate: 'hello' if wave.any() else '')
    assert stream.accept([]) == []
    for bad in ([np.nan], [[1.]], b'x'):
        with pytest.raises(ValueError): stream.accept(bad)
    for options in (dict(chunk=0), dict(endpoint=-1), dict(max_segment=np.inf), dict(sample_rate=0)):
        with pytest.raises(ValueError): miskal.LiveStream(None, **options)
    events = stream.accept(np.r_[np.ones(6400), np.zeros(16000)])
    assert [e['type'] for e in events] == ['partial', 'final']
    assert events[-1]['end'] == .9
    assert stream.finish() == []


def test_quiet_piece():
    from miskal.model import _prepare_piece
    rate = 16000
    rng = np.random.default_rng(7)
    noise = rng.normal(0, 1e-4, rate).astype(np.float32)
    for quiet in (np.zeros_like(noise), noise, np.full_like(noise, 1e-4)):
        assert _prepare_piece(quiet, rate) is None
    click = np.zeros_like(noise)
    click[0] = .01
    assert _prepare_piece(click, rate) is None
    burst = np.zeros_like(noise)
    burst[rate // 4:rate // 4 + 1600] = noise[:1600] * 5
    original = burst.copy()
    rescued = _prepare_piece(burst, rate)
    assert rescued.dtype == np.float32 and loud(rescued)
    assert np.array_equal(original, burst)
    assert _prepare_piece(rescued, rate) is rescued
    assert _prepare_piece(burst * .01, rate) is None


def test_v1_cache(tmp_path, monkeypatch):
    legacy = tmp_path / hub._LEGACY_REVISION
    legacy.mkdir()
    for name in hub.files('miskal-en-lm'):
        source = legacy / name.replace('.fry', '.lct2')
        source.write_bytes(name.encode())
        monkeypatch.setitem(hub.SHA256, name, hub.sha256(source))
    monkeypatch.setattr(hub, 'fetch', lambda *args: pytest.fail('unexpected download'))
    (tmp_path / hub.REVISION).mkdir()
    (tmp_path / hub.REVISION / 'miskal-en.fry').write_bytes(b'incomplete')
    folder = hub.download('miskal-en-lm', cache_dir=tmp_path)
    assert (legacy / 'miskal-en.lct2').is_file()
    for name in hub.files('miskal-en-lm'):
        assert (folder / name).read_bytes() == name.encode()
