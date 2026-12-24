"""miskal models through balbal: registry and piece cutting (no model), engine library (in the wheel), and with BALBAL_TEST_MODELS=1
the downloaded miskal-en / miskal-en-lm (skipped while their Hugging Face repo cannot be read)."""
import os

import numpy as np
import pytest

from balbal import hub
from balbal.engine import Model


def test_registry():
    assert hub.resolve('miskal-en') == ('registry', 'miskal-en') == hub.resolve('erayyapagci/miskal-en') == hub.resolve('freyavoice/miskal-en')
    assert hub.resolve('miskal-en-lm') == ('registry', 'miskal-en-lm')
    assert hub.miskal_files('miskal-en') == ['miskal-en.fry', 'spm-en-1024-v1.model']
    assert hub.miskal_files('miskal-en-lm') == ['miskal-en.fry', 'spm-en-1024-v1.model', 'miskal-en-lm.tlm']
    assert hub.LICENSES['miskal-en'] == 'Apache 2.0' and set(hub.MISKAL) <= set(hub.MODELS)
    for name in hub.MISKAL:
        assert len(hub.MISKAL_REVISIONS[hub.MISKAL[name]['repo']]) == 40 and hub.MISKAL[name]['options']['preset'] in ('tr', 'en')


def test_silence_gate():
    from balbal.miskal import loud
    assert not loud(np.zeros(1600, np.float32)) and not loud(np.zeros(0, np.float32))
    assert not loud(np.full(1600, 10 ** (-70 / 20), np.float32)) and loud(np.full(1600, 10 ** (-60 / 20), np.float32))


def test_pieces():
    from balbal.miskal import pieces
    assert pieces(np.zeros(16000 * 40, np.float32)) == [(0, 16000 * 40)]
    rng = np.random.default_rng(0)
    wave = (0.1 * rng.standard_normal(16000 * 100)).astype(np.float32)
    wave[16000 * 33:16000 * 33 + 1600] = 0   # the quietest 100 ms of the first piece's range
    cut = pieces(wave)
    assert cut[0] == (0, 16000 * 33 + 800) and cut[-1][1] == len(wave)
    assert all(b == c for (_, b), (c, _) in zip(cut, cut[1:])) and all(25 * 16000 <= b - a <= 40 * 16000 for a, b in cut[:-1])


def test_engine_library(tmp_path):
    from balbal import miskal
    try:
        miskal.library()
    except OSError as error:
        pytest.skip(str(error))
    assert miskal.engine_version().count('.') == 2
    with pytest.raises(ValueError, match='miskal'):   # the engine's own message comes back
        Model('miskal-en', model_dir=tmp_path)


@pytest.fixture(scope='module', params=['miskal-en', 'miskal-en-lm'])
def miskal_model(request):
    if os.getenv('BALBAL_TEST_MODELS') != '1': pytest.skip('model test: set BALBAL_TEST_MODELS=1')
    try:
        return Model(request.param, threads=2)
    except Exception as error:   # the repository is still private, or no network
        if type(error).__name__ in ('RepositoryNotFoundError', 'GatedRepoError', 'HfHubHTTPError', 'LocalEntryNotFoundError'):
            pytest.skip(f'{request.param}: {type(error).__name__}')
        raise


@pytest.mark.model
def test_miskal_model(miskal_model, speech):
    from balbal.miskal import MiskalModel
    assert isinstance(miskal_model, MiskalModel) and miskal_model.runtime == 'miskal' and miskal_model.languages == ['en']
    for silence in (np.zeros(16000 * 3, np.float32), (3e-4 * np.random.default_rng(0).standard_normal(48000)).astype(np.float32)):
        r = miskal_model.transcribe(silence)   # below SILENCE_DB: not decoded
        assert r['text'] == '' and r['no_speech'] and r['words'] == []
    for wave in speech:
        r = miskal_model.transcribe(wave)
        assert set(r) >= {'text', 'words', 'no_speech', 'duration_seconds', 'inference_seconds', 'realtime_factor', 'model', 'runtime'}
        assert r['text'] == r['text'].lower() and r['duration_seconds'] == len(wave) / 16000
        assert miskal_model.transcribe(wave)['text'] == r['text']   # deterministic
    with pytest.raises(ValueError): miskal_model.stream('window')
    stream = miskal_model.stream()
    assert stream.accept(bytes(32000)) == []
    assert stream.finish() == [] and stream.stats['audio_seconds'] == 1
    events = list(miskal_model.transcribe_stream([wave], chunk=2., endpoint=40., max_segment=40.))
    assert ' '.join(e['text'] for e in events if e['type'] == 'final') == r['text']


def test_quiet_piece():
    from balbal.miskal import _prepare_piece, loud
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


def test_miskal_v1_cache(tmp_path, monkeypatch):
    import huggingface_hub
    revision = '44eed05c0b7c4917732d62558785f8f7bef21139'
    local = tmp_path / 'miskal-en' / revision
    local.mkdir(parents=True)
    for name in ('miskal-en.lct2', 'spm-en-1024-v1.model'):
        (local / name).touch()
    monkeypatch.setattr(huggingface_hub, 'snapshot_download', lambda **kw: pytest.fail('unexpected download'))
    assert hub.download_miskal('miskal-en', revision=revision, cache_dir=tmp_path) == local
