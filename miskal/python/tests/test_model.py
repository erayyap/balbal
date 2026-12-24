"""With the real models (downloads them): MISKAL_TEST_AUDIO names a WAV with English speech and MISKAL_TEST_TEXT its transcript."""
import os

import numpy as np
import pytest

import miskal
from miskal.audio import read_audio
from miskal.cli import main


@pytest.fixture(scope='module', params=['miskal-en', 'miskal-en-lm'])
def model(request):
    return miskal.load(request.param)


def test_noise_and_silence(model):
    r = model.transcribe(np.zeros(48000, np.float32))
    assert r['text'] == '' and r['no_speech']
    for n in (1, 400, 1600):
        model.transcribe(np.full(n, .1, np.float32))   # must not crash on very short input
    with pytest.raises(ValueError): model.transcribe(np.zeros(0, np.float32))


def test_speech(model, capsys, tmp_path):
    path, text = os.environ['MISKAL_TEST_AUDIO'], os.environ['MISKAL_TEST_TEXT']
    assert model.transcribe(path)['text'] == text
    wave, rate = read_audio(path)
    assert model.transcribe(wave, rate)['text'] == text
    assert main(['run', '-m', model.name, path]) == 0 and capsys.readouterr().out.strip() == text
    if model.name == 'miskal-en': assert main([path]) == 0 and capsys.readouterr().out.strip() == text
    assert main(['run', '--json', '-m', model.name, '-o', str(tmp_path), path]) == 0
    assert list(tmp_path.glob('*.json'))


def test_live(model):
    wave, rate = read_audio(os.environ['MISKAL_TEST_AUDIO'])
    stream = model.stream(rate, chunk=2., endpoint=30., max_segment=30.)
    events = []
    for i in range(0, len(wave), 1301):
        events.extend(stream.accept(wave[i:i + 1301]))
    assert events and all(e['type'] == 'partial' for e in events)
    assert stream.transcript() == ''
    assert stream.finish()[0]['text'] == stream.transcript() == os.environ['MISKAL_TEST_TEXT']
    assert stream.finish() == []
    with pytest.raises(RuntimeError): stream.accept(wave)


def test_device_selection(monkeypatch):
    monkeypatch.setenv('MISKAL_DEVICE', 'cuda:-1')
    assert miskal.load(device='cpu').device == 'cpu'
    with pytest.raises(ValueError, match='expected cpu'):
        miskal.load()


def test_old_model_dir(tmp_path):
    from shutil import copyfile
    from miskal import hub
    folder = hub.download('miskal-en')
    for name in hub.files('miskal-en'):
        copyfile(folder / name, tmp_path / name.replace('.fry', '.lct2'))
    assert miskal.load(model_dir=tmp_path).name == 'miskal-en'
    with pytest.raises(FileNotFoundError):
        miskal.load(model_dir=tmp_path, model_file=tmp_path / 'missing.fry')
