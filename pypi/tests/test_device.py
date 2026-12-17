import numpy as np
import pytest
from balbal import engine
from balbal.decoder import prepare


def test_device(monkeypatch):
    monkeypatch.setenv('BALBAL_DEVICE', 'cuda:3')
    monkeypatch.setattr(engine, 'cuda_available', lambda: True)
    assert engine.resolve_device('cpu') == 'cpu'
    provider, opts = engine.cuda_providers(engine.resolve_device())[0]
    assert provider == 'CUDAExecutionProvider'
    assert opts['device_id'] == 3 and opts['use_tf32'] == 0
    with pytest.raises(ValueError):
        engine.resolve_device('cuda:-1')
    monkeypatch.setattr(engine, 'cuda_available', lambda: False)
    with pytest.raises(RuntimeError, match='onnxruntime-gpu'):
        engine.Model('manas', device='cuda')


@pytest.mark.parametrize('collapse', [None, .99])
def test_prepare_exact(collapse):
    x = np.random.default_rng(4).standard_normal((80, 1025)).astype(np.float32)
    x[12:27, -1] = 30
    original = x.copy()
    a = x / 1.2
    a[:, -1] += .2
    maximum = a.max(axis=1, keepdims=True)
    expected = a - (maximum + np.log(np.exp(a - maximum).sum(axis=1, keepdims=True)))
    keep = np.delete(np.arange(len(x)), np.s_[12:26]) if collapse else np.arange(len(x))
    result, indices = prepare(x, dict(temperature=1.2, blank_bias=.2, blank_collapse=collapse))
    np.testing.assert_array_equal(x, original)
    np.testing.assert_array_equal(indices, keep)
    np.testing.assert_array_equal(result, expected[keep])
