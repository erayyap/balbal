"""miskal: tiny speech recognition on the CPU (English, 5.9 MB).

    import miskal
    print(miskal.transcribe('speech.wav')['text'])

    model = miskal.load('miskal-en-lm')                  # + 1.9 MB language model
    model.transcribe(samples, sample_rate=8000)          # a NumPy waveform at any sample rate
"""
from .hub import MODELS, download  # noqa: F401
from ._stream import LiveStream  # noqa: F401
from .model import Model, engine_version, load, transcribe  # noqa: F401
from .pics import load_from_images  # noqa: F401

__version__ = '0.2.0'
