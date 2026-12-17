"""Segment streaming for the full-context Miskal engine, shared by both wheels."""
import math
import time

import numpy as np


class LiveStream:
    """Feed mono PCM with accept(), then finish(). Only final events enter transcript()."""

    def __init__(self, decode, sample_rate=16000, *, chunk=.32, endpoint=.5, max_segment=8., vad_db=30.):
        if not isinstance(sample_rate, (int, np.integer)) or not 1000 <= sample_rate <= 768000:
            raise ValueError('unsupported sample rate')
        self.rate = int(sample_rate)
        self.options = dict(chunk=chunk, endpoint=endpoint, max_segment=max_segment, vad_db=vad_db)
        for key, value in self.options.items():
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f'{key} must be finite and positive')
        if not .1 <= max_segment <= 40:
            raise ValueError('max_segment must be between 0.1 and 40 seconds')
        self.decode = decode
        self.step = max(1, round(chunk * self.rate))
        self.pause = round(endpoint * self.rate)
        self.frame = round(.02 * self.rate)
        self.buffer = np.empty(round(max_segment * self.rate), np.float32)
        self.start = self.size = self.quiet = 0
        self.peak = -100.
        self.previous = ''
        self.finals = []
        self.finished = False
        self.windows = self.decoded = 0
        self.elapsed = 0.

    def accept(self, audio):
        """Accept a mono float array, int16 array or little-endian int16 bytes. Return zero or more events."""
        if self.finished:
            raise RuntimeError('this stream has finished')
        if isinstance(audio, (bytes, bytearray, memoryview)):
            audio = np.frombuffer(audio, '<i2')
        x = np.asarray(audio)
        if x.ndim != 1:
            raise ValueError('expected mono audio')
        if x.dtype.kind in 'iu':
            x = x.astype(np.float32) / 32768.
        x = np.asarray(x, np.float32)
        if not np.isfinite(x).all():
            raise ValueError('non-finite audio')
        events = []
        # Process complete 20 ms frames independently of caller packet boundaries.
        while len(x):
            n = min(len(x), self.frame - self.size % self.frame, len(self.buffer) - self.size)
            self.buffer[self.size:self.size + n] = x[:n]
            self.size += n
            x = x[n:]
            if self.size == len(self.buffer):
                events.extend(self._emit(True))
            elif self.size % self.frame == 0:
                frame = self.buffer[self.size - self.frame:self.size]
                db = 10 * math.log10(float(np.square(frame, dtype=np.float64).mean()) + 1e-12)
                self.peak = max(db, self.peak - .02)
                quiet = db < max(-65., self.peak - self.options['vad_db'])
                self.quiet = self.quiet + self.frame if quiet else 0
                # Prefer a short pause near the length cap over a mid-word cut.
                near_cap = self.size >= .8 * len(self.buffer) and self.quiet >= 5 * self.frame
                if quiet and (self.quiet >= self.pause or near_cap):
                    events.extend(self._emit(True))
                elif self.size // self.step > (self.size - self.frame) // self.step:
                    events.extend(self._emit(False))
        return events

    def _emit(self, final):
        if not self.size:
            return []
        start, end = self.start / self.rate, (self.start + self.size) / self.rate
        text = ''
        if self.peak >= -65 or final:
            t = time.perf_counter()
            text = self.decode(self.buffer[:self.size], self.rate)
            self.elapsed += time.perf_counter() - t
            self.windows += 1
            self.decoded += self.size
        if final:
            self.start += self.size
            self.size = self.quiet = 0
            self.peak = -100.
            changed = bool(text or self.previous)
            self.previous = ''
            if not changed:
                return []
            if text:
                self.finals.append(text)
            return [dict(type='final', text=text, start=start, end=end, joins=False)]
        previous, self.previous = self.previous, text
        if text == previous:
            return []
        stable = []
        for a, b in zip(previous.split(), text.split()):
            if a != b:
                break
            stable.append(a)
        return [dict(type='partial', text=text, stable=' '.join(stable), start=start, audio_end=end, joins=False)]

    def finish(self):
        """Flush the remaining samples exactly once."""
        events = self._emit(True)
        self.finished = True
        return events

    def transcript(self):
        return ' '.join(self.finals)

    @property
    def stats(self):
        seconds = (self.start + self.size) / self.rate
        return dict(windows=self.windows, model_s=self.elapsed, decode_s=0., window_audio_s=self.decoded / self.rate,
                    audio_seconds=seconds, compute_rtf=self.elapsed / seconds if seconds else 0.)
