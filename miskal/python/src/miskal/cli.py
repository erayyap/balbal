"""miskal: tiny speech recognition on the CPU.

    miskal run speech.wav                        # text (also: miskal speech.wav)
    miskal run -m miskal-en-lm a.wav b.mp3       # with the language model; MP3 / M4A / video need FFmpeg
    miskal run --json -o out/ recordings/        # one JSON file per audio file in a folder
    miskal download                              # fetch the model files now
"""
import argparse
import json
from pathlib import Path
import sys

from . import __version__, hub, pics
from .model import Model, engine_version

COMMANDS = ('run', 'live', 'download', 'models', 'pics-encode', 'pics-decode')
AUDIO_SUFFIXES = {'.wav', '.wave', '.flac', '.ogg', '.oga', '.opus', '.mp3', '.m4a', '.aac', '.wma', '.amr', '.3gp', '.webm', '.mp4',
                  '.mkv', '.mov', '.avi'}


def expand(paths):
    """Files as given, folders -> their audio / video files (recursive, sorted). Returns [(file, path relative to its folder)]."""
    out = []
    for p in paths:
        if p.is_dir():
            out += [(f, f.relative_to(p)) for f in sorted(p.rglob('*')) if f.is_file() and f.suffix.lower() in AUDIO_SUFFIXES]
        else:
            out.append((p, Path(p.name)))
    return out


def run(args):
    files = expand(args.audio)
    if not files: print('miskal: no audio files found', file=sys.stderr); return 1
    suffix = '.json' if args.json else '.txt'
    targets = {f: args.output_dir / rel.with_suffix(suffix) for f, rel in files} if args.output_dir else {}
    if len(set(targets.values())) != len(targets):
        print('miskal: two inputs would write the same output file', file=sys.stderr); return 2
    model, status = Model(args.model, threads=args.threads, device=args.provider, model_dir=args.model_dir), 0
    for path, _ in files:
        try:
            result = model.transcribe(path)
        except (OSError, ValueError) as error:
            print(f'miskal: {path}: {error}', file=sys.stderr); status = 1
            continue
        line = json.dumps({'file': str(path), **result}, ensure_ascii=False) if args.json else result['text']
        if targets:
            targets[path].parent.mkdir(parents=True, exist_ok=True)
            targets[path].write_text(line + '\n', encoding='utf-8')
            print(f'miskal: {targets[path]}', file=sys.stderr, flush=True)
        else:
            print(line if args.json or len(files) == 1 else f'{path}: {line}', flush=True)
    return status


def parser():
    p = argparse.ArgumentParser(prog='miskal', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--version', action='version', version=f'miskal {__version__}')
    sub = p.add_subparsers(dest='command', required=True)
    r = sub.add_parser('run', help='transcribe audio files')
    r.add_argument('audio', type=Path, nargs='+', help='files or folders: WAV; other formats (MP3, FLAC, video, ...) through FFmpeg')
    r.add_argument('--provider', metavar='cpu|cuda[:N]', help='encoder device (CUDA requires Linux)')
    r.add_argument('--threads', '-t', type=int, default=None, help='engine threads (default: MISKAL_THREADS, else 3; miskal-en-lm: 1)')
    r.add_argument('--model-dir', type=Path, default=None, help='a local folder with the model files instead of the download')
    r.add_argument('--json', action='store_true', help='one JSON line per file (text, timings)')
    r.add_argument('--output-dir', '-o', type=Path, default=None, help='write one file per input here (folder structure kept)')
    d = sub.add_parser('download', help='download the model files without transcribing')
    live = sub.add_parser('live', help='read mono signed 16-bit little-endian PCM from stdin and print JSON events')
    live.add_argument('--sample-rate', type=int, default=16000)
    live.add_argument('--provider', metavar='cpu|cuda[:N]', help='encoder device (CUDA requires Linux)')
    for s in (r, d, live):
        s.add_argument('--model', '-m', choices=tuple(hub.MODELS), default=hub.DEFAULT_MODEL,
                       help=f'miskal-en (5.9 MB) or miskal-en-lm (7.7 MB, more accurate); default {hub.DEFAULT_MODEL}')
    sub.add_parser('models', help='list the models and the engine version')
    e = sub.add_parser('pics-encode', help='split a model file into PNG pictures')
    e.add_argument('model'); e.add_argument('-n', type=int, default=3); e.add_argument('-o', default='.')
    c = sub.add_parser('pics-decode', help='rebuild a model from pictures (paths or URLs)')
    c.add_argument('out'); c.add_argument('pictures', nargs='+')
    return p


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):   # a redirected Windows console uses a code page that lacks some letters
        if sys.platform == 'win32' and hasattr(stream, 'reconfigure'): stream.reconfigure(encoding='utf-8')
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] not in COMMANDS and not argv[0].startswith('-'): argv.insert(0, 'run')
    args = parser().parse_args(argv)
    try:
        if args.command == 'live':
            pieces = iter(lambda: sys.stdin.buffer.read(640), b'')
            for event in Model(args.model, device=args.provider).transcribe_stream(pieces, args.sample_rate):
                print(json.dumps(event), flush=True)
            return 0
        if args.command == 'run':
            missing = [str(f) for f in args.audio if not f.exists()]
            if missing: print('miskal: no such file: ' + ', '.join(missing), file=sys.stderr); return 2
            return run(args)
        if args.command == 'download':
            print(hub.download(args.model))
        elif args.command == 'models':
            for name, spec in hub.MODELS.items(): print(f'{name}\tEnglish, {spec["size"]}')
            print(f'engine {engine_version()}')
        elif args.command == 'pics-encode':
            print(*pics.encode(args.model, args.n, args.o), sep='\n')
        else:
            print(pics.decode(args.pictures, args.out))
        return 0
    except (OSError, ValueError) as error:
        print(f'miskal: {error}', file=sys.stderr); return 1
