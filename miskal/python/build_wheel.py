"""Build the miskal wheel of one platform into wheelhouse/ (needs cargo, build==1.3.0 and wheel==0.45.1).

    python build_wheel.py                                   # macOS / Windows: this machine
    python build_wheel.py --target x86_64-apple-darwin      # macOS Intel from an Apple Silicon machine
    Linux, inside quay.io/pypa/manylinux_2_28_{x86_64,aarch64} (cargo is installed there if missing):
    docker run --rm -v "$PWD":/io -w /io/miskal/python quay.io/pypa/manylinux_2_28_x86_64 /opt/python/cp312-cp312/bin/python build_wheel.py

x86-64 Linux and Windows carry an x86-64-v2 and an x86-64-v3 (AVX2 + FMA) build of the engine, picked per CPU; the GEMM kernels pick
AVX-512 VNNI / AVX-VNNI / AVX2 at run time either way. ARM runs the engine's portable kernels."""
import argparse
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
NATIVE, ENGINE = HERE / 'src' / 'miskal' / '_native', HERE.parent
MAC = {'aarch64-apple-darwin': ('11.0', 'macosx_11_0_arm64'), 'x86_64-apple-darwin': ('10.12', 'macosx_10_12_x86_64')}


def run(*command, **kw):
    print('+', ' '.join(map(str, command)), flush=True)
    subprocess.run([str(c) for c in command], check=True, **kw)


def cargo():
    found = shutil.which('cargo') or shutil.which('cargo', path=str(Path.home() / '.cargo' / 'bin'))
    if found: return found
    if sys.platform != 'linux': raise SystemExit('cargo is not installed')
    run('sh', '-c', 'curl -sSf https://sh.rustup.rs | sh -s -- -y -q --profile minimal --default-toolchain 1.98.0')
    return str(Path.home() / '.cargo' / 'bin' / 'cargo')


def engine(target):
    """Build the library (several for x86-64) into src/miskal/_native."""
    arm = platform.machine().lower() in ('arm64', 'aarch64') if target is None else target.startswith('aarch64')
    built = {'darwin': 'liblct_engine.dylib', 'win32': 'lct_engine.dll'}.get(sys.platform, 'liblct_engine.so')
    stem, suffix = built.rsplit('.', 1)
    if arm: builds = [(built, '')]
    elif sys.platform == 'darwin': builds = [(built, '-C target-cpu=x86-64-v2')]   # one build: pre-AVX2 Intel Macs run it too
    else: builds = [(f'{stem}_{level}.{suffix}', f'-C target-cpu=x86-64-{level}') for level in ('v2', 'v3')]
    for name, flags in builds:
        if sys.platform == 'win32': flags += ' -C target-feature=+crt-static'
        out = HERE / 'build' / 'cargo' / name
        command = [cargo(), 'build', '--release', '--lib', '--manifest-path', ENGINE / 'Cargo.toml', '--target-dir', out]
        if target: command += ['--target', target]
        env = {**os.environ, 'RUSTFLAGS': flags.strip()}
        if sys.platform == 'darwin': env['MACOSX_DEPLOYMENT_TARGET'] = MAC[target or host_triple()][0]
        run(*command, env=env)
        shutil.copy(out / (target or '') / 'release' / built, NATIVE / name)
        if sys.platform == 'linux': run('strip', NATIVE / name)


def host_triple():
    return ('aarch64' if platform.machine().lower() in ('arm64', 'aarch64') else 'x86_64') + '-apple-darwin'


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--target', default=None, help='Rust target triple (macOS cross build)')
    args = p.parse_args()
    for stale in (HERE / 'build', HERE / 'dist', HERE / 'src' / 'miskal.egg-info'): shutil.rmtree(stale, ignore_errors=True)
    NATIVE.mkdir(exist_ok=True)
    for f in NATIVE.iterdir():
        if f.suffix in ('.so', '.dll', '.dylib'): f.unlink()
    engine(args.target)
    run(sys.executable, '-m', 'pip', 'install', '-q', 'build==1.3.0', 'wheel==0.45.1')
    shutil.rmtree(HERE / 'build')
    run(sys.executable, '-m', 'build', '--wheel', '--outdir', HERE / 'dist', HERE)
    wheel = next((HERE / 'dist').glob('*.whl'))
    house = HERE / 'wheelhouse'
    house.mkdir(exist_ok=True)
    if sys.platform == 'linux':
        run(sys.executable, '-m', 'pip', 'install', '-q', 'auditwheel')
        run(sys.executable, '-m', 'auditwheel', 'repair', '--plat', f'manylinux_2_28_{platform.machine()}', '-w', house, wheel)
    else:
        if sys.platform == 'darwin':
            run(sys.executable, '-m', 'wheel', 'tags', '--remove', '--platform-tag', MAC[args.target or host_triple()][1], wheel)
            wheel = next((HERE / 'dist').glob('*.whl'))
        shutil.copy(wheel, house / wheel.name)
    for stale in (HERE / 'build', HERE / 'dist', HERE / 'src' / 'miskal.egg-info'): shutil.rmtree(stale, ignore_errors=True)
    print(*sorted(house.glob('*.whl')), sep='\n')


if __name__ == '__main__':
    main()
