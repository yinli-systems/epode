#!/usr/bin/env python3
"""Post-training selection, code stage: actually run each sample's code against its tests.

The container forbids namespaces, so isolation is best-effort: an unused uid, rlimits, an empty environment, and a Python audit
hook that blocks network, subprocesses, ctypes, and any write or delete outside the scratch directory. This stops ordinary
dataset code, not a deliberate escape. Rows are kept only if every test passes.
"""
import argparse, json, multiprocessing as mp, os, resource, shutil, subprocess, sys, tempfile

RUNNER = r'''
import sys, os, json
code, tests, root = json.load(open(sys.argv[1]))
def guard(event, args):
    if event in ('socket.__new__', 'socket.connect', 'socket.bind', 'subprocess.Popen', 'os.system', 'os.exec', 'os.fork', 'os.forkpty',
                 'os.posix_spawn', 'os.spawn', 'ctypes.dlopen', 'ctypes.dlsym', 'os.kill', 'shutil.rmtree', 'os.chmod', 'os.chown'):
        raise PermissionError(event)
    if event in ('os.remove', 'os.rename', 'os.rmdir', 'os.mkdir', 'os.link', 'os.symlink', 'os.truncate'):
        if not str(args[0]).startswith(root): raise PermissionError(event)
    if event == 'open' and isinstance(args[0], (str, bytes, os.PathLike)):
        mode = args[1] if isinstance(args[1], str) else ''
        flags = args[2] if len(args) > 2 and isinstance(args[2], int) else 0
        if (any(c in mode for c in 'wax+') or flags & (os.O_WRONLY | os.O_RDWR)) and not os.path.abspath(os.fsdecode(args[0])).startswith(root):
            raise PermissionError('write outside scratch')
sys.addaudithook(guard)
scope = {'__name__': '__kf_test__'}
exec(compile(code, 'solution', 'exec'), scope)
for test in tests:
    exec(compile(test, 'test', 'exec'), scope)
print('ALL_TESTS_PASSED')
'''


def limits():
    resource.setrlimit(resource.RLIMIT_CPU, (6, 6))
    resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))
    resource.setrlimit(resource.RLIMIT_FSIZE, (1 << 22, 1 << 22))
    resource.setrlimit(resource.RLIMIT_NPROC, (64, 64))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    os.setsid()
    os.setgroups([]); os.setgid(54321); os.setuid(54321)


def run(line):
    row = json.loads(line)
    code, tests = row.get('code'), row.get('tests')
    if isinstance(tests, str):
        try:
            tests = json.loads(tests)
        except ValueError:
            tests = None
    if not code or not tests or len(tests) < 3:
        return row['uid'], 'no_tests'
    root = tempfile.mkdtemp(prefix='kfx', dir='/tmp')
    os.chmod(root, 0o777)
    spec = f'{root}/s.json'
    json.dump([code, tests, root], open(spec, 'w'))
    runner = f'{root}/r.py'
    open(runner, 'w').write(RUNNER)
    try:
        p = subprocess.run([sys.executable, '-I', '-S', runner, spec], capture_output=True, text=True, timeout=10, cwd=root, env={}, preexec_fn=limits)
        status = 'pass' if p.returncode == 0 and 'ALL_TESTS_PASSED' in p.stdout else 'fail'
    except subprocess.TimeoutExpired:
        status = 'timeout'
    finally:
        shutil.rmtree(root, ignore_errors=True)
    return row['uid'], status


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--input', required=True); ap.add_argument('--out', required=True); ap.add_argument('--workers', type=int, default=96)
    a = ap.parse_args()
    counts = {}
    with mp.Pool(a.workers) as pool, open(a.out + '.part', 'w') as sink:
        for i, (uid, status) in enumerate(pool.imap_unordered(run, open(a.input), chunksize=64)):
            counts[status] = counts.get(status, 0) + 1
            sink.write(json.dumps([uid, status]) + '\n')
            if i % 100000 == 0:
                print('EXEC', i, counts, flush=True)
    os.replace(a.out + '.part', a.out)
    print('EXEC_DONE', counts, flush=True)


if __name__ == '__main__':
    main()
