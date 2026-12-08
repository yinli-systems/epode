"""sandbox39: run untrusted Python (a solution plus its tests) for the mid39 code build (2026-11-15).
numpy + standard library only (the venv's interpreter, -I: no user site, no cwd on sys.path), a preamble that removes
network access (socket.socket / create_connection / getaddrinfo raise) and subprocess / os.system spawning, RLIMIT_AS
3 GB, RLIMIT_CPU = timeout, RLIMIT_NPROC 64, RLIMIT_FSIZE 64 MB, a fresh temporary working directory that is deleted after
the run, a minimal environment, wall-clock timeout.  unshare -n is not permitted in this container.
usage: sandbox39.py ctl     (positive control: HumanEval+ and MBPP+ canonical solutions with their Plus tests)"""
import os, sys, subprocess, tempfile, shutil, resource, json
PY = '/opt/omni-tide-20261102/.venv/bin/python'
PRE = r'''
import socket as _s, os as _o, subprocess as _sp, builtins as _b
def _deny(*a, **k): raise PermissionError("sandbox: network / process spawning disabled")
for _n in ("socket", "create_connection", "getaddrinfo", "socketpair", "fromfd"): setattr(_s, _n, _deny)
for _n in ("system", "popen", "fork", "forkpty", "execv", "execve", "execvp", "spawnv", "spawnve", "posix_spawn", "posix_spawnp", "kill", "killpg"):
    if hasattr(_o, _n): setattr(_o, _n, _deny)
_sp.Popen = _deny; _sp.run = _deny; _sp.call = _deny; _sp.check_output = _deny; _sp.check_call = _deny
del _s, _o, _sp, _b
'''
def LIM(t):
    """the same rlimits, set by the child itself before PRE and the program (fast path, 2026-11-16): a preexec_fn forces
    a full fork() of the parent, which is very slow when the parent holds GBs of test data (rstar / spec39c spawned only
    1-15 children at a time); without it subprocess uses vfork / posix_spawn; setsid via start_new_session"""
    return ('import resource as _r\n_r.setrlimit(_r.RLIMIT_AS, (3 << 30, 3 << 30)); _r.setrlimit(_r.RLIMIT_CPU, (%d, %d))\n'
            '_r.setrlimit(_r.RLIMIT_NPROC, (64, 64)); _r.setrlimit(_r.RLIMIT_FSIZE, (64 << 20, 64 << 20))\ndel _r\n' % (t, t + 1))
def _limits(t):
    def f():
        resource.setrlimit(resource.RLIMIT_AS, (3 << 30, 3 << 30)); resource.setrlimit(resource.RLIMIT_CPU, (t, t + 1))
        resource.setrlimit(resource.RLIMIT_NPROC, (64, 64)); resource.setrlimit(resource.RLIMIT_FSIZE, (64 << 20, 64 << 20))
        os.setsid()
    return f
def run(program, timeout=10):
    d = tempfile.mkdtemp(prefix='sb39_')
    try:
        p = os.path.join(d, 'prog.py'); open(p, 'w').write(LIM(timeout) + PRE + '\n' + program)
        env = {'PATH': '/usr/bin:/bin', 'HOME': d, 'PYTHONHASHSEED': '0', 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'}
        try:
            r = subprocess.run([PY, '-I', p], cwd=d, env=env, capture_output=True, timeout=timeout, start_new_session=True)
            return r.returncode == 0, r.stderr.decode(errors='replace')[-300:]
        except subprocess.TimeoutExpired: return False, 'timeout'
    finally: shutil.rmtree(d, ignore_errors=True)
def ctl():
    os.environ.update(HF_HOME='/opt/hf17', HF_DATASETS_OFFLINE='1', HF_HUB_OFFLINE='1')
    import datasets
    from concurrent.futures import ThreadPoolExecutor
    he = datasets.load_dataset('evalplus/humanevalplus', split='test'); mb = datasets.load_dataset('evalplus/mbppplus', split='test')
    jobs = [('humaneval+', r['prompt'] + r['canonical_solution'] + '\n' + r['test'] + f"\ncheck({r['entry_point']})\n") for r in he]
    jobs += [('mbpp+', r['code'] + '\n' + r['test'] + '\n') for r in mb]
    with ThreadPoolExecutor(24) as ex: res = list(ex.map(lambda j: run(j[1], 60), jobs))
    out = {}
    for (n, _), (ok, err) in zip(jobs, res):
        o = out.setdefault(n, {'n': 0, 'pass': 0, 'fail_examples': []}); o['n'] += 1; o['pass'] += ok
        if not ok and len(o['fail_examples']) < 3: o['fail_examples'].append(err[-160:])
    neg = [run('import socket\nsocket.create_connection(("1.1.1.1", 80))\n', 10), run('import os\nos.system("true")\n', 10),
           run('x = bytearray(4 << 30)\n', 10), run('while True: pass\n', 3), run('assert 1 == 2\n', 5)]
    out['negative_controls_all_failed'] = not any(ok for ok, _ in neg)
    for n in ('humaneval+', 'mbpp+'): out[n]['pass_pct'] = round(100 * out[n]['pass'] / out[n]['n'], 2)
    print('SANDBOX39_CTL', json.dumps(out), flush=True)
if __name__ == '__main__':
    ctl()
