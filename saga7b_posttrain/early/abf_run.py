"""Run an eval script (fulleval7b.py / fast_mc.py) with rope_theta_global injected into the model config. It only intercepts
json.load of kf7b65_cfg.json (the file lm_eval17.build_direct reads), so each script keeps its own engine imports.
usage: ABF_THETA_G=1e6 abf_run.py SCRIPT.py [args...]"""
import sys, os, json, runpy
TG = float(os.environ.get('ABF_THETA_G', '0') or 0); _load = json.load
def load(fp, *a, **k):
    d = _load(fp, *a, **k)
    if TG and isinstance(d, dict) and str(getattr(fp, 'name', '')).endswith('kf7b65_cfg.json'):
        d = dict(d, rope_theta_global=TG); print('ABF_RUN injected rope_theta_global =', TG, flush=True)
    return d
json.load = load
script = sys.argv[1]; sys.argv = sys.argv[1:]; sys.path.insert(0, os.path.dirname(os.path.abspath(script)))
runpy.run_path(script, run_name='__main__')
