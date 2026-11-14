# run any script with the model port from <dir> imported first, so lm_eval17's `from modeling_epode import ...` gets it
# usage: run_port.py <port dir> <script.py> [args...]      (e.g. runs17/v8/bench_speed.py unchanged, runs17/fulleval7b.py)
import runpy, sys
sys.path.insert(0, sys.argv[1]); import modeling_epode  # noqa: F401
script = sys.argv[2]; sys.argv = [script] + sys.argv[3:]
runpy.run_path(script, run_name='__main__')
