# run runs17/fulleval7b.py with the model port from <dir> (imported first, so lm_eval17 picks it up from sys.modules)
import runpy, sys
port = sys.argv[1]; sys.path.insert(0, port); import modeling_epode  # noqa: F401
sys.argv = ['fulleval7b.py'] + sys.argv[2:]
runpy.run_path('/opt/keyframe-v12-20261106/runs17/fulleval7b.py', run_name='__main__')
