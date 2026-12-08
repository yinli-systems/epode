"""Run the unchanged owner_cache v4 CPU contract test against owner_cache_backend_generic.py.

The v4 test does `from owner_cache_backend import ...`; we alias that module name to the generic file
before executing the original test source (read-only, from its original path)."""
import runpy, sys
from pathlib import Path
import owner_cache_backend_generic as G
assert Path(G.__file__).resolve().parent == Path(__file__).resolve().parent
sys.modules['owner_cache_backend'] = G
TEST = '/opt/pretrain_next/epic_owner_cache_20261129/versions/v4/test_cpu_contracts.py'
sys.argv = [TEST] + sys.argv[1:]
runpy.run_path(TEST, run_name='__main__')
