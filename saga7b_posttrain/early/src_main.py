"""Main-line SFT mix (2026-11-25): src_big.py's verified sources minus the long-context ones (those go to the separate long branch).
Short-context SFT from x24q at native theta, seq 4096. Missing files are skipped. Writes /opt/saga_loop/code/src_main.json"""
import json, os, runpy
LONG = {'lc32_mdqa', 'lc32_kv', 'r19_long', 'longalign', 'longwriter', 'longmagpie', 'chatqa2'}
g = runpy.run_path('/opt/saga_loop/code/src_big.py')            # also rewrites src_big.json (unchanged content)
src = [s for s in json.load(open('/opt/saga_loop/code/src_big.json')) if s[0] not in LONG]
json.dump(src, open('/opt/saga_loop/code/src_main.json', 'w'), indent=0)
print('SRC_MAIN', [s[0] for s in src], flush=True)
