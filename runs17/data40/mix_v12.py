#!/usr/bin/env python3
"""Mix v12 for stable3: mix v11 plus nemohq40 (Nemotron-CC-v2.1 High-Quality organic web text, decontaminated) at a fixed
share, every v11 domain scaled by (1 - share). Builds reels_v12 = the v11 links + a nemohq40 domain whose *.u16 files
are links to every built half (w0 and w1 of each part). Prints the expected passes over nemohq40 for the steps left.
usage: mix_v12.py <v11 env> <reels_v11 dir> <out dir> <share> <steps left>
"""
import glob, os, re, sys
env, r11, out, share, left = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), int(sys.argv[5])
mix = {a: float(b) for a, b in (x.split('=') for x in re.search(r'^KF_MIX="([^"]+)"', open(env).read(), re.M).group(1).split(','))}
s = sum(mix.values()); mix = {d: w / s * (1 - share) for d, w in mix.items()}; mix['nemohq40'] = share
reels = f'{out}/reels_v12'; os.makedirs(f'{reels}/nemohq40', exist_ok=True)
for d in os.listdir(r11):
    if not os.path.lexists(f'{reels}/{d}'): os.symlink(os.path.realpath(f'{r11}/{d}'), f'{reels}/{d}')
tok = 0
for f in sorted(glob.glob('/opt/data40/out/w*/nemohq40_p0[0-9]/part_0000.u16')):
    w, name = f.split('/')[-3], f.split('/')[-2]
    link = f'{reels}/nemohq40/{name}_{w}.u16'
    if not os.path.lexists(link): os.symlink(f, link)
    tok += os.path.getsize(f) // 2
ms = ','.join(f'{d}={w:.6f}' for d, w in sorted(mix.items(), key=lambda x: -x[1]))
open(f'{out}/mix7b65_v12.env', 'w').write(f'# mix v12 = v11 x {1 - share:.2f} + nemohq40 {share} (runs17/data40/mix_v12.py)\nKF_MIX="{ms}"\nKF_DECAY_MIX="{ms}"\n')
print(f'MIX_V12 domains {len(mix)} nemohq40 tokens {tok/1e9:.2f}B files {len(os.listdir(reels + "/nemohq40"))} '
      f'passes over {left} steps {share * left * 256 * 4096 / max(tok, 1):.2f}')
