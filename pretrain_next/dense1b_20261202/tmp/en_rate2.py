import glob, os, time
now = time.time()
for src in ['nemotron_cc_v1_hq', 'fineweb_edu_s4', 'fineweb_edu_s4_old', 'dclm_hq']:
    done = [os.path.getmtime(f) for f in glob.glob(f'/opt/fd1t/clean/en_web/{src}/*.fdone')]
    w = lambda a, b: sum(1 for t in done if a <= now - t < b)
    left = len(glob.glob(f'/opt/fd1t/norm/en_web/{src}/*.zst'))
    print(f'{src:20s} left={left:5d} done_total={len(done):5d}  last15m={w(0,900):3d} 15-30m={w(900,1800):3d} 30-60m={w(1800,3600):3d} 1-3h={w(3600,10800):3d}')
import subprocess
print(subprocess.run("ps -eo args | grep '[f]ilter_docs.py --in' | grep -o 'stage4/[a-z_]*/[a-z_0-9]*' | sort | uniq -c", shell=True, capture_output=True, text=True).stdout)
