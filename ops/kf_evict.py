#!/usr/bin/env python3
"""Drop clean page cache for files v13 training does not use. Never changes file contents; mapped and dirty pages are left alone."""
import glob,os,sys,time
R='/opt/keyframe-v12-20261106'
keep=tuple(os.path.realpath(p)+'/' for p in glob.glob(R+'/reels13/*'))
roots=[R+'/runs13',R+'/reels',R+'/reels_f','/opt/data13','/workspace/keyframe_v12_20261106/ckpt13','/workspace/keyframe_v12_20261106/outer','/opt/verified-agent-20261107','/opt/b300-h3-vsr','/opt/omni-tide-20261102']
limit=float(sys.argv[1]) if len(sys.argv)>1 else 200
cur=lambda:int(open('/sys/fs/cgroup/memory.current').read())/2**30
t=time.time(); now=time.time(); a=cur(); n=0
for root in roots:
    for d,ds,fs in os.walk(root):
        ds[:]=[x for x in ds if x not in('.venv','venv','__pycache__')]
        if (d+'/').startswith(keep): ds[:]=[]; continue
        if time.time()-t>limit: break
        for f in fs:
            p=os.path.join(d,f)
            try:
                st=os.lstat(p)
                if not os.path.isfile(p) or os.path.islink(p) or st.st_size<(1<<24) or now-st.st_mtime<300: continue
                fd=os.open(p,os.O_RDONLY)
                try: os.posix_fadvise(fd,0,0,os.POSIX_FADV_DONTNEED); n+=1
                finally: os.close(fd)
            except OSError: pass
    print(f'{time.strftime("%H:%M:%S",time.gmtime())} {root} files={n} memory={cur():.1f}G',flush=True)
print(f'EVICT done files={n} {a:.1f}G -> {cur():.1f}G in {time.time()-t:.0f}s',flush=True)
