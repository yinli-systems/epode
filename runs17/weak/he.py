import json,ast,subprocess,collections,tempfile,os,random
random.seed(5)
D=[json.loads(l) for l in open('/opt/t18/avg8q/res_avg_27000/gen/humaneval.samples.jsonl')]
c=collections.Counter(); ex=collections.defaultdict(list); passed=0
for d in D:
    doc=d['doc'] if isinstance(d['doc'],dict) else json.loads(d['doc'])
    raw=(d['resps'] if not isinstance(d['resps'],str) else json.loads(d['resps']))[0][0]
    cut=raw
    for st in ('\nclass','\ndef','\n#','\nif','\nprint'):
        j=cut.find(st.replace('\\n','\n'))
    import re as _re
    mm=_re.search(r'\n(class|def|#|if|print)',raw); cut=raw[:mm.start()] if mm else raw
    code=doc['prompt']+cut
    if d['pass@1']: c['pass']+=1; continue
    body=raw
    kind=None
    try: ast.parse(code)
    except SyntaxError as e: kind='syntax_error'
    if kind is None and len(body.strip().splitlines())<=1 and ('pass' in body or body.strip()==''): kind='empty/stub'
    if kind is None:
        prog=code+'\n'+d['target']+f'\ncheck({doc["entry_point"]})\n'
        with tempfile.NamedTemporaryFile('w',suffix='.py',delete=False,dir='/opt/t18/weak') as f: f.write(prog); fn=f.name
        try:
            r=subprocess.run(['/opt/omni-tide-20261102/.venv/bin/python','-I',fn],capture_output=True,text=True,timeout=8,cwd='/tmp')
            err=r.stderr.strip().splitlines()[-1] if r.stderr.strip() else ''
            if r.returncode==0: kind='passes_here(harness?)'
            elif 'AssertionError' in err: kind='wrong_logic/edge_case(assert)'
            elif 'NameError' in err or 'ImportError' in err or 'ModuleNotFound' in err: kind='name/import_error'
            elif 'RecursionError' in err: kind='recursion'
            else: kind='runtime_error:'+err.split(':')[0][:30]
        except subprocess.TimeoutExpired: kind='timeout/infinite_loop'
        os.unlink(fn)
    # helper-call to undefined function? truncated?
    if len(raw)>=1 and not raw.rstrip().endswith(('\n',)) and raw.count('\n')>40: kind+='+long'
    c[kind]+=1; ex[kind].append((doc['task_id'],raw[:350]))
print('HumanEval r27 n=',len(D),dict(c.most_common()))
for k in ex:
    for t,r in random.sample(ex[k],min(2,len(ex[k]))): print('EX',k,t,'|',r.replace('\n','⏎')[:330])
