"""ds39: DeepSeek API client for the mid39 build (2026-11-15).  Key: read from /opt/t18/secrets/deepseek.key at call
time, kept in memory only; never printed, logged, written or copied.  Spend cap: $50 total over the whole build, checked
before every request against the running ledger /opt/t18/weak/m39/ds_cost.jsonl (one line per request: time, purpose,
prompt / completion / cache-hit tokens, estimated USD).  Price assumption (conservative, deepseek-chat): $0.30 per M
input tokens (cache miss), $0.07 per M cache-hit input, $1.20 per M output tokens; the ledger stores raw token counts so
the cost can be recomputed with the real price.
usage: ds39.py smoke | cost"""
import os, sys, json, time, threading, urllib.request, urllib.error
CAP = 50.0; LEDGER = '/opt/t18/weak/m39/ds_cost.jsonl'; KEYF = '/opt/t18/secrets/deepseek.key'
P_IN, P_HIT, P_OUT = 0.30e-6, 0.07e-6, 1.20e-6
_lock = threading.Lock()
def spent():
    s = 0.0
    if os.path.exists(LEDGER):
        for l in open(LEDGER):
            try: s += json.loads(l)['usd']
            except Exception: pass
    return s
_SPENT = None
def _key():
    with open(KEYF) as f: return f.read().strip()
def chat(messages, purpose, model='deepseek-chat', temperature=0.0, max_tokens=1200, retries=6, json_mode=False):
    global _SPENT
    with _lock:
        if _SPENT is None: _SPENT = spent()
        if _SPENT >= CAP - 0.05: raise RuntimeError(f'DeepSeek spend cap reached: ${_SPENT:.2f} of ${CAP}')
    body = {'model': model, 'messages': messages, 'temperature': temperature, 'max_tokens': max_tokens}
    if json_mode: body['response_format'] = {'type': 'json_object'}
    data = json.dumps(body).encode()
    for k in range(retries):
        req = urllib.request.Request('https://api.deepseek.com/chat/completions', data=data,
                                     headers={'Content-Type': 'application/json', 'Authorization': 'Bearer ' + _key()})
        try:
            with urllib.request.urlopen(req, timeout=180) as r: out = json.loads(r.read())
            u = out.get('usage', {}); hit = u.get('prompt_cache_hit_tokens', 0); pin = u.get('prompt_tokens', 0); pout = u.get('completion_tokens', 0)
            usd = (pin - hit) * P_IN + hit * P_HIT + pout * P_OUT
            with _lock:
                _SPENT += usd
                with open(LEDGER, 'a') as f: f.write(json.dumps({'t': time.time(), 'purpose': purpose, 'in': pin, 'hit': hit, 'out': pout, 'usd': usd}) + '\n')
            return out['choices'][0]['message']['content']
        except urllib.error.HTTPError as e:
            code = e.code
            if code in (401, 402, 403): raise RuntimeError(f'DeepSeek HTTP {code} (auth / balance); stopping')
            time.sleep(min(60, 5 * (k + 1)))
        except Exception:
            time.sleep(min(60, 5 * (k + 1)))
    return None
if __name__ == '__main__':
    if sys.argv[1] == 'smoke':
        r = chat([{'role': 'user', 'content': 'Reply with exactly: OK'}], 'smoke', max_tokens=5)
        print('SMOKE reply:', repr(r), 'spent so far $%.4f' % spent())
    elif sys.argv[1] == 'cost':
        n = sum(1 for _ in open(LEDGER)) if os.path.exists(LEDGER) else 0
        print('COST requests', n, 'spent $%.4f of $%.0f' % (spent(), CAP))
