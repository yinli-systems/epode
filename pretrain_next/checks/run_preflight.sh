#!/bin/bash
# CPU preflight for one training phase, called by code/launch_next.sh before the trainer starts (exit != 0 = do not start).
# usage: run_preflight.sh REELS_DIR "domain=share,..." RECIPE PHASE
set -u -o pipefail
H=$(cd "$(dirname "$0")" && pwd); PY=${PREFLIGHT_PY:-python3}
REELS=$1; MIX=$2; RECIPE=$3; PHASE=$4
TOK=$($PY -c "import json;r=json.load(open('$RECIPE'));print(r['phases']['$PHASE'].get('tokens_b',1)*1e9)")
echo "== preflight $PHASE: $(echo "$MIX" | tr ',' '\n' | wc -l | tr -d ' ') domains, $TOK tokens"
$PY $H/check_recipe.py "$RECIPE" --root "$H/.." | tail -3 || exit 1
$PY $H/check_reels_eot.py --root "$REELS" --mix "$MIX" | grep -E '^FAIL|CHECK_REELS_EOT' || exit 1
$PY $H/check_chat_tokens.py --root "$REELS" --mix "$MIX" --tokens "$TOK" | grep -E 'PROBLEM|EXPECTED|CHECK_CHAT' || exit 1
echo "== preflight $PHASE OK"
