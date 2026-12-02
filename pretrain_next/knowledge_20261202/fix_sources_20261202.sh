cd /opt/fd1t; source code/env.sh
cp code/sources.py.bak_pre_finewiki_20261202 code/sources.py && cat /opt/pretrain_next/knowledge_20261202/sources_knowledge_append.py >> code/sources.py
$PY -c "
import sys; sys.path.insert(0,'code'); from sources import S; import ingest_hf as I
r={'text':'# 中華民國\n中華民國是一個國家。','title':'中華民國'}; print(repr(I.doc_of(S['finewiki_zh'],r)))
r={'text':'# Paris\nParis is the capital of France.','title':'Paris'}; print(repr(I.doc_of(S['finewiki_en'],r)))"
