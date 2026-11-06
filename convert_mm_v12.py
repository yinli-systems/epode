#!/usr/bin/env python3
"""Convert audited media sources into trainer shards on local disk. CPU only; inputs are read-only.

libri360    LibriSpeech train-clean-360 rows that passed the CPU audit (the v11 builder only accepts clean-100).
docci       DOCCI curated v10.1 pass_cpu_checks rows, excluding the 19 held for review (they sit in another folder).
finevision  FineVision subset rows that clear rating thresholds. Ratings are the publisher's model scores, not human review.
curated     Symlink view of kf500m_curated_v7_benchmark_safe without held sources (CoSyn).
"""
import argparse, glob, io, json, multiprocessing as mp, os, random, re, shutil

os.environ['CUDA_VISIBLE_DEVICES'] = ''
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf

Q = '/workspace/keyframe_data_quality'
SCHEMA = pa.schema([('category', pa.string()), ('task', pa.string()), ('lang', pa.string()), ('audio', pa.list_(pa.binary())),
                    ('duration', pa.float64()), ('images', pa.list_(pa.binary())), ('video', pa.bool_()), ('dense', pa.bool_()),
                    ('turns', pa.list_(pa.struct([('user', pa.string()), ('assistant', pa.string())]))),
                    ('sample_id', pa.string()), ('subset', pa.string()), ('license', pa.string())])
ASR_PROMPTS = ('Transcribe the audio.', 'Write down exactly what is said.', 'What is said in this recording? Give a verbatim transcript.')
HELD = re.compile(r'cosyn', re.I)     # SOURCE holds: wrong chart answers found in review


def row(category, task, lang, turns, sample_id, subset, license_, images=(), audio=(), duration=0., dense=False):
    return dict(category=category, task=task, lang=lang, audio=list(audio), duration=duration, images=list(images), video=False,
                dense=dense, turns=turns, sample_id=sample_id, subset=subset, license=license_)


def libri(path, spool, stats):
    rng = random.Random(path)
    for b in pq.ParquetFile(spool).iter_batches(batch_size=64, use_threads=False):
        for r in b.to_pylist():
            payload = r['audio']['bytes']; info = sf.info(io.BytesIO(payload))
            seconds = info.frames / info.samplerate
            if r['quality_decision'] != 'pass_cpu_checks' or seconds > 30:
                stats['dropped'] += 1
                continue
            text = r['text'].lower().capitalize()
            yield row('audio', 'asr', 'en', [dict(user=rng.choice(ASR_PROMPTS), assistant=text)], r['record_id'], 'librispeech_clean360', r['license'], audio=[payload], duration=seconds)


def docci(path, spool, stats):
    for b in pq.ParquetFile(spool).iter_batches(batch_size=16, use_threads=False):
        for r in b.to_pylist():
            images = [x if isinstance(x, bytes) else x['bytes'] for x in r['images']]
            turns = [dict(user=t['user'], assistant=t['assistant']) for t in r['turns']]
            yield row('general', 'caption', 'en', turns, r['record_id'], 'docci_curated_v10_1', 'CC-BY-4.0', images=images)


def finevision(path, spool, stats, minimum=dict(relevance_min=4, image_correspondence_min=4, formatting_min=4, visual_dependency_min=3)):
    subset = os.path.basename(os.path.dirname(path))
    category = PLAN.get(subset, 'general')
    dense = category in ('doc', 'chart', 'math', 'science')
    for b in pq.ParquetFile(spool).iter_batches(batch_size=16, use_threads=False):
        for r in b.to_pylist():
            stats['seen'] += 1
            if any((r.get(k) if r.get(k) is not None else -1) < v for k, v in minimum.items()):
                stats['dropped'] += 1
                continue
            images = [x['bytes'] for x in r['images']]
            turns = [dict(user=t['user'], assistant=t['assistant']) for t in r['texts'] if t['user'] is not None and (t['assistant'] or '').strip()]
            if images and turns:
                yield row(category, 'image_qa', 'en', turns, f"{subset}:{os.path.basename(path)}:{stats['seen']}", 'finevision/' + subset, 'see FineVision subset', images=images, dense=dense)


PLAN = {s: c for c, v in json.load(open(os.environ.get('KF_FV_PLAN') or os.path.join(os.path.dirname(os.path.abspath(__file__)), 'finevision_plan.json'))).items() for s in v}
READERS = dict(libri360=libri, docci=docci, finevision=finevision)


def convert(job):
    kind, path, out = job
    name = re.sub(r'[^A-Za-z0-9_.-]', '_', '-'.join(path.split('/')[-2:])).replace('.parquet', '')
    target = f'{out}/shards/{PLAN.get(path.split("/")[-2], "general") if kind == "finevision" else kind}-{name}.parquet'
    if os.path.exists(target):
        return 0, 0
    remote = path.startswith('/workspace')
    spool = f'{out}/.spool-{os.getpid()}.parquet' if remote else path
    if remote:
        shutil.copyfile(path, spool)
    stats = dict(dropped=0, seen=0)
    rows = list(READERS[kind](path, spool, stats))
    if remote:
        os.remove(spool)
    if rows:
        partial = target + '.part'
        pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), partial, compression='zstd', compression_level=3, row_group_size=32)
        os.replace(partial, target)
    if os.environ.get('KF_DELETE_LOCAL_RAW') and ('/raw/finevision/' in path or '/raw/fv2/' in path):
        os.remove(path)    # pinned public download, reproducible; frees the disk as conversion proceeds
    return len(rows), stats['dropped']


def curated(out):
    root = '/opt/omni-tide-20261102/data/kf500m_curated_v7_benchmark_safe'
    os.makedirs(f'{out}/shards', exist_ok=True)
    kept = held = 0
    for f in sorted(glob.glob(f'{root}/*/shards/*.parquet')):
        if HELD.search(os.path.basename(f)):
            held += 1
            continue
        link = f"{out}/shards/{os.path.basename(os.path.dirname(os.path.dirname(f)))}--{os.path.basename(f)}"
        if not os.path.lexists(link):
            os.symlink(os.path.realpath(f), link)
        kept += 1
    print('CURATED kept', kept, 'held_out', held, flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('kind'); ap.add_argument('--out', required=True); ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--input', default='')
    a = ap.parse_args()
    if a.out.startswith('/workspace'):
        raise SystemExit('Build on local disk')
    if a.kind == 'curated':
        return curated(a.out)
    pattern = a.input or dict(libri360=f'{Q}/quality_v11_multimodal_20261106/librispeech_clean360/candidates/pass_cpu_checks/*.parquet',
                              docci=f'{Q}/quality_v10_multimodal_20261106/docci_official_curated_v10_1/records/pass_cpu_checks/*.parquet',
                              finevision='/opt/omni-tide-20261102/data/hf_quality/HuggingFaceM4__FineVision/densefusion_1m/*.parquet')[a.kind]
    os.makedirs(f'{a.out}/shards', exist_ok=True)
    jobs = [(a.kind, p, a.out) for p in sorted(glob.glob(pattern))]
    with mp.Pool(a.workers) as pool:
        done = pool.map(convert, jobs, chunksize=1)
    report = dict(kind=a.kind, inputs=len(jobs), rows=sum(x for x, _ in done), dropped=sum(y for _, y in done), training_approved=False)
    json.dump(report, open(f'{a.out}/COMPLETE.json', 'w')); print('COMPLETE', report, flush=True)


if __name__ == '__main__':
    main()
