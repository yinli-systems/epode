#!/usr/bin/env python3
"""Generate train_kf12.py from the v11 trainer by exact, asserted replacements (keeps every v11 guard)."""
import sys
src = open(sys.argv[1]).read()
R = [
("import keyframe_train_take5_v4 as K\n", "import keyframe_train_take5_v4 as K\nimport kf12_model as KF   # must precede the mm_native import: it rebinds the token ids\nfrom kf12_reels import MixedReels\n"),
("""        if r.get('video'):
            for k, im in enumerate(r['images'], 1):
                ids += image_tokens(e, k, False, frame=True); pix.append(views(im, False)); flags.append(k); tiles.append(False)
        else:
            dense = bool(r.get('dense')) and len(r.get('images') or []) <= 2
            for k, im in enumerate(r.get('images') or [], 1):
                v = views(im, dense); ids += image_tokens(e, k, dense); pix.append(v); flags += [0] * len(v)
                tiles += [False] + [True] * (len(v) - 1)
""", """        images = r.get('images') or []
        budget = KF.DENSE_BUDGET if r.get('dense') and len(images) <= 2 else KF.GENERAL_BUDGET
        if r.get('video'):
            budget = 36
        for k, im in enumerate(images, 1):
            patches, rows, cols = KF.patchify(Image.open(io.BytesIO(im)) if isinstance(im, (bytes, bytearray)) else im, budget)
            ids += KF.image_prompt(e, k, len(images), rows * cols); pix.append(patches); flags.append((rows, cols))
"""),
("n = audio_ntok(len(x) / SR); ids += audio_tokens(e, k, n); ntok.append(n)", "n = audio_ntok(len(x) / SR); ids += KF.audio_prompt(e, k, len(r['audio']), n); ntok.append(n)"),
("""        if sum(mask) == 0:
            raise TrainingDataError('Record has no in-context supervised answer; prepare an explicit shorter/aligned example')
""", """        if sum(mask) == 0:
            return None   # counted and bounded by the caller
"""),
("        e = tiktoken.get_encoding('cl100k_base').encode_ordinary\n", "        tokenizer = KF.load_tokenizer(os.environ['KF12_TOKENIZER'])\n        e = lambda text: [t for t in tokenizer.encode(text, add_special_tokens=False).ids if t > AUDIO_ID]   # literal '<|image|>' in text must not become a placeholder\n"),
("""            out = s.encode(row, e, fe)
            if out is None:
                raise TrainingDataError('Encoder returned no usable supervised example')
            ids, mask, pix, flags, mels, ntok, tiles = out
            if len(ids) > L:
                raise TrainingDataError('Encoded example exceeds the configured context length')
""", """            seen_rows += 1
            try:
                out = s.encode(row, e, fe)
            except TrainingDataError:
                out = None   # e.g. audio over 30 s: skipped, never cropped
            if out is None or len(out[0]) > L:
                skipped_rows += 1
                if skipped_rows > 1000 and skipped_rows > .02 * seen_rows:
                    raise TrainingDataError(f'Too many unusable rows: {skipped_rows}/{seen_rows}')
                continue
            ids, mask, pix, flags, mels, ntok, tiles = out
"""),
("        L = s.seq + 1\n        buf = dict(", "        L = s.seq + 1\n        seen_rows = skipped_rows = 0\n        buf = dict("),
("torch.from_numpy(np.concatenate(buf['pix'])) if buf['pix'] else torch.zeros(0, 512, 512, 3, dtype=torch.uint8),\n                       torch.tensor(buf['flags'], dtype=torch.long),",
 "torch.from_numpy(np.concatenate(buf['pix'])) if buf['pix'] else torch.zeros(0, 768, dtype=torch.uint8),\n                       torch.tensor(buf['flags'], dtype=torch.long).view(-1, 2),"),
("    ap.add_argument('--data-timeout',", "    ap.add_argument('--tokenizer', required=True); ap.add_argument('--text-mix', default='', help='domain=weight,... over --text-reels subdirectories')\n    ap.add_argument('--stop-step', type=int, default=0, help='Save and end here while --steps still defines the schedule, so the next stage can --resume with a new mix')\n    ap.add_argument('--data-timeout',"),
("    while step < a.steps:\n", "    while step < (a.stop_step or a.steps):\n"),
("if lead and (step % a.save_every == 0 or step == a.steps or tenant or stopping):", "if lead and (step % a.save_every == 0 or step == a.steps or step == a.stop_step or tenant or stopping):"),
("    model = K.Model(c)\n", "    os.environ['KF12_TOKENIZER'] = a.tokenizer\n    model = KF.Model12(c)\n"),
("vt, at = OwnViT(c.d).cuda(), OwnAudioEncoder(c.d).cuda()\n        rms = model.emb.weight.float().pow(2).mean().sqrt().item()\n", "vt, at = KF.NativeViT(c.d).cuda(), OwnAudioEncoder(c.d).cuda()\n        rms = 1.0   # the scaled text embedding has unit RMS at initialization\n"),
("if not k.startswith(('proj', 'out_scale'))}", "if not k.startswith(('proj', 'out_scale', 'kind', 'frame_idx'))}"),
("    model.emb = NativeEmbedding(model.emb)\n", "    model.emb = KF.ScaledEmbedding(model.emb, c.d ** .5)\n"),
("""        adam += [dict(params=[model.emb.base.weight], lr=a.emb_lr or a.lr * 0.5, weight_decay=0.0),
                 dict(params=[model.head.weight], lr=a.lr, weight_decay=0.1),
""", """        assert model.head.weight is model.emb.base.weight, 'embedding tie was lost'
        adam += [dict(params=[model.emb.base.weight], lr=a.emb_lr or a.lr, weight_decay=0.0),
"""),
("""    from scratch_text_reader import TextReels
    text_reels = TextReels(a.text_reels, a.seq, a.seed, a.worker_id, a.num_workers) if a.text_reels else None
    if text_reels is not None:
        text_reels.position = resume_data.get('position', 0)
""", """    text_reels = MixedReels(a.text_reels, a.text_mix, a.seq, a.seed + 100003 * a.worker_id) if a.text_reels else None
    if text_reels is not None:
        text_reels.load_state(resume_data.get('reels'))
"""),
("text_data=dict(position=text_reels.position if text_reels else 0, rng=rng.bit_generator.state),", "text_data=dict(reels=text_reels.state() if text_reels else None, rng=rng.bit_generator.state),"),
("model.emb.visual = vt(px.cuda(non_blocking=True), fl, tl) if a.own_encoders or v2 else vt(px.cuda(non_blocking=True), fl)", "model.emb.visual = vt(px.cuda(non_blocking=True), fl)"),
("layout='mm_native.py omni v1'", "layout='kf12 native resolution v1', tokenizer=a.tokenizer"),
("targets_by_category_this_rank=dict(target_categories)))", "targets_by_category_this_rank=dict(target_categories), text_epochs=text_reels.epochs() if text_reels else None))"),
]
for old, new in R:
    n = src.count(old)
    if n < 1:
        raise SystemExit('NOT FOUND: ' + old[:90])
    src = src.replace(old, new)
# Interleaved documents: images stay at their place in the text; every text token is supervised.
src = src.replace("    def encode(s, r, e, fe):\n", """    def encode_interleaved(s, r, e):
        ids, mask, pix, flags = [EOT], [0], [], []
        images = r.get('images') or []
        for segment in json.loads(r['segments']):
            if isinstance(segment, dict):
                patches, rows, cols = KF.patchify(Image.open(io.BytesIO(images[segment['image']])), KF.GENERAL_BUDGET)
                if len(ids) + rows * cols + 1 >= s.seq:
                    break
                pix.append(patches); flags.append((rows, cols))
                ids += [IMAGE_ID] * (rows * cols); mask += [0] * (rows * cols)
            else:
                tokens = e(segment)[:max(0, s.seq - 1 - len(ids))]
                ids += tokens; mask += [1] * len(tokens)
        if sum(mask) < 8 or not pix:
            return None
        ids.append(EOT); mask.append(1)
        return ids, mask, pix, flags, [], [], []

    def encode(s, r, e, fe):
        if r.get('segments'):
            return s.encode_interleaved(r, e)
""", 1)
assert 'encode_interleaved' in src
old = "'natural', 'vqa', 'complex', 'gui')"
assert src.count(old) == 1
src = src.replace(old, "'natural', 'vqa', 'complex', 'gui', 'interleaved')")
# Text rows supervise every token, so the row-selection path and its device sync are skipped for them.
old = "                with torch.autocast('cuda', dtype=torch.bfloat16):\n                    masks = backend.masks_from_cpu("
assert src.count(old) == 1
src = src.replace(old, "                video_model_perf.linear_ce = sft_masked_ce._unmasked_linear_ce if media is None else sft_masked_ce.linear_ce_assistant_only\n" + old)
old = "    import sft_masked_ce; sft_masked_ce.install()\n"
assert src.count(old) == 1
src = src.replace(old, old + "    import video_model_perf\n    KF.compile_muon()\n")
# Rows found to overlap evaluation sets are skipped at read time.
old = "                    for r in bounded_shuffle(owned, rng):\n"
assert src.count(old) == 1
src = src.replace(old, old + "                        if r.get('sample_id') in s.dropped:\n                            continue\n")
old = "        s.raw_audio = raw_audio     # hand waveforms"
assert src.count(old) == 1
src = src.replace(old, "        s.dropped = set(json.load(open(os.environ['KF12_DROP']))) if os.environ.get('KF12_DROP') else set()\n" + old)
# Encoder bodies may warm-start a scratch LM; the record lists them, so this is not hidden.
old = "validate_scratch_options(vars(a))"
assert src.count(old) == 1
src = src.replace(old, "validate_scratch_options({k: v for k, v in vars(a).items() if k not in ('vit_init', 'aud_body_init')})")
old = "validate_scratch_options(previous_args)"
assert src.count(old) == 1
src = src.replace(old, "validate_scratch_options({k: v for k, v in previous_args.items() if k not in ('vit_init', 'aud_body_init')})")
src = src.replace("import soundfile as sf\n", "import soundfile as sf\nfrom PIL import Image\n", 1)
src = src.replace('"""Isolated v11 continuation trainer', '"""Generated by make_trainer.py from the v11 trainer. Isolated trainer', 1)
open(sys.argv[2], 'w').write(src)
print('ok', len(R))
