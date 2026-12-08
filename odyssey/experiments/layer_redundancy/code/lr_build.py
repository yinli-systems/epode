"""build_direct replacement so that UNCHANGED eval scripts (fulleval7b.py, fast_mc.py) can score layer-compressed models.
  ckpt = *.variant.json : {"spec": lr_common/lr_merge variant}  -> x24q with the variant applied (no training)
  ckpt = *.pt with "types" (export_student.py / train_text13_heal --save-final) -> lr_common.build_any
  anything else -> the script's own build_direct. Import after the wanted modeling_epode is in sys.modules."""
import json, os, sys
import torch
_orig = None


def install(mod):
    global _orig
    _orig = mod.build_direct
    mod.build_direct = build_direct


def build_direct(ck, cfgp):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import lr_common as C, lr_merge as LM
    if ck.endswith('.variant.json'):
        spec = json.load(open(ck))['spec']
        m = C.build_x24q()
        sp = LM.materialize(m, spec); C.apply_variant(m, sp)
        print('LR_BUILD variant', json.dumps(spec), 'blocks', len(m.blocks), 'params', C.param_count(m, sp), flush=True)
        return m
    if ck.endswith('.pt'):
        raw = torch.load(ck, map_location='cpu', weights_only=False, mmap=True)
        if isinstance(raw, dict) and raw.get('types'):
            del raw
            m = C.build_any(ck)
            print('LR_BUILD compressed', ck, 'blocks', len(m.blocks), flush=True)
            return m
    return _orig(ck, cfgp)
