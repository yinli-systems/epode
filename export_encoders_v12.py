#!/usr/bin/env python3
"""Split the 500M run's omni.pt into encoder-body files for --vit-init / --aud-body-init. Reads only the checkpoint."""
import sys
import torch
src, out = sys.argv[1:3]
st = torch.load(src, map_location='cpu', weights_only=False)
torch.save({'vit': st['vproj']}, f'{out}/vit_body.pt')
torch.save({'enc': st['aproj']}, f'{out}/audio_body.pt')
print('vit', len(st['vproj']), 'audio', len(st['aproj']), st.get('audio_attention'))
