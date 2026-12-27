import glob
import sys

sys.path.insert(0, r'F:\DSH工作区\推理引擎-ops\tools')
import gguf_parse as gp

want = {}
for f in sorted(glob.glob(r'D:\dsv41-gsq\*.gguf')):
    gf = gp.parse_header(f)
    for t in gf.tensors:
        if t.name.startswith('blk.0.') and any(
                s in t.name for s in ('attn_q_a', 'attn_q_b', 'attn_kv',
                                      'attn_output_a', 'attn_output_b')):
            want[t.name] = (t.type_name, t.shape)
for k in sorted(want):
    print(k, want[k])
