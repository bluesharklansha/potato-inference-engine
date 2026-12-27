import glob
import sys

sys.path.insert(0, r'F:\DSH工作区\推理引擎-ops\tools')
import gguf_parse as gp

names = {}
for f in sorted(glob.glob(r'D:\dsv41-gsq\*.gguf')):
    gf = gp.parse_header(f)
    for t in gf.tensors:
        names[t.name] = t.type_name

for suf in ('attn_q_a', 'attn_q_b', 'attn_kv', 'attn_output_a',
            'attn_output_b', 'attn_compressor_kv'):
    row = []
    for l in (0, 5, 13, 20, 26, 30, 35, 39):
        row.append(f"{l}:{names.get(f'blk.{l}.{suf}.weight', '-')}")
    print(f"{suf:18s}", ' '.join(row))
