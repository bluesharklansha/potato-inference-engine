import io, sys, glob
sys.path.insert(0, r'F:\DSH工作区\推理引擎\tools')
import gguf_parse as gp

names = {}
for f in sorted(glob.glob(r'D:\dsv41-gsq\*.gguf')):
    gf = gp.parse_header(f)
    for t in gf.tensors:
        names[t.name] = t.type_name

for l in (0, 20, 39):
    row = []
    for suf in ('ffn_gate_exps', 'ffn_up_exps', 'ffn_down_exps', 'ffn_gate_shexp',
                'ffn_up_shexp', 'ffn_down_shexp', 'ffn_gate_inp'):
        k = f'blk.{l}.{suf}.weight'
        row.append(f'{suf}:{names.get(k, "-")}')
    print(f'L{l}:', '  '.join(row))
