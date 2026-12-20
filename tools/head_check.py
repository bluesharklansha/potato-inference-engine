"""检查是否存在独立的 output.weight（head），还是被迫与 token_embd 绑定。"""
import io, sys, glob, os
sys.path.insert(0, r'F:\DSH工作区\推理引擎\tools')
import gguf_parse as gp

OUT = r'F:\DSH工作区\推理引擎\docs\_head_check.txt'
buf = []

for pat, label in ((r'D:\dsv41-gsq\*.gguf', 'GSQ'),
                   (r'E:\dsv41\ud-iq1s\*.gguf', 'UD')):
    buf.append(f'=== {label} ===')
    for f in sorted(glob.glob(pat)):
        try:
            gf = gp.parse_header(f)
        except Exception as e:
            buf.append(f'  {os.path.basename(f)}: {e}')
            continue
        hits = [t for t in gf.tensors
                if t.name in ('output.weight', 'output_norm.weight',
                              'token_embd.weight')]
        buf.append(f'  {os.path.basename(f)}  张量 {len(gf.tensors)}')
        for t in hits:
            buf.append(f'    {t.name:22s} {t.type_name:8s} {t.n_bytes/1e6:8.1f} MB')
        if not hits:
            buf.append('    （无 output/token_embd）')
    buf.append('')

io.open(OUT, 'w', encoding='utf-8').write('\n'.join(buf))
print('\n'.join(buf))
