"""逐层比对 prefill（批量）与 token（逐 token）的隐状态，定位分叉层。"""
import os, struct, glob

A = r'C:\Users\Bge\AppData\Local\Temp\abl\prefill'
C = r'C:\Users\Bge\AppData\Local\Temp\abl\token'
out = r'F:\DSH工作区\推理引擎\docs\_abl_layers.txt'
buf = []

def load(p):
    n = os.path.getsize(p) // 4
    with open(p, 'rb') as f:
        return struct.unpack(f'<{n}f', f.read())

rows = []
for l in range(40):
    pa = os.path.join(A, f'prefill_L{l:02d}.bin')
    pc = os.path.join(C, f'token_L{l:02d}.bin')
    if not (os.path.exists(pa) and os.path.exists(pc)):
        continue
    a, c = load(pa), load(pc)
    if len(a) != len(c):
        rows.append((l, float('nan'), float('nan'), -1))
        continue
    d = max(abs(x - y) for x, y in zip(a, c))
    scale = max(abs(x) for x in a) or 1.0
    na = max(abs(x) for x in a)
    nc = max(abs(x) for x in c)
    rows.append((l, d, d / scale, 0, na, nc))

buf.append('层   max|Δ|      相对Δ       |a|max     |c|max   判定')
prev_ok = True
first_bad = None
for r in rows:
    l, d, rel = r[0], r[1], r[2]
    na = r[4] if len(r) > 5 else 0.0
    nc = r[5] if len(r) > 5 else 0.0
    bad = rel > 1e-3
    if bad and first_bad is None:
        first_bad = l
    mark = '  <== 分叉' if bad and prev_ok else ('  分叉' if bad else '  ok')
    buf.append(f'{l:2d}  {d:11.4e}  {rel:10.3e}  {na:9.4f}  {nc:9.4f}{mark}')
    prev_ok = not bad

buf.append('')
buf.append(f'首个分叉层（相对差 > 1e-3）: {first_bad}')

open(out, 'w', encoding='utf-8').write('\n'.join(buf))
print('written ->', out, ' 首个分叉层:', first_bad)
