import os, struct

R = r'C:\Users\Bge\AppData\Local\Temp\abl'
out = r'F:\DSH工作区\推理引擎\docs\_abl_layers.txt'
buf = []

def load(p):
    n = os.path.getsize(p) // 4
    with open(p, 'rb') as f:
        return struct.unpack(f'<{n}f', f.read())

def cmp(name_a, name_b, label):
    pa = os.path.join(R, 'prefill', name_a)
    pb = os.path.join(R, 'token', name_b)
    if not (os.path.exists(pa) and os.path.exists(pb)):
        buf.append(f'{label}: 缺文件 (a={os.path.exists(pa)} b={os.path.exists(pb)})')
        return
    a, b = load(pa), load(pb)
    d = max(abs(x - y) for x, y in zip(a, b))
    scale = max(abs(x) for x in a) or 1.0
    buf.append(f'{label}: n={len(a)}  max|Δ|={d:.6e}  相对={d/scale:.3e}  '
               f'|a|max={max(abs(x) for x in a):.4f}  |b|max={max(abs(x) for x in b):.4f}  '
               f'{"逐位相同" if d == 0 else "不同"}')

# engram 注入后的隐状态
cmp('prefill_eng_L01.bin', 'token_eng_L01.bin', 'layer 1 engram 注入后')
cmp('prefill_eng_L14.bin', 'token_eng_L14.bin', 'layer 14 engram 注入后')
# 层末隐状态
cmp('prefill_L00.bin', 'token_L00.bin', 'layer 0 层末')
cmp('prefill_L01.bin', 'token_L01.bin', 'layer 1 层末')
cmp('prefill_L02.bin', 'token_L02.bin', 'layer 2 层末')
# pre_mix
cmp('prefill_pm_L00.bin', 'token_pm_L00.bin', 'layer 0 pre_mix')
cmp('prefill_pm_L01.bin', 'token_pm_L01.bin', 'layer 1 pre_mix')

open(out, 'w', encoding='utf-8').write('\n'.join(buf))
print('\n'.join(buf))
