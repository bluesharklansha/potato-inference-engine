import os, struct

R = r'C:\Users\Bge\AppData\Local\Temp\abl'
OUT = r'F:\DSH工作区\推理引擎\docs\_abl_stats.txt'

def load(d, name):
    p = os.path.join(R, d, name)
    if not os.path.exists(p):
        return None
    n = os.path.getsize(p) // 4
    with open(p, 'rb') as f:
        return struct.unpack(f'<{n}f', f.read())

def diff(a, b):
    if a is None or b is None or len(a) != len(b):
        return None
    return max(abs(x - y) for x, y in zip(a, b))

rows = []
first_real = None
for l in range(40):
    fn = f'L{l:02d}.bin'
    a1, a2 = load('a1', fn), load('a2', fn)
    c1, c2 = load('c1', fn), load('c2', fn)
    noise = max(filter(None, [diff(a1, a2), diff(c1, c2)]) or [0.0])
    signal = diff(a1, c1)
    if signal is None:
        continue
    ratio = (signal / noise) if noise > 0 else float('inf')
    rows.append((l, noise, signal, ratio))
    if first_real is None and ratio > 10 and signal > 1e-3:
        first_real = l

lines = ['层   噪声(同路径两次)   信号(批量 vs 逐token)   信号/噪声   判定']
for l, noise, signal, ratio in rows:
    verdict = '真实差异' if ratio > 10 else ('噪声级' if ratio < 2 else '可疑')
    lines.append(f'{l:2d}   {noise:14.4e}   {signal:18.4e}   {ratio:9.2f}   {verdict}')
lines.append('')
lines.append(f'第一个"信号/噪声 > 10"的层: {first_real}')

open(OUT, 'w', encoding='utf-8').write('\n'.join(lines))
print('\n'.join(lines[:22]))
print('...')
print(lines[-1])
