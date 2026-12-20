import re, os, itertools

LOGS = {
    'a1 批量 #1': r'C:\Users\Bge\AppData\Local\Temp\abl_a1.log',
    'a2 批量 #2': r'C:\Users\Bge\AppData\Local\Temp\abl_a2.log',
    'c1 逐token #1': r'C:\Users\Bge\AppData\Local\Temp\abl_c1.log',
    'c2 逐token #2': r'C:\Users\Bge\AppData\Local\Temp\abl_c2.log',
}
OUT = r'F:\DSH工作区\推理引擎\docs\_abl_which.txt'

def parse(p):
    if not os.path.exists(p):
        return None
    t = open(p, encoding='utf-8', errors='ignore').read()
    m = re.search(r'head8=([-\d.eE+ ]+)', t)
    l = re.search(r'l2=([\d.eE+]+) argmax=(-?\d+) max=([-\d.eE+]+)', t)
    if not m or not l:
        return None
    return {
        'head8': [float(x) for x in m.group(1).split()],
        'l2': float(l.group(1)),
        'argmax': int(l.group(2)),
        'max': float(l.group(3)),
    }

got = {k: parse(v) for k, v in LOGS.items()}
lines = []
lines.append('=== 1) 四次运行的原始测量值 ===')
for k, r in got.items():
    if r is None:
        lines.append(f'  {k}: 缺失')
        continue
    lines.append(f'  {k}: argmax={r["argmax"]}  max_logit={r["max"]:.6f}  l2={r["l2"]:.4f}')
    lines.append('      head8 = ' + ' '.join(f'{x:+.6f}' for x in r['head8']))

lines.append('')
lines.append('=== 2) 逐元素差（head8，即 logits 的前 8 个原值）===')
pairs = [('a1 批量 #1', 'a2 批量 #2', '同路径、不同次运行 —— 噪声'),
         ('c1 逐token #1', 'c2 逐token #2', '同路径、不同次运行 —— 噪声'),
         ('a1 批量 #1', 'c1 逐token #1', '跨路径 —— 信号')]
for a, b, what in pairs:
    ra, rb = got.get(a), got.get(b)
    if not ra or not rb:
        lines.append(f'  {a} vs {b}: 缺失')
        continue
    d = max(abs(x - y) for x, y in zip(ra['head8'], rb['head8']))
    scale = max(abs(x) for x in ra['head8'])
    dl2 = abs(ra['l2'] - rb['l2']) / ra['l2']
    same_tok = ra['argmax'] == rb['argmax']
    lines.append(f'  {a} vs {b}  ({what})')
    lines.append(f'      head8 max|Δ| = {d:.6e}   相对 = {d/scale:.3e}')
    lines.append(f'      l2 相对差    = {dl2:.3e}')
    lines.append(f'      argmax 相同？= {same_tok}  ({ra["argmax"]} vs {rb["argmax"]})')

lines.append('')
lines.append('=== 3) 关键对照：argmax 翻转需要多大的 logit 差 ===')
lines.append('  top-1 与 top-2 的间距没直接打印，但可以从 argmax 翻转反推：')
for a, b, _ in pairs:
    ra, rb = got.get(a), got.get(b)
    if not ra or not rb:
        continue
    if ra['argmax'] != rb['argmax']:
        lines.append(f'  {a} vs {b}: argmax 不同 -> 该次运行 top-2 间距 < head8 观测到的最大差 {max(abs(x-y) for x,y in zip(ra["head8"], rb["head8"])):.2e}')
    else:
        lines.append(f'  {a} vs {b}: argmax 相同')

open(OUT, 'w', encoding='utf-8').write('\n'.join(lines))
print('\n'.join(lines))
