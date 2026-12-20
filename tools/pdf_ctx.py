import io, re

src = r'F:\DSH工作区\推理引擎\docs\_techreport.txt'
out = r'F:\DSH工作区\推理引擎\docs\_ctx.txt'
t = io.open(src, encoding='utf-8', errors='ignore').read()
buf = []

def ctx(kw, before=400, after=900, limit=3):
    buf.append('=' * 70)
    buf.append(f'### 关键词: {kw}')
    low = t.lower()
    start = 0
    n = 0
    while n < limit:
        i = low.find(kw.lower(), start)
        if i < 0:
            break
        seg = t[max(0, i - before): i + after]
        seg = re.sub(r'\n{2,}', '\n', seg)
        buf.append(f'--- 位置 {i} ---')
        buf.append(seg.strip())
        buf.append('')
        start = i + 1
        n += 1

ctx('20 layers', 600, 1100, 3)
ctx('prefill', 250, 500, 4)
ctx('half', 400, 700, 2)
ctx('KV cache', 200, 500, 3)

io.open(out, 'w', encoding='utf-8').write('\n'.join(buf))
print('written', len(buf), 'blocks ->', out)
