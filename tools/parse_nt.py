import io, re

p = r'C:\Users\Bge\AppData\Local\Temp\bigbatch.log'
t = io.open(p, encoding='utf-8', errors='ignore').read()

exps = [int(m.group(1)) for m in re.finditer(r'union 命中分布：(\d+) 个专家', t)]
times = [float(m.group(1)) for m in re.finditer(r'\[PF\] layer\s+\d+/40\s+([\d.]+) ms', t)]

print(f'专家数条数: {len(exps)}  层时间条数: {len(times)}')
pairs = list(zip(range(len(exps)), exps, times))
for i, e, ms in pairs[:12]:
    print(f'  layer {i:2d}: 专家 {e:4d}  时间 {ms:9.1f} ms   {ms/e:8.1f} ms/专家')
print('...')
for i, e, ms in pairs[-8:]:
    print(f'  layer {i:2d}: 专家 {e:4d}  时间 {ms:9.1f} ms   {ms/e:8.1f} ms/专家')
