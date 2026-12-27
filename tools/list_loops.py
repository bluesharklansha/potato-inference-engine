import io

P = r'F:\DSH工作区\推理引擎\cpp\src\transformer.cpp'
lines = io.open(P, encoding='utf-8', errors='ignore').read().split('\n')
for i, ln in enumerate(lines):
    if 'for (int32_t t = 0; t < n; ++t) {' in ln:
        ctx = lines[i-1].strip()[:60] if i > 0 else ''
        nxt = lines[i+1].strip()[:60] if i+1 < len(lines) else ''
        print(i+1, '|', ctx, '||', nxt)
