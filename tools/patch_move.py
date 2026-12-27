import io

P = r'F:\DSH工作区\推理引擎\cpp\src\moe_forward.cpp'
s = io.open(P, encoding='utf-8', errors='ignore').read().replace('\r\n', '\n')

START_M = '    // ---- 相遇式分配（用户定的顺序：驻留卡 -> token 共用排序 -> GPU/CPU 相遇）----'
i = s.find(START_M)
assert i >= 0
# 找到该 if 块结束：从 START_M 之后第一个 "if (kEnableS2 && n_cpu_tasks > 0) {"
j = s.find('if (kEnableS2 && n_cpu_tasks > 0) {', i)
assert j > i
# 从这个花括号开始做括号配对
k = s.find('{', j)
depth = 0
end = -1
for p in range(k, len(s)):
    if s[p] == '{':
        depth += 1
    elif s[p] == '}':
        depth -= 1
        if depth == 0:
            end = p
            break
assert end > 0
block = s[i:end + 1]
s = s[:i] + s[end + 1:]

# 找插入点：union 命中分布的 kTrace 块之后
anchor = '    for (;;) {\n        if (!kEnableS2) break;\n        const int32_t ti = take_head();'
k2 = s.find(anchor)
assert k2 > 0
s = s[:k2] + block + '\n\n' + s[k2:]
io.open(P, 'w', encoding='utf-8', newline='').write(s)
print('moved block, len', len(block))
