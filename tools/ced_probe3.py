import io, sys, glob
sys.path.insert(0, r'F:\DSH工作区\推理引擎\tools')
import gguf_parse as gp

files = sorted(glob.glob(r'D:\dsv41-gsq\*.gguf'))
out = r'F:\DSH工作区\推理引擎\docs\_ced_tensors.txt'
buf = []

for f in files:
    gf = gp.parse_header(f)
    names = [t.name for t in gf.tensors]
    buf.append(f'=== {f.split(chr(92))[-1]}  张量 {len(names)}')
    for n in names[:12]:
        buf.append('    ' + n)
    buf.append('')

# 统计所有分片里的层号与 attention 张量后缀
allnames = []
for f in files:
    gf = gp.parse_header(f)
    allnames += [t.name for t in gf.tensors]

buf.append(f'=== 全部张量 {len(allnames)} ===')
import re
layers = sorted({int(m.group(1)) for n in allnames if (m := re.search(r'layers?\.(\d+)\.', n))})
buf.append('层号出现: ' + str(layers))

# attention 后缀集合（按层 5 和 21 比）
def suffix_set(l):
    pat = re.compile(r'(layers?\.%d\.|\.%d\.)' % (l, l))
    return sorted({n.split(str(l) + '.')[-1] for n in allnames if pat.search(n)})

for l in (5, 19, 20, 21, 25, 39):
    s = suffix_set(l)
    buf.append(f'--- layer {l}: {len(s)} 个')
    for x in s:
        buf.append('    ' + x)

io.open(out, 'w', encoding='utf-8').write('\n'.join(buf))
print('written, total tensors', len(allnames))
