import io, sys, glob, re
sys.path.insert(0, r'F:\DSH工作区\推理引擎\tools')
import gguf_parse as gp

OUT = r'F:\DSH工作区\推理引擎\docs\_ced_tensors2.txt'
buf = []
names = []
for f in sorted(glob.glob(r'D:\dsv41-gsq\*.gguf')):
    gf = gp.parse_header(f)
    names += [t.name for t in gf.tensors]

# 按层统计 compressor / indexer 相关张量
comp = {}
idx = {}
for n in names:
    m = re.match(r'blk\.(\d+)\.(attn_compressor\w*)', n)
    if m:
        comp.setdefault(int(m.group(1)), []).append(m.group(2))
    m2 = re.match(r'blk\.(\d+)\.(indexer\.\w+)', n)
    if m2:
        idx.setdefault(int(m2.group(1)), []).append(m2.group(2))

buf.append('带 attn_compressor* 的层: ' + str(sorted(comp)))
for l, v in sorted(comp.items()):
    buf.append(f'  layer {l}: {sorted(set(v))}')
buf.append('')
buf.append('带 indexer.* 的层: ' + str(sorted(idx)))
for l, v in sorted(idx.items()):
    buf.append(f'  layer {l}: {len(set(v))} 个 {sorted(set(v))[:6]}')

io.open(OUT, 'w', encoding='utf-8').write('\n'.join(buf))
print('\n'.join(buf))
