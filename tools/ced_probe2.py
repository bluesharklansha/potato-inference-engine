import io, sys
sys.path.insert(0, r'F:\DSH工作区\推理引擎\tools')
import gguf_parse as gp

shard = r'D:\dsv41-gsq\DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00002-of-00004.gguf'
out = r'F:\DSH工作区\推理引擎\docs\_ced_tensors.txt'
buf = []

gf = gp.parse_header(shard)
names = [t.name for t in gf.tensors]
buf.append(f'张量总数: {len(names)}')

def attn_of(l):
    return sorted(n for n in names if f'.{l}.' in n and 'attn' in n.lower())

for l in (5, 19, 20, 21, 25, 39):
    s = attn_of(l)
    buf.append(f'--- layer {l}: {len(s)} 个 attention 张量')
    for n in s:
        buf.append('    ' + n)

buf.append('')
buf.append('=== 全库关键词 ===')
for kw in ('kv_ced', 'ced', 'wkv', 'kv_proj', 'h20', 'share', 'cross'):
    hit = [n for n in names if kw in n.lower()]
    buf.append(f'{kw:10s} {len(hit):4d} 个  {hit[:4]}')

io.open(out, 'w', encoding='utf-8').write('\n'.join(buf))
print('written', len(names), 'tensors')
