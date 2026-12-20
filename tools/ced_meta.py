import io, json, sys
sys.path.insert(0, r'F:\DSH工作区\推理引擎\tools')
import gguf_parse as gp

out = r'F:\DSH工作区\推理引擎\docs\_ced_meta.txt'
buf = []

c = json.load(open(r'E:\dsv41\docs\reference\config.json'))
buf.append('=== config.json 全部键 ===')
for k in sorted(c):
    v = c[k]
    if isinstance(v, (list, dict)) and len(str(v)) > 80:
        v = str(v)[:80] + '...'
    buf.append(f'  {k} = {v}')

buf.append('')
buf.append('=== GGUF 元数据里与 layer/ced/encoder 相关的键 ===')
gf = gp.parse_header(r'D:\dsv41-gsq\DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00001-of-00004.gguf')
md = gf.metadata
hits = [k for k in md if any(t in k.lower() for t in ('layer', 'ced', 'encoder', 'decoder', 'kv', 'compress', 'index'))]
for k in sorted(hits):
    v = md[k]
    if isinstance(v, (list, dict)) and len(str(v)) > 100:
        v = str(v)[:100] + '...'
    buf.append(f'  {k} = {v}')
if not hits:
    buf.append('  （没有相关键）')
buf.append('')
buf.append(f'元数据键总数: {len(md)}')

io.open(out, 'w', encoding='utf-8').write('\n'.join(buf))
print('written')
