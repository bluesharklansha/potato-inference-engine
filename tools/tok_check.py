"""从 GGUF 元数据读词表，把 ppl-zh.txt.ids 解码回文本，验证分词器是否正确。"""
import io, sys, glob
sys.path.insert(0, r'F:\DSH工作区\推理引擎\tools')
import gguf_parse as gp

OUT = r'F:\DSH工作区\推理引擎\docs\_tokenizer_check.txt'
buf = []

# 词表通常在第一个分片的元数据里
shard = r'D:\dsv41-gsq\DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00001-of-00004.gguf'
gf = gp.parse_header(shard)
md = gf.metadata
keys = [k for k in md if 'token' in k.lower()]
buf.append('词表相关键: ' + str(keys))

toks = None
for k in keys:
    v = md[k]
    if isinstance(v, list) and len(v) > 100000:
        toks = v
        buf.append(f'用 {k}：{len(v)} 个')
        break

if toks is None:
    buf.append('找不到词表数组')
else:
    ids = [int(x) for x in io.open(
        r'F:\DSH工作区\推理引擎\docs\ppl-zh.txt.ids', encoding='utf-8').read().split()]
    out = []
    for i in ids[:60]:
        s = toks[i] if 0 <= i < len(toks) else '<越界>'
        if isinstance(s, bytes):
            s = s.decode('utf-8', errors='replace')
        out.append(s)
    buf.append('')
    buf.append('前 60 个 id 解码（用 | 分隔）:')
    buf.append('  ' + '|'.join(out))
    buf.append('')
    buf.append('拼起来:')
    joined = ''.join(out)
    buf.append('  ' + joined)
    buf.append('')
    buf.append('原文本开头 60 字:')
    raw = io.open(r'F:\DSH工作区\推理引擎\docs\ppl-zh.txt', encoding='utf-8').read()
    buf.append('  ' + raw[:60])
    buf.append('')
    buf.append(f'是否与原文开头一致: {raw.startswith(joined[:20])}')

io.open(OUT, 'w', encoding='utf-8').write('\n'.join(buf))
print('written ->', OUT)
