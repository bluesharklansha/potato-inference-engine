"""列出 GGUF 里若干层的 attention 张量名，判断 CED 需要的逐层 KV 投影是否存在。"""
import sys, os, io
sys.path.insert(0, r'F:\DSH工作区\推理引擎\tools')
import gguf_parse as gp

shard = r'D:\dsv41-gsq\DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00002-of-00004.gguf'
out = r'F:\DSH工作区\推理引擎\docs\_ced_tensors.txt'
buf = []

try:
    from gguf_parse import GgufFile  # type: ignore
    gf = GgufFile(shard)
    names = [t.name for t in gf.tensors]
except Exception:
    # 兜底：找模块里的入口
    names = None
    for attr in dir(gp):
        if 'parse' in attr.lower() or 'load' in attr.lower():
            buf.append(f'possible entry: {attr}')

if names is None:
    buf.append('无法通过 gguf_parse 读取，模块公开符号：')
    buf.append(str([a for a in dir(gp) if not a.startswith('_')]))
else:
    buf.append(f'张量总数: {len(names)}')
    # 比较 layer 5（encoder）与 layer 21/25（decoder）的 attention 张量集合
    def attn_of(l):
        return sorted(n.split('.', 3)[-1] for n in names if f'.{l}.' in n and 'attn' in n)
    for l in (5, 19, 20, 21, 25, 39):
        s = attn_of(l)
        buf.append(f'--- layer {l}: {len(s)} 个 attention 张量')
        for n in s:
            buf.append(f'    {n}')
    # 全库搜可能的 CED 名字
    for kw in ('kv_ced', 'ced', 'w_kv', 'wkv2', 'kv_proj', 'h20'):
        hit = [n for n in names if kw in n.lower()]
        buf.append(f'关键词 {kw}: {len(hit)} 个 {hit[:3]}')

io.open(out, 'w', encoding='utf-8').write('\n'.join(buf))
print('written ->', out)
