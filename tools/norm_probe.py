"""直接从 GGUF 读 norm 权重，核对量级（不经过引擎）。"""
import io, sys, struct, glob, math
sys.path.insert(0, r'F:\DSH工作区\推理引擎\tools')
import gguf_parse as gp

OUT = r'F:\DSH工作区\推理引擎\docs\_norm_weights.txt'
buf = []

# 找到含 blk.0.attn_norm.weight 的分片
files = sorted(glob.glob(r'D:\dsv41-gsq\*.gguf'))
target = None
info = None
for f in files:
    gf = gp.parse_header(f)
    for t in gf.tensors:
        if t.name in ('blk.0.attn_norm.weight', 'blk.0.ffn_norm.weight',
                      'blk.0.attn_kv_a_norm.weight', 'output_norm.weight'):
            buf.append(f'{t.name:32s} {t.type_name:8s} dims={getattr(t, "dims", "?")} '
                       f'n_bytes={t.n_bytes}')
    names = {t.name: t for t in gf.tensors}
    if 'blk.0.attn_norm.weight' in names:
        target, info = f, names['blk.0.attn_norm.weight']
        break

if target is None:
    buf.append('找不到 blk.0.attn_norm.weight')
else:
    buf.append('')
    buf.append(f'读自: {target}')
    # BF16: 2 字节/元素
    gf = gp.parse_header(target)
    with open(target, 'rb') as fh:
        fh.seek(gf.data_start + info.offset)
        n = info.n_elements
        raw = fh.read(n * 2)
    vals = []
    for i in range(n):
        u = struct.unpack('<H', raw[2*i:2*i+2])[0]
        f = struct.unpack('<f', struct.pack('<I', u << 16))[0]
        vals.append(f)
    def stats(v, lbl):
        mn, mx = min(v), max(v)
        mean = sum(v)/len(v)
        ss = sum(x*x for x in v)/len(v)
        buf.append(f'  {lbl}: n={len(v)} mean={mean:.6f} rms={math.sqrt(ss):.6f} '
                   f'min={mn:.6f} max={mx:.6f}')
        buf.append(f'    前 8 个: ' + ' '.join(f'{x:.6f}' for x in v[:8]))
    stats(vals, 'attn_norm.weight (BF16, 按 2 字节解码)')

io.open(OUT, 'w', encoding='utf-8').write('\n'.join(buf))
print('\n'.join(buf))
