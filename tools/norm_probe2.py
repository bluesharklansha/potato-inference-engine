"""直接从 GGUF 读 norm 权重（F32），核对量级。"""
import io, sys, struct, glob, math
sys.path.insert(0, r'F:\DSH工作区\推理引擎\tools')
import gguf_parse as gp

OUT = r'F:\DSH工作区\推理引擎\docs\_norm_weights.txt'
buf = []
WANT = ('blk.0.attn_norm.weight', 'blk.0.ffn_norm.weight',
        'blk.0.attn_kv_a_norm.weight', 'blk.0.attn_q_a_norm.weight',
        'output_norm.weight', 'blk.0.attn_sinks.weight')

for f in sorted(glob.glob(r'D:\dsv41-gsq\*.gguf')):
    gf = gp.parse_header(f)
    found = {t.name: t for t in gf.tensors if t.name in WANT}
    if not found:
        continue
    with open(f, 'rb') as fh:
        for name in sorted(found):
            t = found[name]
            if t.type_name != 'F32':
                buf.append(f'{name:34s} {t.type_name}（跳过，只解 F32）')
                continue
            fh.seek(gf.data_start + t.offset)
            raw = fh.read(t.n_bytes)
            n = t.n_bytes // 4
            v = list(struct.unpack(f'<{n}f', raw))
            mean = sum(v) / n
            ss = sum(x * x for x in v) / n
            buf.append(f'{name:34s} n={n:6d} mean={mean:+.6f} rms={math.sqrt(ss):.6f} '
                       f'min={min(v):+.6f} max={max(v):+.6f}')
            buf.append('    前 8: ' + ' '.join(f'{x:+.6f}' for x in v[:8]))
    buf.append('')
    if len(buf) > 20:
        break

io.open(OUT, 'w', encoding='utf-8').write('\n'.join(buf))
print('\n'.join(buf))
