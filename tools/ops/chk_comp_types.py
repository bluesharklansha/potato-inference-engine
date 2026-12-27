import glob
import sys

sys.path.insert(0, r'F:\DSH工作区\推理引擎-ops\tools')
import gguf_parse as gp

# NOTE: gguf_parse.parse_header 用 Path.read_bytes() 读整个 39GB 分片（disk/页缓存
# 代价极大，实测 ~100s）。这里只读前 64MB 的元数据前缀，够拿到 tensor 目录。
sufs = ('attn_compressor_kv', 'attn_compressor_gate', 'indexer.attn_k',
        'indexer.attn_q_b', 'indexer.proj', 'indexer.k_norm',
        'attn_compressor_norm')
seen = {}
PREFIX = 64 * 1024 * 1024
for f in sorted(glob.glob(r'D:\dsv41-gsq\*.gguf')):
    with open(f, 'rb') as fh:
        raw = fh.read(PREFIX)
    r = gp.Reader(raw)
    if r.take(4) != b'GGUF':
        raise SystemExit('bad magic: ' + f)
    r.u32()
    n_tensors = r.u64()
    n_kv = r.u64()
    for _ in range(n_kv):
        r.string()
        vt = r.u32()
        gp._read_value(r, vt)
    for _ in range(n_tensors):
        name = r.string()
        nd = r.u32()
        dims = tuple(r.u64() for _ in range(nd))
        tid = r.u32()
        r.u64()
        ty = gp.GGML_TYPE_NAMES.get(tid, '?%d' % tid)
        for s in sufs:
            if name.endswith(s + '.weight') and name.startswith('blk.'):
                layer = int(name.split('.')[1])
                seen.setdefault(s, []).append((layer, ty, dims))
for s in sufs:
    lst = sorted(seen.get(s, []))
    print('==', s, 'layers:', len(lst))
    for layer, ty, shape in lst[:16]:
        print('  blk', layer, ty, shape)
