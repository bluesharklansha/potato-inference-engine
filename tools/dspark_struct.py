"""按 mtp.<layer>.<component> 归类，统计每层专家数与非专家张量。"""
import json, struct, glob, os, collections, re

files = sorted(glob.glob(r'E:\dsv41\dspark\*.safetensors'))
tensors = {}
for f in files:
    with open(f, 'rb') as fh:
        n = struct.unpack('<Q', fh.read(8))[0]
        hdr = json.loads(fh.read(n).decode('utf-8'))
    hdr.pop('__metadata__', None)
    for k, v in hdr.items():
        tensors[k] = (v['dtype'], tuple(v['shape']))

print(f'总张量 {len(tensors)}')

layers = sorted({m.group(1) for k in tensors
                 if (m := re.match(r'mtp\.(\d+)\.', k))})
print(f'MTP 层: {layers}\n')

for L in layers:
    pre = f'mtp.{L}.'
    mine = {k[len(pre):]: v for k, v in tensors.items() if k.startswith(pre)}
    exps = sorted({int(m.group(1)) for k in mine
                   if (m := re.match(r'ffn\.experts\.(\d+)\.', k))})
    other = {k: v for k, v in mine.items() if not k.startswith('ffn.experts.')}
    print(f'== mtp.{L}: 张量 {len(mine)}, 专家 {len(exps)}'
          f'（id {min(exps) if exps else "-"}..{max(exps) if exps else "-"}）')
    for k in sorted(other):
        dt, sh = other[k]
        print(f'   {k:44s} {dt:8s} {sh}')
    # 一个专家的三个张量形状
    if exps:
        e0 = f'ffn.experts.{exps[0]}.'
        for k in sorted(mine):
            if k.startswith(e0):
                dt, sh = mine[k]
                print(f'   [expert 样本] {k:30s} {dt:8s} {sh}')
    print()

# 全库里有没有 markov / confidence / gate / shared
print('=== 关键字扫描 ===')
for kw in ('markov', 'confidence', 'gate', 'shared', 'noise', 'proj', 'head', 'embd', 'norm'):
    hit = [k for k in tensors if kw in k.lower()]
    print(f'  {kw:12s} {len(hit):4d} 个', hit[:4] if hit else '')
