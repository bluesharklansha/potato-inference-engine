"""读 safetensors 头部，列出张量名/形状/dtype。不加载权重本体。"""
import json, struct, glob, os, collections

files = sorted(glob.glob(r'E:\dsv41\dspark\*.safetensors'))
print(f'文件数: {len(files)}\n')

tot = 0
by_prefix = collections.Counter()
all_tensors = []

for f in files:
    with open(f, 'rb') as fh:
        n = struct.unpack('<Q', fh.read(8))[0]
        hdr = json.loads(fh.read(n).decode('utf-8'))
    meta = hdr.pop('__metadata__', None)
    print(f'== {os.path.basename(f)}  张量 {len(hdr)}  {"meta:"+str(meta) if meta else ""}')
    for name, info in hdr.items():
        shape = info['shape']; dt = info['dtype']
        cnt = 1
        for d in shape: cnt *= d
        tot += cnt
        all_tensors.append((name, dt, tuple(shape), cnt))
        pre = name.split('.')[0]
        by_prefix[pre] += cnt

print(f'\n总参数: {tot/1e9:.3f} G')

print('\n=== 按前缀汇总 ===')
for k, v in by_prefix.most_common():
    print(f'  {k:40s} {v/1e9:8.3f} G')

print('\n=== 全部张量（前 80 个）===')
for name, dt, shape, cnt in sorted(all_tensors)[:80]:
    print(f'  {name:60s} {dt:8s} {str(shape):24s} {cnt/1e6:8.2f} M')

print(f'\n总张量数: {len(all_tensors)}')
