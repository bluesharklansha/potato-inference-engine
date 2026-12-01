#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""gen_gguf_headers.py —— 第 1 步：照抄真实 GGUF 的头部，造出等长的全零骨架。

只做两件事：
  1. 逐分片解析真实 GGUF 的 header（magic / version / metadata KV / tensor infos）
     算出 data_start = header_end 按 general.alignment 对齐
  2. 把 [0, data_start) 原样写进新文件，然后把文件长度扩到与源文件相同

**不打洞**（打洞在 sparsify_gguf.py 里做，便于分开重跑、分开验证）。

用法：
  python gen_gguf_headers.py --src-dir <REAL_GGUF_DIR> --out-dir <OUT_DIR>
输出：
  每个分片一个同名的 .gguf（逻辑长度与源相同）+ manifest.json
"""
import argparse
import json
import os
import struct
import sys

GGUF_MAGIC = b'GGUF'
T_UINT8, T_INT8, T_UINT16, T_INT16 = 0, 1, 2, 3
T_UINT32, T_INT32, T_FLOAT32, T_BOOL = 4, 5, 6, 7
T_STRING, T_ARRAY, T_UINT64, T_INT64, T_FLOAT64 = 8, 9, 10, 11, 12
SCALAR_SIZE = {T_UINT8: 1, T_INT8: 1, T_UINT16: 2, T_INT16: 2, T_UINT32: 4,
               T_INT32: 4, T_FLOAT32: 4, T_BOOL: 1, T_UINT64: 8, T_INT64: 8,
               T_FLOAT64: 8}


class Reader:
    def __init__(self, f):
        self.f = f

    def take(self, n):
        b = self.f.read(n)
        if len(b) != n:
            raise EOFError('short read')
        return b

    def u32(self):
        return struct.unpack('<I', self.take(4))[0]

    def u64(self):
        return struct.unpack('<Q', self.take(8))[0]

    def skip_string(self):
        self.take(self.u64())


def skip_value(r, vtype):
    if vtype in SCALAR_SIZE:
        r.take(SCALAR_SIZE[vtype])
    elif vtype == T_STRING:
        r.skip_string()
    elif vtype == T_ARRAY:
        etype = r.u32()
        count = r.u64()
        for _ in range(count):
            skip_value(r, etype)
    else:
        raise ValueError('unknown gguf value type %d' % vtype)


def parse_header(path):
    with open(path, 'rb') as f:
        r = Reader(f)
        if r.take(4) != GGUF_MAGIC:
            raise ValueError('not a gguf: %s' % path)
        version = r.u32()
        n_tensors = r.u64()
        n_kv = r.u64()

        alignment = 32
        for _ in range(n_kv):
            key_len = r.u64()
            key = r.take(key_len).decode('utf-8', 'replace')
            vtype = r.u32()
            if key == 'general.alignment' and vtype == T_UINT32:
                alignment = struct.unpack('<I', r.take(4))[0]
            else:
                skip_value(r, vtype)

        for _ in range(n_tensors):
            r.skip_string()
            n_dims = r.u32()
            for _ in range(n_dims):
                r.take(8)
            r.take(4)          # type
            r.take(8)          # offset

        header_end = f.tell()
        data_start = (header_end + alignment - 1) // alignment * alignment
        return dict(version=version, n_tensors=n_tensors, n_kv=n_kv,
                    alignment=alignment, header_end=header_end,
                    data_start=data_start, logical_size=os.path.getsize(path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src-dir', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--manifest', default=None)
    args = ap.parse_args()

    src_files = sorted(f for f in os.listdir(args.src_dir) if f.endswith('.gguf'))
    if not src_files:
        print('no .gguf under', args.src_dir)
        return 1
    os.makedirs(args.out_dir, exist_ok=True)
    manifest_path = args.manifest or os.path.join(args.out_dir, 'manifest.json')

    manifest = {'src_dir': os.path.abspath(args.src_dir),
                'out_dir': os.path.abspath(args.out_dir),
                'files': []}
    total_logical = 0

    for name in src_files:
        src = os.path.join(args.src_dir, name)
        dst = os.path.join(args.out_dir, name)
        hdr = parse_header(src)

        with open(src, 'rb') as f:
            head = f.read(hdr['data_start'])
        if os.path.exists(dst):
            os.remove(dst)
        with open(dst, 'wb') as f:
            f.write(head)
            f.truncate(hdr['logical_size'])

        manifest['files'].append({
            'name': name,
            'data_start': hdr['data_start'],
            'logical_size': hdr['logical_size'],
            'n_tensors': hdr['n_tensors'],
            'n_kv': hdr['n_kv'],
            'alignment': hdr['alignment'],
        })
        total_logical += hdr['logical_size']
        print('%-62s tensors=%4d kv=%3d data_start=%8d logical=%.2f GiB'
              % (name, hdr['n_tensors'], hdr['n_kv'], hdr['data_start'],
                 hdr['logical_size'] / 2 ** 30))

    manifest['total_logical'] = total_logical
    with open(manifest_path, 'w', encoding='utf-8') as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print()
    print('total logical = %.2f GiB' % (total_logical / 2 ** 30))
    print('manifest      =', manifest_path)
    print('下一步：python sparsify_gguf.py --manifest', manifest_path)
    return 0


if __name__ == '__main__':
    sys.exit(main())
