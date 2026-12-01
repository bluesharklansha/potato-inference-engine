#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""sparsify_gguf.py —— 第 2 步：把 [data_start, EOF) 打成稀疏洞。

对每个文件：
  FSCTL_SET_SPARSE      -> 标记稀疏
  FSCTL_SET_ZERO_DATA   -> 把数据区置零（在稀疏文件里即成为洞，不占物理空间）

用法：
  python sparsify_gguf.py --manifest <OUT_DIR>/manifest.json
  python sparsify_gguf.py --manifest ... --verify-only     # 只统计，不改
"""
import argparse
import ctypes
import json
import os
import sys

k32 = ctypes.windll.kernel32
FSCTL_SET_SPARSE = 0x900C4
FSCTL_SET_ZERO_DATA = 0x980C8
GENERIC_READ, GENERIC_WRITE = 0x80000000, 0x40000000
OPEN_EXISTING = 3


def _open(path):
    h = k32.CreateFileW(ctypes.c_wchar_p(path), GENERIC_READ | GENERIC_WRITE,
                        0, None, OPEN_EXISTING, 0, None)
    if h == -1:
        raise ctypes.WinError(ctypes.get_last_error())
    return h


def set_sparse(path):
    h = _open(path)
    try:
        ret = ctypes.c_uint32(0)
        if not k32.DeviceIoControl(h, FSCTL_SET_SPARSE, None, 0, None, 0,
                                   ctypes.byref(ret), None):
            raise ctypes.WinError(ctypes.get_last_error())
    finally:
        k32.CloseHandle(h)


def zero_range(path, offset, length):
    h = _open(path)
    try:
        class Info(ctypes.Structure):
            _fields_ = [('FileOffset', ctypes.c_int64),
                        ('BeyondFinalZero', ctypes.c_int64)]
        info = Info(offset, offset + length)
        ret = ctypes.c_uint32(0)
        if not k32.DeviceIoControl(h, FSCTL_SET_ZERO_DATA, ctypes.byref(info),
                                   ctypes.sizeof(info), None, 0,
                                   ctypes.byref(ret), None):
            raise ctypes.WinError(ctypes.get_last_error())
    finally:
        k32.CloseHandle(h)


def allocated_size(path):
    fn = k32.GetCompressedFileSizeW
    fn.restype = ctypes.c_uint32
    fn.argtypes = [ctypes.c_wchar_p, ctypes.POINTER(ctypes.c_uint32)]
    hi = ctypes.c_uint32(0)
    lo = fn(path, ctypes.byref(hi))
    if lo == 0xFFFFFFFF:
        raise ctypes.WinError(ctypes.get_last_error())
    return (hi.value << 32) | lo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--verify-only', action='store_true')
    args = ap.parse_args()

    man = json.load(open(args.manifest, encoding='utf-8'))
    out_dir = man['out_dir']
    total_logical = total_alloc = 0

    for item in man['files']:
        path = os.path.join(out_dir, item['name'])
        if not os.path.exists(path):
            print('MISSING', path)
            return 2
        logical = os.path.getsize(path)
        if not args.verify_only:
            set_sparse(path)
            zero_range(path, item['data_start'], logical - item['data_start'])
        alloc = allocated_size(path)
        total_logical += logical
        total_alloc += alloc
        print('%-62s logical=%8.2f GiB  alloc=%9.3f MiB  (%.4f%%)'
              % (item['name'], logical / 2 ** 30, alloc / 2 ** 20,
                 100.0 * alloc / logical))

    print()
    print('TOTAL logical   = %.2f GiB' % (total_logical / 2 ** 30))
    print('TOTAL allocated = %.3f MiB (%.4f GiB)' % (total_alloc / 2 ** 20,
                                                     total_alloc / 2 ** 30))
    print('under 1 GiB     :', 'YES' if total_alloc < 2 ** 30 else 'NO')
    return 0 if total_alloc < 2 ** 30 else 1


if __name__ == '__main__':
    sys.exit(main())
