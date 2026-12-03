// diag_dump_attn.cpp -- dump 一层的 attention 输入，供 numpy 对照
//
// 用法：由 attention_forward.cpp 在 DSV41_DUMP_ATTN=1 时把数据写到二进制文件：
//   <prefix>_q.bin     n_heads * head_dim    float32
//   <prefix>_kv.bin    total_kv * head_dim   float32
//   <prefix>_sink.bin  n_heads               float32
//   <prefix>_idx.bin   all_width             int32
//   <prefix>_o.bin     n_heads * head_dim    float32  (C++ 算出的输出)
//   <prefix>_meta.txt  文本，记录 n_heads/head_dim/total_kv/all_width/scale/compress_ratio/pos
//
// 然后由 numpy_ref_sparse_attn.py 读入，用官方 kernel.py 的逻辑重算，
// 逐元素对比 o.bin。这是唯一能确定 C++ 实现是否与官方一致的方法。
//
// 本文件不含逻辑，只是说明；实际 dump 在 attention_forward.cpp 里。
#include <cstdio>

int main() {
    std::printf("attention dump 由 DSV41_DUMP_ATTN=<prefix> 控制，在推理时写文件。\n\n");
    std::printf("用法：\n");
    std::printf("  $env:DSV41_DUMP_ATTN='F:\\\\tmp\\\\attn'\n");
    std::printf("  $env:DSV41_GPUS='1'\n");
    std::printf("  .\\build\\dsv41_e2e_test.exe <shards> --gen 1\n\n");
    std::printf("产出：\n");
    std::printf("  F:\\tmp\\attn_L00_q.bin / _kv.bin / _sink.bin / _idx.bin / _o.bin / _meta.txt\n");
    return 0;
}
