import io

P = r'F:\DSH工作区\推理引擎\cpp\src\transformer.cpp'
s = io.open(P, encoding='utf-8', errors='ignore').read().replace('\r\n', '\n')

if 'ced_t0' in s:
    print('已经改过'); raise SystemExit(0)

lines = s.split('\n')
targets = [1389, 1508, 1517, 1556, 1596, 1608, 1682, 1780, 1810]
for ln in targets:
    i = ln - 1
    assert 'for (int32_t t = 0; t < n; ++t) {' in lines[i], (ln, lines[i])
    lines[i] = lines[i].replace('for (int32_t t = 0; t < n; ++t) {',
                                'for (int32_t t = ced_t0; t < n; ++t) {')
s = '\n'.join(lines)

# ---- S3 批量 attention ----
OLD_B = '''            AttnBatchInputs bin;
            if (s1_ready) {
                bin.qr = h_qr.data();
                bin.q = h_q.data();
                bin.kv = h_kv.data();
            }'''
NEW_B = '''            AttnBatchInputs bin;
            if (s1_ready) {
                bin.qr = h_qr.data() + static_cast<int64_t>(ced_t0) * s1_nra;
                bin.q = h_q.data() + static_cast<int64_t>(ced_t0) * s1_nrb;
                bin.kv = h_kv.data() + static_cast<int64_t>(ced_t0) * s1_nrk;
            }'''
assert OLD_B in s
s = s.replace(OLD_B, NEW_B)

OLD_C = '''            const bool ok = attn_forward_batch(
                lw.attn, bp.attn, ab_tok.data(), n, pos0,
                &caches_[static_cast<size_t>(l)], bin, &attn_batch_ws_, &asub);'''
NEW_C = '''            const bool ok = attn_forward_batch(
                lw.attn, bp.attn, ab_tok.data() + ced_t0, ced_nt,
                pos0 + ced_t0,
                &caches_[static_cast<size_t>(l)], bin, &attn_batch_ws_, &asub);'''
assert OLD_C in s
s = s.replace(OLD_C, NEW_C)

# ---- MoE 并集调用 ----
OLD_M = '''                if (moe_forward_batch(lw.ffn, bp.ffn, in_cat.data(), dim, n,
                                      &batch_ws, out_cat.data(), dim, &me,
                                      /*include_shared=*/false)) {'''
NEW_M = '''                if (moe_forward_batch(
                        lw.ffn, bp.ffn,
                        in_cat.data() + static_cast<int64_t>(ced_t0) * dim,
                        dim, ced_nt, &batch_ws,
                        out_cat.data() + static_cast<int64_t>(ced_t0) * dim,
                        dim, &me,
                        /*include_shared=*/false)) {'''
assert OLD_M in s
s = s.replace(OLD_M, NEW_M)

# ---- 定义 ced_t0（在层体内，循环之前）----
A = '''        auto& bp = block_params_[static_cast<size_t>(l)];
        auto& lw = layers_[static_cast<size_t>(l)];
'''
i = s.find(A)
assert i > 0
INS = A + '''
        // ---- CED：decoder 层（l > L/2）prefill 只重放最后 n_win 个 token ----
        //
        // 官方 Tech Report §2.2 Causal Encoder-Decoder：
        //   * decoder 层的**全局（压缩）KV** 由 H_{L/2} 投影而来（C_l = H_{L/2}·W_l），
        //     对所有 prompt token 都便宜地得到
        //   * **滑窗 SWA** 仍按层用自己的隐状态，所以用 "Decoder SWA Bounded Replay"：
        //     只对最后 n_win 个 token 跑 decoder 层
        //   * 于是 prefill 复杂度 O(N·L) -> O(N·L/2 + n_win·L/2)
        // 边界：报告写的是 l > L/2（层 20 是边界层，仍全量跑，它是 kv_source）。
        static const bool kNoCed = std::getenv("DSV41_NO_CED") != nullptr;  // A/B 对照用
        const int32_t ced_half = p_.n_layers / 2;
        int32_t ced_t0 = 0;
        if (!kNoCed && l > ced_half) {
            ced_t0 = std::max<int32_t>(0, n - p_.window_size);
        }
        const int32_t ced_nt = n - ced_t0;
'''
s = s[:i] + INS + s[i + len(A):]

io.open(P, 'w', encoding='utf-8', newline='').write(s)
print('CED prefill patch applied')
