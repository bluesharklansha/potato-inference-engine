import io, re

P = r'F:\DSH工作区\推理引擎\cpp\src\moe_forward.cpp'
s = io.open(P, encoding='utf-8', errors='ignore').read().replace('\r\n', '\n')

START = '    // ---- CPU lane 执行它那一份任务（必须在 out 下载之后）----'
END = '    // 逐 token 比较（放在 D2H 下载和 CPU lane 累加之后，才是有效比较）：'

i = s.find(START)
j = s.find(END)
assert i >= 0 and j > i, (i, j)

NEW = '''    // ---- CPU lane 结果并回：等下载（覆盖式）完成，再加 cpu_acc ----
    //
    // CPU lane 现在与 GPU **并发**（相遇式分配：GPU 从 head 取、CPU 从 tail 取）。
    // 因为步骤 5 的 out 下载是覆盖式的，CPU 不能直接写 out_all，所以先累加到
    // cpu_acc，这里再加回去。
    if (cpu_th.joinable()) cpu_th.join();
    if (cpu_fail.load() != 0) {
        if (error) *error = "batch: CPU lane 专家计算失败";
        return false;
    }
    for (int32_t tk = 0; tk < n_tok; ++tk) {
        const int64_t off = static_cast<int64_t>(tk) * out_stride;
        for (int32_t i = 0; i < dim; ++i) {
            out_all[off + i] += cpu_acc[static_cast<size_t>(off) +
                                        static_cast<size_t>(i)];
        }
    }
    if (kTrace && n_cpu_tasks > 0) {
        std::fprintf(stderr, "[PF] cpu lane 完成（并回 out_all）\\n");
        std::fflush(stderr);
    }

'''

s = s[:i] + NEW + s[j:]
io.open(P, 'w', encoding='utf-8', newline='').write(s)
print('replaced span:', i, j)
