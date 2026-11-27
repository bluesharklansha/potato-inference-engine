// diag_iq1s_dump.cpp -- 用引擎的反量化解 IQ1_S，写入文件供 Python 对照
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "dequant.hpp"
#include "linear.hpp"
#include "gguf_loader.hpp"

int main(int argc, char** argv) {
    std::vector<std::string> shards;
    for (int i = 1; i < argc; ++i) shards.push_back(argv[i]);
    if (shards.empty()) return 2;

    dsv41::GgufLoader loader;
    std::string err;
    if (!loader.open(shards, &err)) {
        std::fprintf(stderr, "open 失败: %s\n", err.c_str());
        return 1;
    }

    dsv41::QuantWeight w;
    if (!dsv41::weight_by_name(loader, "blk.0.ffn_gate_exps.weight", &w)) {
        std::fprintf(stderr, "权重未找到\n");
        return 1;
    }
    std::printf("n_in=%lld n_out=%lld type=%d row_bytes=%lld\n",
                (long long)w.n_in, (long long)w.n_out, w.type_id,
                (long long)w.row_bytes());

    // 解前 2 行（每行 5120 个）
    const int32_t rows = 2;
    std::vector<float> buf(static_cast<size_t>(w.n_in) * rows, 0.0f);
    int done = 0;
    for (int32_t r = 0; r < rows; ++r) {
        if (!dsv41::dequant_row(w, r, buf.data() + static_cast<size_t>(r) * w.n_in)) {
            std::fprintf(stderr, "dequant row %d 失败\n", r);
            break;
        }
        ++done;
    }
    std::printf("解出 %d 行\n", done);

    // 同时把原始字节也存出来，供 Python 用官方实现对照
    const int64_t rb = w.row_bytes();
    const int64_t bytes = rb * done;

    // 输出到系统临时目录（原来是硬编码的绝对路径）
    const char* td = std::getenv("TEMP");
    if (td == nullptr) td = std::getenv("TMP");
    if (td == nullptr) td = ".";
    const std::string tmpdir(td);
    FILE* f = std::fopen((tmpdir + "/iq1s_engine.bin").c_str(), "wb");
    if (f) {
        std::fwrite(buf.data(), sizeof(float),
                    static_cast<size_t>(w.n_in) * done, f);
        std::fclose(f);
        std::printf("引擎解码已写: %lld float\n",
                    (long long)(w.n_in * done));
    }

    f = std::fopen((tmpdir + "/iq1s_raw.bin").c_str(), "wb");
    if (f) {
        std::fwrite(w.data, 1, static_cast<size_t>(bytes), f);
        std::fclose(f);
        std::printf("原始字节已写: %lld bytes\n", (long long)bytes);
    }
    return 0;
}
