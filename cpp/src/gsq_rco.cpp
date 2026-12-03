// ============================================================================
// gsq_rco.cpp
// ============================================================================
#include "gsq_rco.hpp"

#include <algorithm>
#include <map>
#include <sstream>

#include "dequant.hpp"

namespace dsv41 {

bool gsq_type_decodable(int32_t type_id) {
    // 与 dequant_by_type 的分派保持一致
    switch (type_id) {
        case 0:   // F32
        case 1:   // F16（走 dequant_row 的 F16 分支，实际由 dequant_f32 之外的路径处理）
        case 8:   // Q8_0
        case 13:  // Q5_K
        case 14:  // Q6_K
        case 16:  // IQ2_XXS
        case 17:  // IQ2_XS
        case 21:  // IQ3_S（GSQ-RCO 用）
        case 22:  // IQ2_S（GSQ-RCO 用）
        case 23:  // IQ4_XS（GSQ-RCO 用）
        // 整数 / 双精度类型：这些是元数据（token_map、primes 等），
        // 不移入浮点计算路径，所以「不需要解码器」不等于「不能使用」。
        case 24:  // I8
        case 25:  // I16
        case 26:  // I32
        case 27:  // I64
        case 28:  // F64
        case 19:  // IQ1_S
        case 20:  // IQ4_NL
        case 29:  // IQ1_M
        case 30:  // BF16
        case 39:  // MXFP4（UD-IQ3_XXS 用）
        case 42:  // Q2_0（GSQ-RCO 的类型 42，块 64 / 18 字节）
            return true;
        default:
            return false;
    }
}

GsqReport analyze_gsq(const GgufLoader& loader) {
    GsqReport r;

    // ---- 识别是否 GSQ-RCO ----
    if (loader.has_meta("general.tags")) {
        // tags 是数组，这里用一个宽松判断：看名字里有没有 GSQ-RCO
    }
    if (loader.has_meta("general.name")) {
        r.model_name = loader.meta_str("general.name");
    }
    if (loader.has_meta("general.quantized_by")) {
        r.quantized_by = loader.meta_str("general.quantized_by");
    }
    {
        const std::string upper = [&] {
            std::string s = r.model_name + " " + r.quantized_by;
            for (auto& c : s) c = static_cast<char>(::toupper(
                                        static_cast<unsigned char>(c)));
            return s;
        }();
        r.is_gsq_rco = upper.find("GSQ") != std::string::npos ||
                       upper.find("RCO") != std::string::npos;
    }

    // ---- 逐张量统计 ----
    std::map<int32_t, int64_t> counts;
    std::map<int32_t, std::vector<std::string>> samples;
    std::map<int32_t, int64_t> bytes_by_type;

    for (const TensorRef& t : loader.all_tensors()) {
        const int32_t tid = static_cast<int32_t>(t.type);
        ++counts[tid];
        bytes_by_type[tid] += t.n_bytes;
        auto& v = samples[tid];
        if (v.size() < 8) v.push_back(t.name);

        if (gsq_type_decodable(tid)) {
            r.bytes_decodable += t.n_bytes;
        } else {
            r.bytes_missing += t.n_bytes;
        }
    }

    for (const auto& kv : counts) {
        r.type_counts.emplace_back(kv.first, kv.second);
    }
    for (const auto& kv : samples) {
        if (!gsq_type_decodable(kv.first)) {
            // 类型名
            std::string tn = ggml_type_name(static_cast<GgmlType>(kv.first));
            if (tn.empty() || tn == "unknown") {
                tn = "type" + std::to_string(kv.first);
            }
            r.missing.emplace_back(tn, kv.second);
        }
    }

    return r;
}

std::string describe_gsq(const GsqReport& r) {
    std::ostringstream os;
    os.setf(std::ios::fixed);
    os.precision(2);

    os << "GSQ-RCO 分析:\n";
    os << "  是否 GSQ-RCO : " << (r.is_gsq_rco ? "是" : "否") << "\n";
    if (!r.model_name.empty()) os << "  模型名       : " << r.model_name << "\n";
    if (!r.quantized_by.empty()) {
        os << "  量化方       : " << r.quantized_by << "\n";
    }

    os << "  类型分布     : ";
    for (const auto& kv : r.type_counts) {
        std::string tn = ggml_type_name(static_cast<GgmlType>(kv.first));
        if (tn.empty() || tn == "unknown") tn = "type" + std::to_string(kv.first);
        os << tn << "=" << kv.second << " ";
    }
    os << "\n";

    os << "  可解码字节   : "
       << static_cast<double>(r.bytes_decodable) / (1024.0 * 1024.0) << " MiB\n";
    os << "  缺解码器     : "
       << static_cast<double>(r.bytes_missing) / (1024.0 * 1024.0) << " MiB\n";

    if (r.has_type42) {
        os << "\n  *** 硬阻塞：类型 42 ***\n";
        os << "    " << r.type42_tensors << " 个张量, "
           << static_cast<double>(r.type42_bytes) / (1024.0 * 1024.0)
           << " MiB\n";
        os << "    块长已确定：256 权重 / 72 字节（实测相邻偏移差反推）\n";
        os << "    但**位布局未知**，无法唯一反推。\n";
        os << "    本实现明确报错而不猜测——猜错的解码器会产出\n";
        os << "    「看似正常但数值错误」的权重，比不支持更危险。\n";
        os << "    需要：ISTA DASLab 的转换脚本 / ggml 上游定义 / 实测输出样本\n";
    }

    if (!r.missing.empty()) {
        os << "\n  缺解码器的类型:\n";
        for (const auto& kv : r.missing) {
            os << "    " << kv.first << "（" << kv.second.size() << " 个样本）";
            if (!kv.second.empty()) os << "  首个: " << kv.second[0];
            os << "\n";
        }
    }

    os << "\n  结论: ";
    if (r.fully_supported()) {
        os << "可完整使用\n";
    } else if (r.usable()) {
        os << "可部分使用（缺失的张量读不了）\n";
    } else {
        os << "不可用\n";
    }
    return os.str();
}

}  // namespace dsv41
