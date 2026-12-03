// ============================================================================
// gguf_loader.cpp
// ============================================================================
#include "gguf_loader.hpp"

#include <cstring>
#include <functional>
#include <algorithm>
#include <fstream>
#include <sstream>
#include <stdexcept>

#ifdef _WIN32
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace dsv41 {

namespace {

// ---- 小端读取器 ----
struct Cursor {
    const uint8_t* p;
    size_t n;
    size_t pos = 0;

    void need(size_t k) const {
        if (pos + k > n) throw std::runtime_error("GGUF 读取越界");
    }
    uint32_t u32() {
        need(4);
        uint32_t v;
        std::memcpy(&v, p + pos, 4);
        pos += 4;
        return v;
    }
    uint64_t u64() {
        need(8);
        uint64_t v;
        std::memcpy(&v, p + pos, 8);
        pos += 8;
        return v;
    }
    std::string str() {
        const uint64_t len = u64();
        need(static_cast<size_t>(len));
        std::string s(reinterpret_cast<const char*>(p + pos),
                      static_cast<size_t>(len));
        pos += static_cast<size_t>(len);
        return s;
    }
};

/// 一个元数据值。保留标量（整数/字符串）与两种数组（字符串/整数）。
///
/// 数组必须保留：tokenizer 的 tokens（129280 个字符串）与 merges
/// 都在这两类数组里。早期版本把数组直接跳过，导致无法构建 tokenizer。
struct MetaVal {
    enum Kind { Int, Str, ArrStr, ArrInt, Other } kind = Other;
    int64_t i = 0;
    std::string s;
    std::vector<std::string> arr_s;
    std::vector<int64_t> arr_i;
};

MetaVal read_meta(Cursor& c, uint32_t vtype);

void skip_meta(Cursor& c, uint32_t vtype) {
    switch (vtype) {
        case 0: case 1: case 7: c.need(1); c.pos += 1; break;
        case 2: case 3: c.need(2); c.pos += 2; break;
        case 4: case 5: case 6: c.need(4); c.pos += 4; break;
        case 10: case 11: case 12: c.need(8); c.pos += 8; break;
        case 8: { (void)c.str(); break; }
        case 9: {
            const uint32_t et = c.u32();
            const uint64_t cnt = c.u64();
            if (cnt > (1u << 24)) throw std::runtime_error("数组过长");
            for (uint64_t i = 0; i < cnt; ++i) skip_meta(c, et);
            break;
        }
        default: throw std::runtime_error("未知元数据类型");
    }
}

MetaVal read_meta(Cursor& c, uint32_t vtype) {
    MetaVal v;
    switch (vtype) {
        case 4: { v.kind = MetaVal::Int; v.i = c.u32(); break; }
        case 5: { v.kind = MetaVal::Int;
                  int32_t x; const uint32_t u = c.u32();
                  std::memcpy(&x, &u, 4); v.i = x; break; }
        case 10: { v.kind = MetaVal::Int; v.i = static_cast<int64_t>(c.u64()); break; }
        case 11: { uint64_t u = c.u64();
                   int64_t x; std::memcpy(&x, &u, 8); v.i = x; break; }
        case 8: { v.kind = MetaVal::Str; v.s = c.str(); break; }
        case 9: {
            // 数组：元素类型 + 数量 + 元素
            const uint32_t et = c.u32();
            const uint64_t cnt = c.u64();
            if (cnt > (1u << 26)) throw std::runtime_error("数组过长");
            if (et == 8) {
                v.kind = MetaVal::ArrStr;
                v.arr_s.reserve(static_cast<size_t>(cnt));
                for (uint64_t i = 0; i < cnt; ++i) v.arr_s.push_back(c.str());
            } else if (et == 4 || et == 5 || et == 10 || et == 11) {
                v.kind = MetaVal::ArrInt;
                v.arr_i.reserve(static_cast<size_t>(cnt));
                for (uint64_t i = 0; i < cnt; ++i) {
                    MetaVal e = read_meta(c, et);
                    v.arr_i.push_back(e.i);
                }
            } else {
                // 其他元素类型：跳过，标记为 Other
                for (uint64_t i = 0; i < cnt; ++i) skip_meta(c, et);
                v.kind = MetaVal::Other;
            }
            break;
        }
        default: skip_meta(c, vtype); v.kind = MetaVal::Other; break;
    }
    return v;
}

/// mmap 一个只读文件
struct Mapping {
    const uint8_t* base = nullptr;
    int64_t size = 0;
    bool wide = false;   // 64 位视图（>4GiB 时需要）

#ifdef _WIN32
    HANDLE file = INVALID_HANDLE_VALUE;
    HANDLE map = nullptr;
#else
    int fd = -1;
#endif

    bool open_file(const std::string& path, std::string* err) {
#ifdef _WIN32
        file = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                           OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (file == INVALID_HANDLE_VALUE) {
            if (err) *err = "无法打开文件: " + path;
            return false;
        }
        LARGE_INTEGER li;
        if (!GetFileSizeEx(file, &li)) {
            if (err) *err = "无法取文件大小: " + path;
            return false;
        }
        size = li.QuadPart;
        if (size == 0) {
            if (err) *err = "空文件: " + path;
            return false;
        }
        map = CreateFileMappingA(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!map) {
            if (err) *err = "CreateFileMapping 失败: " + path;
            return false;
        }
        // 大文件要用 64 位视图，否则只能映射低 4GiB
        if (size > 0x7FFFFFFF) {
            base = static_cast<const uint8_t*>(
                MapViewOfFile(map, FILE_MAP_READ, 0, 0, 0));
            wide = true;
        } else {
            base = static_cast<const uint8_t*>(
                MapViewOfFile(map, FILE_MAP_READ, 0, 0, 0));
        }
        if (!base) {
            if (err) *err = "MapViewOfFile 失败: " + path;
            return false;
        }
        return true;
#else
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) { if (err) *err = "无法打开: " + path; return false; }
        struct stat st {};
        if (fstat(fd, &st) != 0 || st.st_size == 0) {
            if (err) *err = "取大小失败或空文件: " + path;
            return false;
        }
        size = st.st_size;
        void* m = mmap(nullptr, static_cast<size_t>(size), PROT_READ,
                       MAP_PRIVATE, fd, 0);
        if (m == MAP_FAILED) { if (err) *err = "mmap 失败: " + path; return false; }
        base = static_cast<const uint8_t*>(m);
        return true;
#endif
    }

    void close_file() {
#ifdef _WIN32
        if (base) UnmapViewOfFile(base);
        if (map) CloseHandle(map);
        if (file != INVALID_HANDLE_VALUE) CloseHandle(file);
        base = nullptr; map = nullptr; file = INVALID_HANDLE_VALUE;
#else
        if (base) munmap(const_cast<uint8_t*>(base), static_cast<size_t>(size));
        if (fd >= 0) ::close(fd);
        base = nullptr; fd = -1;
#endif
    }
};

}  // namespace

// --------------------------------------------------------------------------
// 类型表
// --------------------------------------------------------------------------

namespace {
struct BlockSpec { int64_t elems; int64_t bytes; const char* name; };

bool lookup(GgmlType t, BlockSpec* out) {
    switch (t) {
        case GgmlType::F32:     *out = {1, 4, "F32"}; return true;
        case GgmlType::F16:     *out = {1, 2, "F16"}; return true;
        case GgmlType::BF16:    *out = {1, 2, "BF16"}; return true;
        case GgmlType::Q8_0:    *out = {32, 34, "Q8_0"}; return true;
        case GgmlType::Q2_K:    *out = {256, 84, "Q2_K"}; return true;
        case GgmlType::Q3_K:    *out = {256, 110, "Q3_K"}; return true;
        case GgmlType::Q4_K:    *out = {256, 144, "Q4_K"}; return true;
        case GgmlType::Q5_K:    *out = {256, 176, "Q5_K"}; return true;
        case GgmlType::Q6_K:    *out = {256, 210, "Q6_K"}; return true;
        case GgmlType::IQ1_S:   *out = {256, 50, "IQ1_S"}; return true;
        case GgmlType::IQ2_XXS: *out = {256, 66, "IQ2_XXS"}; return true;
        case GgmlType::IQ2_XS:  *out = {256, 74, "IQ2_XS"}; return true;
        // Q2_0 块大小 64（非 256），18 字节
        case GgmlType::Q2_0:    *out = {64, 18, "Q2_0"}; return true;
        case GgmlType::IQ3_S:   *out = {256, 110, "IQ3_S"}; return true;
        case GgmlType::IQ2_S:   *out = {256, 82, "IQ2_S"}; return true;
        // IQ1_M：256 权重 / 56 字节（ggml 定义：qs[32] + qh[16] + scales[8]）
        case GgmlType::IQ1_M:   *out = {256, 56, "IQ1_M"}; return true;
        case GgmlType::IQ3_XXS: *out = {256, 98, "IQ3_XXS"}; return true;
        case GgmlType::IQ4_NL:  *out = {32, 18, "IQ4_NL"}; return true;
        case GgmlType::IQ4_XS:  *out = {256, 136, "IQ4_XS"}; return true;
        // 整数 / 双精度：GSQ-RCO 的元数据张量用到。
        // 本项目不把它们反量化成浮点，但需要能正确报告尺寸与名字。
        case static_cast<GgmlType>(24): *out = {1, 1, "I8"};  return true;
        case static_cast<GgmlType>(25): *out = {1, 2, "I16"}; return true;
        case static_cast<GgmlType>(26): *out = {1, 4, "I32"}; return true;
        case static_cast<GgmlType>(27): *out = {1, 8, "I64"}; return true;
        case static_cast<GgmlType>(28): *out = {1, 8, "F64"}; return true;
        case GgmlType::MXFP4:   *out = {32, 17, "MXFP4"}; return true;
    }
    return false;
}
}  // namespace

bool ggml_block_info(GgmlType t, int64_t* be, int64_t* bb) {
    BlockSpec s{};
    if (!lookup(t, &s)) return false;
    if (be) *be = s.elems;
    if (bb) *bb = s.bytes;
    return true;
}

const char* ggml_type_name(GgmlType t) {
    BlockSpec s{};
    return lookup(t, &s) ? s.name : "UNKNOWN";
}

int64_t ggml_tensor_bytes(GgmlType t, const std::vector<int64_t>& shape) {
    BlockSpec s{};
    if (!lookup(t, &s)) return -1;
    int64_t n = 1;
    for (int64_t d : shape) n *= d;
    if (n % s.elems != 0) return -1;
    return (n / s.elems) * s.bytes;
}

int64_t TensorRef::n_elements() const {
    int64_t n = 1;
    for (int64_t d : shape) n *= d;
    return n;
}

// --------------------------------------------------------------------------
// Impl
// --------------------------------------------------------------------------

struct GgufLoader::Impl {
    std::vector<Mapping> maps;
    std::vector<int64_t> data_start;   // 各分片的数据区起始偏移
    std::unordered_map<std::string, TensorRef> index;
    /// GGUF 声明顺序的名字列表（跨分片按 split_index 递增）。
    /// index 是无序 map，无法枚举顺序，所以另存名字。
    std::vector<std::string> order_names;
    /// 补齐绝对偏移后，按 order_names 顺序重建的张量表（all_tensors 用）。
    std::vector<TensorRef> order;
    std::unordered_map<std::string, MetaVal> meta;
};

GgufLoader::GgufLoader() : impl_(std::make_unique<Impl>()) {}
GgufLoader::~GgufLoader() {
    if (impl_) {
        for (auto& m : impl_->maps) m.close_file();
    }
}

bool GgufLoader::open(const std::vector<std::string>& shard_paths,
                      std::string* error) {
    for (auto& m : impl_->maps) m.close_file();
    impl_->maps.clear();
    impl_->data_start.clear();
    impl_->index.clear();
    impl_->meta.clear();
    shards_.clear();
    stats_ = LoadStats{};

    if (shard_paths.empty()) {
        if (error) *error = "没有给出任何分片路径";
        return false;
    }

    impl_->maps.resize(shard_paths.size());
    impl_->data_start.assign(shard_paths.size(), 0);

    bool any = false;
    for (size_t si = 0; si < shard_paths.size(); ++si) {
        const std::string& path = shard_paths[si];
        std::string err;
        if (!impl_->maps[si].open_file(path, &err)) {
            // 允许缺失：记录后跳过
            stats_.missing_shards.push_back(static_cast<int32_t>(si));
            ShardInfo info;
            info.path = path;
            info.size = 0;
            shards_.push_back(info);
            continue;
        }
        any = true;

        const Mapping& mp = impl_->maps[si];
        Cursor c{mp.base, static_cast<size_t>(mp.size), 0};

        char magic[4];
        c.need(4);
        std::memcpy(magic, c.p, 4);
        c.pos += 4;
        if (std::memcmp(magic, "GGUF", 4) != 0) {
            if (error) *error = "不是 GGUF: " + path;
            return false;
        }

        const uint32_t version = c.u32();
        if (version != 3) {
            if (error) *error = "只支持 GGUF v3，实际 v" +
                                std::to_string(version);
            return false;
        }

        const uint64_t n_tensors = c.u64();
        const uint64_t n_kv = c.u64();

        // 元数据
        for (uint64_t k = 0; k < n_kv; ++k) {
            const std::string key = c.str();
            const uint32_t vt = c.u32();
            MetaVal v = read_meta(c, vt);
            if (v.kind != MetaVal::Other) impl_->meta[key] = v;
        }

        // 张量目录
        for (uint64_t t = 0; t < n_tensors; ++t) {
            TensorRef ref;
            ref.name = c.str();
            const uint32_t nd = c.u32();
            if (nd > 8) {
                if (error) *error = "维度数异常: " + ref.name;
                return false;
            }
            ref.shape.resize(nd);
            for (uint32_t d = 0; d < nd; ++d) {
                ref.shape[d] = static_cast<int64_t>(c.u64());
            }
            ref.type = static_cast<GgmlType>(c.u32());
            const uint64_t off = c.u64();
            ref.n_bytes = ggml_tensor_bytes(ref.type, ref.shape);
            ref.split_index = static_cast<int32_t>(si);
            // 偏移先记相对数据区的值，下面加 data_start
            ref.offset_in_split = static_cast<int64_t>(off);
            impl_->order_names.push_back(ref.name);
            impl_->index[ref.name] = ref;
            stats_.total_tensor_bytes += (ref.n_bytes > 0 ? ref.n_bytes : 0);
            stats_.bytes_by_type[static_cast<uint32_t>(ref.type)] +=
                (ref.n_bytes > 0 ? ref.n_bytes : 0);
        }

        // 数据区按 32 字节对齐
        const int64_t ds = static_cast<int64_t>((c.pos + 31) / 32 * 32);
        impl_->data_start[si] = ds;

        ShardInfo info;
        info.path = path;
        info.size = mp.size;
        auto it_no = impl_->meta.find("split.no");
        auto it_cnt = impl_->meta.find("split.count");
        if (it_no != impl_->meta.end() && it_no->second.kind == MetaVal::Int)
            info.split_no = static_cast<int32_t>(it_no->second.i);
        if (it_cnt != impl_->meta.end() && it_cnt->second.kind == MetaVal::Int)
            info.split_count = static_cast<int32_t>(it_cnt->second.i);
        shards_.push_back(info);
        ++stats_.n_shards;
    }

    if (!any) {
        if (error) *error = "没有任何分片可读";
        return false;
    }

    // 把张量偏移补成绝对偏移
    for (auto& kv : impl_->index) {
        TensorRef& r = kv.second;
        if (r.split_index >= 0 &&
            r.split_index < static_cast<int32_t>(impl_->data_start.size())) {
            r.offset_in_split += impl_->data_start[r.split_index];
        }
    }

    // 按声明顺序重建张量表（此时 index 里的偏移已是绝对值）
    impl_->order.clear();
    impl_->order.reserve(impl_->order_names.size());
    for (const auto& nm : impl_->order_names) {
        auto it = impl_->index.find(nm);
        if (it != impl_->index.end()) impl_->order.push_back(it->second);
    }

    stats_.n_tensors = static_cast<int32_t>(impl_->index.size());
    return true;
}

const std::vector<TensorRef>& GgufLoader::all_tensors() const {
    // order 在解析时按 GGUF 声明顺序填充，生命周期与 loader 一致。
    // index 是无序 map，不能用来枚举。
    return impl_->order;
}

const TensorRef* GgufLoader::find(const std::string& name) const {
    auto it = impl_->index.find(name);
    return it == impl_->index.end() ? nullptr : &it->second;
}

const uint8_t* GgufLoader::data(const TensorRef& t) const {
    if (t.split_index < 0 ||
        t.split_index >= static_cast<int32_t>(impl_->maps.size()))
        return nullptr;
    const Mapping& m = impl_->maps[static_cast<size_t>(t.split_index)];
    if (!m.base) return nullptr;
    if (t.offset_in_split < 0 || t.n_bytes <= 0) return nullptr;
    if (t.offset_in_split + t.n_bytes > m.size) return nullptr;
    return m.base + t.offset_in_split;
}
int64_t GgufLoader::warm_up_all(
    const std::function<void(int64_t, int64_t, int32_t)>& on_progress,
    int64_t max_bytes) const {
    if (!impl_) return 0;

    // 按分片汇总要 touch 的范围，再按 offset 升序读。
    // 顺序读比逐张量跳读快得多（减少 seek）。
    struct Range {
        int64_t begin;
        int64_t end;
    };
    std::vector<std::vector<Range>> per_shard(impl_->maps.size());

    for (const auto& t : all_tensors()) {
        if (t.split_index < 0 ||
            t.split_index >= static_cast<int32_t>(impl_->maps.size())) {
            continue;
        }
        if (t.n_bytes <= 0) continue;
        // engram 表默认**照常预热**：实测它作为 mmap 页缓存命中时最便宜
        // （engram 每 token 约 23 ms），而放进它自己的 LRU 缓冲反而更贵
        // （52~113 ms，因为要走拷贝）。
        //   权重预热 198.7 GiB（含表页）+ engram 1 GiB  -> 0.63 s/token  ← 最优
        //   权重预热 114 GiB（排除表）+ engram 75 GiB   -> 0.82 s/token
        //   不预热权重 + engram 100 GiB                -> 3.0  s/token
        // 内存紧张、需要保证权重一定常驻时，用 DSV41_WARM_SKIP_ENGRAM=1 排除。
        static const bool kSkipEngram =
            std::getenv("DSV41_WARM_SKIP_ENGRAM") != nullptr;
        if (kSkipEngram &&
            t.name.find("per_layer_token_embd") != std::string::npos) {
            continue;
        }
        per_shard[static_cast<size_t>(t.split_index)].push_back(
            {t.offset_in_split, t.offset_in_split + t.n_bytes});
    }

    int64_t total = 0;
    for (const auto& v : per_shard) {
        for (const auto& r : v) total += (r.end - r.begin);
    }

    int64_t done = 0;
    constexpr int64_t kChunk = 1LL << 20;   // 每次 touch 1 MiB

    for (size_t si = 0; si < impl_->maps.size(); ++si) {
        const Mapping& m = impl_->maps[si];
        if (m.base == nullptr) continue;

        auto& ranges = per_shard[si];
        if (ranges.empty()) continue;
        std::sort(ranges.begin(), ranges.end(),
                  [](const Range& a, const Range& b) {
                      return a.begin < b.begin;
                  });

        for (const auto& r : ranges) {
            for (int64_t off = r.begin; off < r.end; off += kChunk) {
                // 到达容量上限就停：剩下的页留在磁盘（L5），
                // 需要时再按层次回落。绝不把内存吃到底（本机无页面文件）。
                if (max_bytes > 0 && done >= max_bytes) {
                    return done;
                }
                const int64_t len = (std::min)(kChunk, r.end - off);
                const uint8_t* p = m.base + off;

                // 逐页 touch。用 volatile 防止编译器优化掉。
                //
                // 每 4 KiB 读一个字节就足以把整页拉进内存。
                volatile uint8_t sink = 0;
                for (int64_t k = 0; k < len; k += 4096) {
                    sink = static_cast<volatile uint8_t>(p[k]);
                }
                (void)sink;

                done += len;
                if (on_progress) {
                    on_progress(done, total, static_cast<int32_t>(si));
                }
            }
        }
    }
    return done;
}


bool GgufLoader::has_meta(const std::string& key) const {
    return impl_->meta.count(key) > 0;
}

int64_t GgufLoader::meta_int(const std::string& key, int64_t def) const {
    auto it = impl_->meta.find(key);
    if (it == impl_->meta.end() || it->second.kind != MetaVal::Int) return def;
    return it->second.i;
}

std::string GgufLoader::meta_str(const std::string& key) const {
    auto it = impl_->meta.find(key);
    if (it == impl_->meta.end() || it->second.kind != MetaVal::Str) return {};
    return it->second.s;
}

namespace {
const std::vector<std::string> kEmptyStrArr;
const std::vector<int64_t> kEmptyIntArr;
}  // namespace

bool GgufLoader::has_str_array(const std::string& key) const {
    auto it = impl_->meta.find(key);
    return it != impl_->meta.end() && it->second.kind == MetaVal::ArrStr;
}

const std::vector<std::string>&
GgufLoader::meta_str_array(const std::string& key) const {
    auto it = impl_->meta.find(key);
    if (it == impl_->meta.end() || it->second.kind != MetaVal::ArrStr)
        return kEmptyStrArr;
    return it->second.arr_s;
}

bool GgufLoader::has_int_array(const std::string& key) const {
    auto it = impl_->meta.find(key);
    return it != impl_->meta.end() && it->second.kind == MetaVal::ArrInt;
}

const std::vector<int64_t>&
GgufLoader::meta_int_array(const std::string& key) const {
    auto it = impl_->meta.find(key);
    if (it == impl_->meta.end() || it->second.kind != MetaVal::ArrInt)
        return kEmptyIntArr;
    return it->second.arr_i;
}

std::string GgufLoader::describe() const {
    std::ostringstream os;
    os << "分片 " << stats_.n_shards << " 个，张量 " << stats_.n_tensors
       << " 个，合计 " << (stats_.total_tensor_bytes / 1e9) << " GB\n";
    if (!stats_.missing_shards.empty()) {
        os << "  缺失分片:";
        for (auto i : stats_.missing_shards) os << " " << i;
        os << "\n";
    }
    for (const auto& kv : stats_.bytes_by_type) {
        os << "  " << ggml_type_name(static_cast<GgmlType>(kv.first))
           << "  " << (kv.second / 1e9) << " GB\n";
    }
    return os.str();
}

}  // namespace dsv41
