// ============================================================================
// engram_hash.cpp
// ============================================================================
#include "engram_hash.hpp"

#include "engram_meta.hpp"

#include <sstream>

namespace dsv41 {

bool EngramHasher::build(const GgufLoader& loader, std::string* error) {
    // ---- GSQ-RCO 后备路径 ----
    //
    // GSQ-RCO 版把原本放在 KV 元数据里的四组数组改成了独立张量
    // （engram_token_map / engram_primes / engram_offsets /
    //   engram_multipliers），数值与 KV 版完全一致。
    //
    // 所以这里先看 KV 在不在；不在就走张量路径。
    if (loader.meta_int_array("deepseek41.engram.token_map").empty()) {
        return build_from_tensors(loader, error);
    }

    // ---- token_map ----
    const auto& tmap = loader.meta_int_array("deepseek41.engram.token_map");
    if (tmap.empty()) {
        if (error) *error = "缺少 deepseek41.engram.token_map";
        return false;
    }
    token_map_.clear();
    token_map_.reserve(tmap.size());
    for (int64_t v : tmap) {
        token_map_.push_back(static_cast<int32_t>(v));
    }

    pad_id_ = static_cast<int32_t>(
        loader.meta_int("deepseek41.engram.pad_token_id", 2));
    compressed_vocab_ = static_cast<int32_t>(
        loader.meta_int("deepseek41.engram.compressed_vocab_size", 0));

    // ---- 层列表 ----
    const auto& ple_layers = loader.meta_int_array("deepseek41.ple.layers");
    if (ple_layers.empty()) {
        if (error) *error = "缺少 deepseek41.ple.layers";
        return false;
    }
    layer_ids_.clear();
    layer_ids_.reserve(ple_layers.size());
    for (int64_t v : ple_layers) {
        layer_ids_.push_back(static_cast<int32_t>(v));
    }

    ngram_size_ = static_cast<int32_t>(
        loader.meta_int("deepseek41.ple.ngram_size", 4));
    n_heads_ = static_cast<int32_t>(
        loader.meta_int("deepseek41.ple.heads_per_ngram", 8));

    if (ngram_size_ < 2 || ngram_size_ > 8) {
        if (error) *error = "ngram_size 异常: " + std::to_string(ngram_size_);
        return false;
    }
    if (n_heads_ <= 0 || n_heads_ > 64) {
        if (error) *error = "heads_per_ngram 异常: " + std::to_string(n_heads_);
        return false;
    }

    // ---- 乘数 / 偏移 / 桶大小 ----
    const auto& mult_all =
        loader.meta_int_array("deepseek41.ple.layer_multipliers");
    const auto& offsets_all =
        loader.meta_int_array("deepseek41.ple.head_offsets");
    const auto& sizes_all =
        loader.meta_int_array("deepseek41.ple.head_vocab_sizes");

    // 每个层需要 ngram_size 个乘数
    const size_t need_mult = layer_ids_.size() * static_cast<size_t>(ngram_size_);
    if (mult_all.size() < need_mult) {
        if (error) {
            *error = "layer_multipliers 长度不足: " + std::to_string(mult_all.size()) +
                     " < " + std::to_string(need_mult);
        }
        return false;
    }

    // 每层需要 (ngram_size-1)*n_heads 个偏移与大小
    const size_t per_layer =
        static_cast<size_t>(ngram_size_ - 1) * static_cast<size_t>(n_heads_);
    const size_t need_tab = layer_ids_.size() * per_layer;
    if (offsets_all.size() < need_tab || sizes_all.size() < need_tab) {
        if (error) {
            *error = "head_offsets/head_vocab_sizes 长度不足，需 " +
                     std::to_string(need_tab) + "，实际 " +
                     std::to_string(offsets_all.size()) + "/" +
                     std::to_string(sizes_all.size());
        }
        return false;
    }

    layers_.clear();
    layers_.resize(static_cast<size_t>(layer_ids_.size()));

    for (size_t li = 0; li < layer_ids_.size(); ++li) {
        EngramLayerHash h;
        h.layer_id = layer_ids_[li];
        h.ngram_size = ngram_size_;
        h.n_heads = n_heads_;

        h.multipliers.assign(
            mult_all.begin() + static_cast<ptrdiff_t>(li * ngram_size_),
            mult_all.begin() + static_cast<ptrdiff_t>((li + 1) * ngram_size_));

        h.head_offsets.assign(
            offsets_all.begin() + static_cast<ptrdiff_t>(li * per_layer),
            offsets_all.begin() + static_cast<ptrdiff_t>((li + 1) * per_layer));
        h.head_sizes.assign(
            sizes_all.begin() + static_cast<ptrdiff_t>(li * per_layer),
            sizes_all.begin() + static_cast<ptrdiff_t>((li + 1) * per_layer));

        layers_[li] = std::move(h);
    }

    return true;
}

bool EngramHasher::build_from_tensors(const GgufLoader& loader,
                                       std::string* error) {
    EngramMeta m;
    std::string e2;
    if (!load_engram_meta(loader, &m, &e2)) {
        if (error) *error = e2;
        return false;
    }
    if (!m.valid()) {
        if (error) *error = "engram 元数据张量为空";
        return false;
    }

    // ---- 词表 ----
    token_map_ = m.token_map;
    compressed_vocab_ = m.compressed_vocab;   // 后面会被 KV 覆盖（若存在）

    // ---- 层与形状 ----
    //
    // GSQ-RCO 版把参数拆得很干净：
    //   deepseek41.engram.layer_ids         [1, 14]      参与 engram 的层
    //   deepseek41.engram.n_heads           8            每 ngram 的头数
    //   deepseek41.engram.max_ngram_size    4            n-gram 长度
    //   deepseek41.engram_compressed_vocab_size  99092
    //   deepseek41.engram_pad_token_id      2
    //   deepseek41.engram.file              <独立表文件名>
    //
    // 注意 engram 的表本体在**另一个 GGUF 文件**里（103 GiB），
    // 主模型只有元数据与注入权重。这解释了为什么 part5 是独立分片。
    layer_ids_.clear();
    {
        const auto& ids = loader.meta_int_array("deepseek41.engram.layer_ids");
        for (int64_t v : ids) layer_ids_.push_back(static_cast<int32_t>(v));
    }

    // 没有 layer_ids 时退回扫描张量名（分片不全会扫不到，那时才报错）
    if (layer_ids_.empty()) {
        for (int32_t l = 0; l < 256; ++l) {
            const std::string nm =
                "blk." + std::to_string(l) + ".engram_kv.weight";
            if (loader.find(nm)) layer_ids_.push_back(l);
        }
    }
    if (layer_ids_.empty()) {
        if (error) {
            *error = "既没有 deepseek41.engram.layer_ids，"
                     "也找不到 engram_kv 张量，无法确定 engram 层";
        }
        return false;
    }

    ngram_size_ = static_cast<int32_t>(
        loader.meta_int("deepseek41.engram.max_ngram_size",
                        loader.meta_int("deepseek41.ple.ngram_size", 4)));
    n_heads_ = static_cast<int32_t>(
        loader.meta_int("deepseek41.engram_n_heads",
                        loader.meta_int("deepseek41.ple.heads_per_ngram", 8)));

    if (ngram_size_ < 2 || ngram_size_ > 8 || n_heads_ <= 0) {
        if (error) {
            *error = "engram 形状异常: ngram=" + std::to_string(ngram_size_) +
                     " heads=" + std::to_string(n_heads_);
        }
        return false;
    }

    // pad_token / 压缩词表：KV 优先，缺了用元数据张量推出的值
    //
    // ★ 官方 engram.py:147 是 `self.pad_id = token_map[args.engram_pad_id]`
    // —— pad 是**压缩后**的 id，不是原始 token id。这里先取原始值再映射。
    // 本模型实测 token_map[2] == 2，所以数值上不变；写成映射是为了不再
    // 依赖这个巧合。
    {
        int32_t pad_raw = static_cast<int32_t>(
            loader.meta_int("deepseek41.engram_pad_token_id", 2));
        if (pad_raw >= 0 &&
            static_cast<size_t>(pad_raw) < token_map_.size()) {
            pad_raw = token_map_[static_cast<size_t>(pad_raw)];
        }
        pad_id_ = pad_raw;
    }
    {
        const int64_t cv = loader.meta_int(
            "deepseek41.engram_compressed_vocab_size", 0);
        if (cv > 0) compressed_vocab_ = static_cast<int32_t>(cv);
    }

    // ---- 每层参数 ----
    //
    // multipliers：GGUF 的 engram_multipliers 形状是 (max_ngram, n_layers)，
    // 扁平后第 li 段属于第 li 个 engram 层。**每层独立**——官方
    // engram.py:64 的 compute_hash_multipliers 用
    // np.random.default_rng(10007 * layer_id) 逐层生成。
    //
    // 原实现两层都用前 ngram_size 个（即第 0 层的乘数）。实测后果：
    // 层 14 的 24 个行号与「用自己的乘数」相比 **24/24 不同**，
    // 等于整个 n-gram 哈希被换掉，查到的嵌入与位置无关。
    //
    // head_sizes：每层 (ngram_size-1)*n_heads = 3*8 = 24 个，
    // 正好等于 m.n_buckets。表 0 是 ngram=2/3/4 三段的桶大小，
    // 表 1 是另一组。两层分别用哪张表 —— 用层的 index 取模。
    //
    // head_offsets：同样每层 24 个。★ 必须再加「本表在整张
    // per_layer_token_embd 里的起始行」，原因见下面的 table_base。

    const size_t per_layer = static_cast<size_t>(ngram_size_ - 1) *
                             static_cast<size_t>(n_heads_);
    if (per_layer != static_cast<size_t>(m.n_buckets)) {
        if (error) {
            *error = "桶数 " + std::to_string(m.n_buckets) +
                     " 与 (ngram-1)*heads = " + std::to_string(per_layer) +
                     " 不符";
        }
        return false;
    }
    if (static_cast<size_t>(m.multipliers.size()) <
        static_cast<size_t>(ngram_size_)) {
        if (error) *error = "multipliers 数量不足";
        return false;
    }

    // ---- ★ 表的全局起始行 ----
    //
    // GGUF 的 engram_offsets 是**层内相对**偏移：两张表的首桶都从 0 开始
    // （engram_meta.cpp 的校验就靠这个性质推断桶数，实测
    //  表0: 0,16000057,...  表1: 0,16000477,...）。
    // 而 per_layer_token_embd 把两张表顺序拼进一个张量：
    //   768022850 行 = 384006168（层 1）+ 384016682（层 14）。
    //
    // 官方 engram.py:151-183 里，hash 返回的 id 只在本层自己的
    // nn.Embedding(num_embeddings[本层]) 里有效；本引擎把两张表合成了一个
    // 张量 + 一个 LRU 缓存，所以第 t 张表的行号必须再加前面各表的行数。
    //
    // 不加的后果（实测，见 tools/diag_q5k_check.cpp）：
    //   层 14 的 24 个行号全部落在 [0, 384006168) —— 也就是**表 0**，
    //   层 14 整个读到层 1 的嵌入。这正是「层 14 读到层 1」那个 bug：
    //   层偏移从来没被真正加上，因为 offsets 里没有它。
    //
    // 表行数 = 该表 24 个素数桶之和（等于 config 的 engram_num_embeddings）。
    std::vector<int64_t> table_base(static_cast<size_t>(m.n_tables), 0);
    {
        int64_t acc = 0;
        for (int32_t t = 0; t < m.n_tables; ++t) {
            table_base[static_cast<size_t>(t)] = acc;
            for (int32_t b = 0; b < m.n_buckets; ++b) {
                acc += m.primes[static_cast<size_t>(t) * m.n_buckets + b];
            }
        }
    }

    layers_.clear();
    layers_.resize(layer_ids_.size());

    for (size_t li = 0; li < layer_ids_.size(); ++li) {
        EngramLayerHash h;
        h.layer_id = layer_ids_[li];
        h.ngram_size = ngram_size_;
        h.n_heads = n_heads_;

        // 每层自己的乘数；张量里没有对应段时退回第 0 段（保持旧行为）
        const size_t mbase =
            li * static_cast<size_t>(ngram_size_);
        if (mbase + static_cast<size_t>(ngram_size_) <= m.multipliers.size()) {
            h.multipliers.assign(
                m.multipliers.begin() + static_cast<ptrdiff_t>(mbase),
                m.multipliers.begin() +
                    static_cast<ptrdiff_t>(mbase + ngram_size_));
        } else {
            h.multipliers.assign(m.multipliers.begin(),
                                 m.multipliers.begin() + ngram_size_);
        }

        // 层 index 对表数取模，决定用哪一组桶
        const int32_t tbl = static_cast<int32_t>(li) % m.n_tables;
        const size_t base = static_cast<size_t>(tbl) *
                            static_cast<size_t>(m.n_buckets);
        const int64_t row0 = table_base[static_cast<size_t>(tbl)];

        h.head_offsets.assign(
            m.offsets.begin() + static_cast<ptrdiff_t>(base),
            m.offsets.begin() + static_cast<ptrdiff_t>(base + per_layer));
        // 层内相对偏移 -> 整张张量里的绝对行号
        for (size_t k = 0; k < h.head_offsets.size(); ++k) {
            h.head_offsets[k] += row0;
        }

        // primes 与 offsets 同布局：表 tbl 的 24 个模数
        h.head_sizes.assign(
            m.primes.begin() + static_cast<ptrdiff_t>(base),
            m.primes.begin() + static_cast<ptrdiff_t>(base + per_layer));

        layers_[li] = std::move(h);
    }

    return true;
}

bool EngramHasher::has_layer(int32_t layer_id) const {
    for (const auto& l : layers_) {
        if (l.layer_id == layer_id) return true;
    }
    return false;
}

void EngramHasher::hash_at(const int32_t* quantized_tokens, int32_t pos,
                           int32_t layer_id, int64_t* out) const {
    // 找该层
    const EngramLayerHash* h = nullptr;
    for (const auto& l : layers_) {
        if (l.layer_id == layer_id) { h = &l; break; }
    }
    if (!h || !quantized_tokens || !out) return;

    const int32_t ncols = h->n_hash_cols();

    // ---- 1. 收集 look-back 的 token，越界或 DEAD 用 pad_id ----
    // engram.py:
    //   blocked = blocked | (positions < shift) | (source == DEAD)
    //   tokens.append(where(blocked, pad_id, source))
    int32_t toks[8];   // ngram_size 上限 8
    bool blocked = false;
    for (int32_t shift = 0; shift < h->ngram_size; ++shift) {
        const int32_t src_pos = pos - shift;
        if (src_pos < 0) blocked = true;
        const int32_t v = (src_pos >= 0) ? quantized_tokens[src_pos] : kDead;
        if (v == kDead) blocked = true;
        toks[shift] = blocked ? pad_id_ : v;
    }

    // ---- 2. rolling XOR，每步落到独立桶区 ----
    // engram.py:
    //   rolling = products[..., 0]
    //   for i in 1..max_ngram_size-1:
    //       rolling = rolling ^ products[..., i]
    //       hashes.append(rolling % primes[:, i-1])
    //
    // products[i] = tokens[i] * multipliers[i]
    int64_t rolling = static_cast<int64_t>(toks[0]) * h->multipliers[0];

    int32_t w = 0;
    for (int32_t i = 1; i < h->ngram_size; ++i) {
        const int64_t prod = static_cast<int64_t>(toks[i]) * h->multipliers[i];
        rolling = rolling ^ prod;

        // 第 (i-1) 组：n_heads 个头，各有独立模数与偏移
        const size_t base = static_cast<size_t>(i - 1) * static_cast<size_t>(h->n_heads);
        for (int32_t hd = 0; hd < h->n_heads && w < ncols; ++hd) {
            const int64_t mod = h->head_sizes[base + static_cast<size_t>(hd)];
            const int64_t off = h->head_offsets[base + static_cast<size_t>(hd)];
            if (mod <= 0) {
                out[w++] = 0;
                continue;
            }
            // 取模：rolling 可能为负（XOR 结果），用正模修正
            int64_t m = rolling % mod;
            if (m < 0) m += mod;
            out[w++] = m + off;
        }
    }
}

std::string EngramHasher::describe() const {
    std::ostringstream os;
    os << "engram 哈希：层数 " << layers_.size()
       << "，ngram=" << ngram_size_
       << "，heads=" << n_heads_
       << "，每位置 " << n_hash_cols() << " 个行号\n";
    os << "  token_map " << token_map_.size()
       << " 项，压缩词表 " << compressed_vocab_ << "\n";
    for (const auto& l : layers_) {
        os << "  layer " << l.layer_id
           << "：乘数 " << l.multipliers.size()
           << "，桶 " << (l.head_sizes.size()) << " 段";
        if (!l.head_sizes.empty()) {
            os << "，首段范围 [" << l.head_offsets[0] << ", "
               << (l.head_offsets[0] + l.head_sizes[0]) << ")";
        }
        os << "\n";
    }
    return os.str();
}

}  // namespace dsv41
