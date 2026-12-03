// ============================================================================
//
//
//
//
// ============================================================================
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace dsv41 {

enum class StDtype : int32_t {
    Unknown = 0,
    F64,
    F32,
    F16,
    BF16,
    I64,
    I32,
    I16,
    I8,
    U8,
    Bool,
    F8_E4M3,
    F8_E5M2,
    F8_E8M0,
};

struct StTensor {
    std::string name;
    StDtype dtype = StDtype::Unknown;
    std::vector<int64_t> shape;
    int64_t offset = 0;
    int64_t n_bytes = 0;
};

class SafetensorsFile {
public:
    SafetensorsFile() = default;
    ~SafetensorsFile();
    SafetensorsFile(const SafetensorsFile&) = delete;
    SafetensorsFile& operator=(const SafetensorsFile&) = delete;

    bool open(const std::string& path, std::string* error = nullptr);
    void close();
    [[nodiscard]] bool ready() const noexcept { return data_ != nullptr; }

    [[nodiscard]] const StTensor* find(const std::string& name) const;

    [[nodiscard]] const uint8_t* data(const StTensor& t) const;

    [[nodiscard]] const std::vector<StTensor>& all() const noexcept {
        return tensors_;
    }

    [[nodiscard]] const std::string& path() const noexcept { return path_; }

private:
    std::string path_;
    const uint8_t* data_ = nullptr;
    int64_t file_size_ = 0;
    int64_t data_start_ = 0;
    std::vector<StTensor> tensors_;
    std::unordered_map<std::string, size_t> index_;

#ifdef _WIN32
    void* file_handle_ = nullptr;
    void* map_handle_ = nullptr;
#else
    int fd_ = -1;
#endif
};

StDtype st_dtype_of(const std::string& s);

int32_t st_dtype_size(StDtype d);

const char* st_dtype_name(StDtype d);

struct StShard {
    std::string path;
    // unique_ptr: SafetensorsFile 禁拷贝（持有 mmap 句柄），
    // 直接放进 vector 会因扩容需要拷贝而编译失败。
    std::unique_ptr<SafetensorsFile> file;
};

bool open_safetensors_set(const std::vector<std::string>& paths,
                          std::vector<StShard>* out,
                          std::string* error = nullptr);

}  // namespace dsv41
