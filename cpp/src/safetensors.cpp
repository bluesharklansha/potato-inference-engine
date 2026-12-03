// ============================================================================
//
//
// ============================================================================
#include "safetensors.hpp"

#include <cstdio>
#include <memory>
#include <cstring>
#include <string>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace dsv41 {

namespace {

struct Cursor {
    const char* p;
    const char* end;
};

void skip_ws(Cursor* c) {
    while (c->p < c->end &&
           (*c->p == ' ' || *c->p == '\n' || *c->p == '\r' || *c->p == '\t')) {
        ++c->p;
    }
}

bool parse_string(Cursor* c, std::string* out) {
    if (c->p >= c->end || *c->p != '"') return false;
    ++c->p;
    out->clear();
    while (c->p < c->end) {
        const char ch = *c->p++;
        if (ch == '"') return true;
        if (ch == '\\' && c->p < c->end) {
            const char e = *c->p++;
            switch (e) {
                case 'n': out->push_back('\n'); break;
                case 't': out->push_back('\t'); break;
                case 'r': out->push_back('\r'); break;
                case '"': out->push_back('"'); break;
                case '\\': out->push_back('\\'); break;
                case '/': out->push_back('/'); break;
                default: out->push_back(e); break;
            }
            continue;
        }
        out->push_back(ch);
    }
    return false;
}

bool parse_int(Cursor* c, int64_t* out) {
    skip_ws(c);
    if (c->p >= c->end) return false;
    const char* start = c->p;
    if (*c->p == '-') ++c->p;
    while (c->p < c->end && *c->p >= '0' && *c->p <= '9') ++c->p;
    if (c->p == start) return false;
    *out = std::strtoll(start, nullptr, 10);
    return true;
}

bool skip_value(Cursor* c) {
    skip_ws(c);
    if (c->p >= c->end) return false;
    const char ch = *c->p;
    if (ch == '"') {
        std::string tmp;
        return parse_string(c, &tmp);
    }
    if (ch == '{' || ch == '[') {
        int depth = 0;
        while (c->p < c->end) {
            const char x = *c->p++;
            if (x == '"') {
                --c->p;
                std::string tmp;
                if (!parse_string(c, &tmp)) return false;
                continue;
            }
            if (x == '{' || x == '[') ++depth;
            else if (x == '}' || x == ']') {
                --depth;
                if (depth == 0) return true;
            }
        }
        return false;
    }
    while (c->p < c->end && *c->p != ',' && *c->p != '}' && *c->p != ']') {
        ++c->p;
    }
    return true;
}

bool find_member(Cursor* c, const std::string& key, Cursor* val) {
    while (c->p < c->end) {
        skip_ws(c);
        if (c->p >= c->end) return false;
        if (*c->p == '}') return false;
        if (*c->p == ',') {
            ++c->p;
            continue;
        }
        std::string k;
        if (!parse_string(c, &k)) return false;
        skip_ws(c);
        if (c->p >= c->end || *c->p != ':') return false;
        ++c->p;
        skip_ws(c);
        if (k == key) {
            *val = *c;
            return true;
        }
        if (!skip_value(c)) return false;
    }
    return false;
}

bool parse_shape(Cursor* c, std::vector<int64_t>* out) {
    skip_ws(c);
    if (c->p >= c->end || *c->p != '[') return false;
    ++c->p;
    out->clear();
    while (c->p < c->end) {
        skip_ws(c);
        if (*c->p == ']') {
            ++c->p;
            return true;
        }
        if (*c->p == ',') {
            ++c->p;
            continue;
        }
        int64_t v = 0;
        if (!parse_int(c, &v)) return false;
        out->push_back(v);
    }
    return false;
}

bool parse_offsets(Cursor* c, int64_t* a, int64_t* b) {
    skip_ws(c);
    if (c->p >= c->end || *c->p != '[') return false;
    ++c->p;
    if (!parse_int(c, a)) return false;
    skip_ws(c);
    if (c->p < c->end && *c->p == ',') ++c->p;
    if (!parse_int(c, b)) return false;
    skip_ws(c);
    if (c->p < c->end && *c->p == ']') ++c->p;
    return true;
}

}  // namespace

StDtype st_dtype_of(const std::string& s) {
    if (s == "F64") return StDtype::F64;
    if (s == "F32") return StDtype::F32;
    if (s == "F16") return StDtype::F16;
    if (s == "BF16") return StDtype::BF16;
    if (s == "I64") return StDtype::I64;
    if (s == "I32") return StDtype::I32;
    if (s == "I16") return StDtype::I16;
    if (s == "I8") return StDtype::I8;
    if (s == "U8") return StDtype::U8;
    if (s == "BOOL") return StDtype::Bool;
    if (s == "F8_E4M3") return StDtype::F8_E4M3;
    if (s == "F8_E5M2") return StDtype::F8_E5M2;
    if (s == "F8_E8M0") return StDtype::F8_E8M0;
    return StDtype::Unknown;
}

int32_t st_dtype_size(StDtype d) {
    switch (d) {
        case StDtype::F64: return 8;
        case StDtype::F32: return 4;
        case StDtype::F16: return 2;
        case StDtype::BF16: return 2;
        case StDtype::I64: return 8;
        case StDtype::I32: return 4;
        case StDtype::I16: return 2;
        case StDtype::I8: return 1;
        case StDtype::U8: return 1;
        case StDtype::Bool: return 1;
        case StDtype::F8_E4M3: return 1;
        case StDtype::F8_E5M2: return 1;
        case StDtype::F8_E8M0: return 1;
        default: return 0;
    }
}

const char* st_dtype_name(StDtype d) {
    switch (d) {
        case StDtype::F64: return "F64";
        case StDtype::F32: return "F32";
        case StDtype::F16: return "F16";
        case StDtype::BF16: return "BF16";
        case StDtype::I64: return "I64";
        case StDtype::I32: return "I32";
        case StDtype::I16: return "I16";
        case StDtype::I8: return "I8";
        case StDtype::U8: return "U8";
        case StDtype::Bool: return "BOOL";
        case StDtype::F8_E4M3: return "F8_E4M3";
        case StDtype::F8_E5M2: return "F8_E5M2";
        case StDtype::F8_E8M0: return "F8_E8M0";
        default: return "?";
    }
}

SafetensorsFile::~SafetensorsFile() { close(); }

bool SafetensorsFile::open(const std::string& path, std::string* error) {
    close();
    path_ = path;

#ifdef _WIN32
    HANDLE fh = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                            OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (fh == INVALID_HANDLE_VALUE) {
        if (error) *error = ": " + path;
        return false;
    }
    LARGE_INTEGER li{};
    if (!GetFileSizeEx(fh, &li)) {
        CloseHandle(fh);
        if (error) *error = "";
        return false;
    }
    file_size_ = li.QuadPart;
    HANDLE mh = CreateFileMappingA(fh, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!mh) {
        CloseHandle(fh);
        if (error) *error = "CreateFileMapping ";
        return false;
    }
    void* base = MapViewOfFile(mh, FILE_MAP_READ, 0, 0, 0);
    if (!base) {
        CloseHandle(mh);
        CloseHandle(fh);
        if (error) *error = "MapViewOfFile ";
        return false;
    }
    file_handle_ = fh;
    map_handle_ = mh;
    data_ = static_cast<const uint8_t*>(base);
#else
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        if (error) *error = ": " + path;
        return false;
    }
    struct stat sb{};
    fstat(fd, &sb);
    file_size_ = sb.st_size;
    void* base = mmap(nullptr, static_cast<size_t>(file_size_), PROT_READ,
                      MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) {
        ::close(fd);
        if (error) *error = "mmap ";
        return false;
    }
    fd_ = fd;
    data_ = static_cast<const uint8_t*>(base);
#endif

    if (file_size_ < 8) {
        close();
        if (error) *error = "";
        return false;
    }

    uint64_t hlen = 0;
    std::memcpy(&hlen, data_, 8);
    if (static_cast<int64_t>(hlen) + 8 > file_size_) {
        close();
        if (error) *error = "";
        return false;
    }
    data_start_ = 8 + static_cast<int64_t>(hlen);

    Cursor c{reinterpret_cast<const char*>(data_ + 8),
             reinterpret_cast<const char*>(data_ + 8 + hlen)};
    skip_ws(&c);
    if (c.p >= c.end || *c.p != '{') {
        close();
        if (error) *error = " JSON ";
        return false;
    }
    ++c.p;

    while (c.p < c.end) {
        skip_ws(&c);
        if (c.p >= c.end) break;
        if (*c.p == '}') {
            ++c.p;
            break;
        }
        if (*c.p == ',') {
            ++c.p;
            continue;
        }
        std::string name;
        if (!parse_string(&c, &name)) break;
        skip_ws(&c);
        if (c.p >= c.end || *c.p != ':') break;
        ++c.p;
        skip_ws(&c);

        if (name == "__metadata__") {
            if (!skip_value(&c)) break;
            continue;
        }
        if (c.p >= c.end || *c.p != '{') {
            if (!skip_value(&c)) break;
            continue;
        }

        Cursor obj = c;
        ++obj.p;
        StTensor t;
        t.name = name;
        Cursor v;
        if (find_member(&obj, "dtype", &v)) {
            std::string ds;
            parse_string(&v, &ds);
            t.dtype = st_dtype_of(ds);
        }
        Cursor c2 = c;
        ++c2.p;
        if (find_member(&c2, "shape", &v)) parse_shape(&v, &t.shape);
        Cursor c3 = c;
        ++c3.p;
        int64_t off0 = 0, off1 = 0;
        if (find_member(&c3, "data_offsets", &v) && parse_offsets(&v, &off0, &off1)) {
            t.offset = off0;
            t.n_bytes = off1 - off0;
        }
        if (!skip_value(&c)) break;
        if (t.dtype != StDtype::Unknown && t.n_bytes > 0) {
            index_[t.name] = tensors_.size();
            tensors_.push_back(std::move(t));
        }
    }

    return true;
}

void SafetensorsFile::close() {
#ifdef _WIN32
    if (data_) UnmapViewOfFile(data_);
    if (map_handle_) CloseHandle(static_cast<HANDLE>(map_handle_));
    if (file_handle_) CloseHandle(static_cast<HANDLE>(file_handle_));
    file_handle_ = nullptr;
    map_handle_ = nullptr;
#else
    if (data_) munmap(const_cast<uint8_t*>(data_), static_cast<size_t>(file_size_));
    if (fd_ >= 0) ::close(fd_);
    fd_ = -1;
#endif
    data_ = nullptr;
    file_size_ = 0;
    data_start_ = 0;
    tensors_.clear();
    index_.clear();
}

const StTensor* SafetensorsFile::find(const std::string& name) const {
    auto it = index_.find(name);
    if (it == index_.end()) return nullptr;
    return &tensors_[it->second];
}

const uint8_t* SafetensorsFile::data(const StTensor& t) const {
    if (!data_) return nullptr;
    return data_ + data_start_ + t.offset;
}

bool open_safetensors_set(const std::vector<std::string>& paths,
                          std::vector<StShard>* out, std::string* error) {
    out->clear();
    out->reserve(paths.size());
    for (const auto& p : paths) {
        StShard sh;
        sh.path = p;
        sh.file = std::make_unique<SafetensorsFile>();
        std::string e;
        if (!sh.file->open(p, &e)) {
            if (error) *error = p + ": " + e;
            return false;
        }
        out->push_back(std::move(sh));
    }
    return true;
}

}  // namespace dsv41
