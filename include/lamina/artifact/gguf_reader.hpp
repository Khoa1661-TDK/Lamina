// include/lamina/artifact/gguf_reader.hpp - GGUF v3 reader, mmap, no ggml dependency; src/artifact/
// gguf_reader.cpp is the `lamina-gguf` CLI over it.  Header-only on purpose: the reader is one translation
// unit's worth of code with no state to hide, and a header-only split cannot introduce a duplicate-symbol
// or missing-declaration bug in code that is already validated.
#pragma once
//
// The C++ counterpart of src/tools/gguf_reader.py. It:
//   * maps the file and parses its header: the metadata (every value type, arrays too, a long one's values read
//     from the mapping) and the tensor directory, refusing what llama.cpp's gguf refuses (a key or a tensor name
//     twice, an offset off the alignment, payloads that overlap) and naming the file in its errors
//   * opens a split model's shards together (GgufModel, the split.* keys checked) and finds a tensor in any of them
//   * lists a qwen4exp file's merged weights by their halves' names (split_merged), as the earlier files store them
//   * carries the architecture guards (check_architecture): Flash-Next's geometry (qwen4exp) against the shape the
//     kernels are compiled for, and the keys the other families' paths read (qwen35moe, qwen35, Hy4-flash, Inkling 2)
//   * has no ggml dependency
//
// Run: lamina-gguf <file.gguf> [--check]: the file's version and counts; with --check its tensors by kind and type,
// each tensor's bytes against the gap to the next one's offset, and the architecture guard's verdict.

#include "lamina/artifact/chat_tokens.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

#include "lamina/artifact/ggml_type.hpp"
#include "lamina/artifact/gguf_split.hpp"
#include "lamina/artifact/model_family.hpp"
#include "lamina/core/geometry.hpp"
#include "lamina/kernels/mrope.hpp"
#include "lamina/kernels/native_router.hpp"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX   // windows.h's min/max macros would break std::min/std::max in every file that includes this one
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace lamina {

struct TensorInfo {
    std::string name;
    std::vector<uint64_t> shape;   // GGUF order: dim 0 varies fastest; a scalar's {1}
    uint32_t type = 0;
    uint64_t offset = 0;
    uint64_t elements() const {
        uint64_t n = 1;
        for (auto d : shape) n *= d;
        return n;
    }
    /// its rows: the dimensions after the first, multiplied (a matrix's outputs)
    uint64_t rows() const {
        uint64_t n = 1;
        for (size_t i = 1; i < shape.size(); ++i) n *= shape[i];
        return n;
    }
    /// Its dimensions as ggml counts them (ggml_n_dims): up to the last that is not 1, one at least
    uint32_t n_dims() const {
        uint32_t n = (uint32_t) shape.size();
        while (n > 1 && shape[n - 1] == 1) --n;
        return n;
    }
    const char* type_name() const { return ggml_type_name(type); }
};

// Bytes of a tensor's payload from its shape and block geometry; 0 when the type is unknown, a row is not whole
// blocks, or the count overflows.
inline uint64_t tensor_payload_bytes(const TensorInfo& t) {
    int be = 0, bb = 0;
    if (t.shape.empty() || !block_geometry(t.type, be, bb) || t.shape[0] % (uint64_t) be) return 0;
    uint64_t elements = 1;
    for (uint64_t d : t.shape) {
        if (d == 0 || elements > (std::numeric_limits<uint64_t>::max)() / d) return 0;
        elements *= d;
    }
    const uint64_t blocks = elements / (uint64_t) be;
    if (blocks > (std::numeric_limits<uint64_t>::max)() / (uint64_t) bb) return 0;
    return blocks * (uint64_t) bb;
}

/// A header that runs past the bytes given: a truncated file, or the first bytes of one (gguf_header_length)
struct GgufTruncated : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// A bounds-checked cursor over the mmapped header region. Every read is checked, so a truncated or
// corrupt file produces a precise error rather than a segfault.
class Cursor {
public:
    Cursor(const uint8_t* base, size_t size) : base_(base), size_(size) {}
    void need(size_t n) const {
        if (n > size_ - pos_) throw GgufTruncated("GGUF: unexpected end of file in header");
    }
    template <class T> T read() {
        need(sizeof(T));
        T v;
        std::memcpy(&v, base_ + pos_, sizeof(T));
        pos_ += sizeof(T);
        return v;
    }
    std::string str() {
        const uint64_t n = read<uint64_t>();
        need((size_t) n);
        std::string s(reinterpret_cast<const char*>(base_ + pos_), (size_t) n);
        pos_ += (size_t) n;
        return s;
    }
    /// Past `n` bytes
    void skip(uint64_t n) {
        need((size_t) n);
        pos_ += (size_t) n;
    }
    size_t pos() const { return pos_; }

private:
    const uint8_t* base_;
    size_t size_;
    size_t pos_ = 0;
};

enum class MetaType : uint32_t { U8 = 0, I8, U16, I16, U32, I32, F32, BOOL, STRING, ARRAY, U64, I64, F64 };

/// The integer types, BOOL not among them
inline bool meta_type_is_int(MetaType t) {
    switch (t) {
        case MetaType::U8:
        case MetaType::I8:
        case MetaType::U16:
        case MetaType::I16:
        case MetaType::U32:
        case MetaType::I32:
        case MetaType::U64:
        case MetaType::I64: return true;
        default: return false;
    }
}
inline bool meta_type_is_signed(MetaType t) {
    return t == MetaType::I8 || t == MetaType::I16 || t == MetaType::I32 || t == MetaType::I64;
}
/// A value's bytes in the file where its type has a size of its own (0: STRING, ARRAY, a type unknown)
inline size_t meta_type_bytes(MetaType t) {
    switch (t) {
        case MetaType::U8:
        case MetaType::I8:
        case MetaType::BOOL: return 1;
        case MetaType::U16:
        case MetaType::I16: return 2;
        case MetaType::U32:
        case MetaType::I32:
        case MetaType::F32: return 4;
        case MetaType::U64:
        case MetaType::I64:
        case MetaType::F64: return 8;
        default: return 0;
    }
}
/// An array's length past which the file is taken for corrupt
inline constexpr uint64_t kMetaArrayMax = uint64_t{1} << 24;

// An array's values are kept in MetaValue::items where it has kMetaArrayKept or fewer (prism.hadamard's 3,200 signs,
// a layer list) and the header's room for kept values, kMetaKeptTotal, lasts; a longer one (the vocabulary) keeps
// none, read from the mapping instead (GgufFile::numbers, find_string).  A value kept takes ~100 bytes, so the room
// bounds what a header's arrays take whatever their count; kMetaKeysMax bounds its keys.
inline constexpr uint64_t kMetaArrayKept = 8192;
inline constexpr uint64_t kMetaKeptTotal = uint64_t{1} << 18;
inline constexpr uint64_t kMetaKeysMax = uint64_t{1} << 16;
struct MetaValue {
    MetaType type = MetaType::U32;
    uint64_t u = 0;                  // integer payloads
    double f = 0;                    // float payloads
    std::string s;                   // string payloads
    MetaType elem = MetaType::U32;   // arrays
    uint64_t count = 0;
    std::vector<MetaValue> items;   // an array's values where it keeps them (kMetaArrayKept), else none
    uint64_t data = 0;              // an array's first element: its byte offset in the file (GgufFile::numbers)
    bool is_num() const { return type != MetaType::STRING && type != MetaType::ARRAY; }
    /// An integer's (its value in `u`, sign-extended where signed): a float's `u` is 0, so an integer read takes this
    bool is_int() const { return meta_type_is_int(type); }
    double num() const {
        if (type == MetaType::F32 || type == MetaType::F64) return f;
        return meta_type_is_signed(type) ? (double) (int64_t) u : (double) u;
    }
};

/// Past `count` values of type `t` at the cursor, `depth` theirs (read_value's), none of them made: an array not kept
/// (a vocabulary's hundreds of thousands of strings), refused where read_value would refuse it
inline void skip_values(Cursor& c, MetaType t, uint64_t count, int depth) {
    if (count == 0) return;
    if (depth > 2) throw std::runtime_error("GGUF: array nesting too deep");
    if (const size_t w = meta_type_bytes(t); w > 0) {
        c.skip(count * w);
        return;
    }
    for (uint64_t i = 0; i < count; ++i) {
        if (t == MetaType::STRING) {
            c.skip(c.read<uint64_t>());
        } else if (t == MetaType::ARRAY) {
            const MetaType elem = (MetaType) c.read<uint32_t>();
            const uint64_t n = c.read<uint64_t>();
            if (n > kMetaArrayMax) throw std::runtime_error("GGUF: implausible array length");
            skip_values(c, elem, n, depth + 1);
        } else {
            throw std::runtime_error("GGUF: unknown metadata value type");
        }
    }
}

/// A value of type `t` at the cursor; `room`: the values the header's arrays may still keep (kMetaKeptTotal)
inline MetaValue read_value(Cursor& c, MetaType t, uint64_t& room, int depth = 0) {
    if (depth > 2) throw std::runtime_error("GGUF: array nesting too deep");
    MetaValue v;
    v.type = t;
    switch (t) {
        case MetaType::U8: v.u = c.read<uint8_t>(); break;
        case MetaType::I8: v.u = (uint64_t) (int64_t) c.read<int8_t>(); break;
        case MetaType::U16: v.u = c.read<uint16_t>(); break;
        case MetaType::I16: v.u = (uint64_t) (int64_t) c.read<int16_t>(); break;
        case MetaType::U32: v.u = c.read<uint32_t>(); break;
        case MetaType::I32: v.u = (uint64_t) (int64_t) c.read<int32_t>(); break;
        case MetaType::F32: {
            float x = c.read<float>();
            v.f = x;
            v.u = 0;
            break;
        }
        case MetaType::BOOL: v.u = c.read<uint8_t>() ? 1 : 0; break;
        case MetaType::STRING: v.s = c.str(); break;
        case MetaType::U64: v.u = c.read<uint64_t>(); break;
        case MetaType::I64: v.u = (uint64_t) c.read<int64_t>(); break;
        case MetaType::F64: v.f = c.read<double>(); break;
        case MetaType::ARRAY: {
            v.elem = (MetaType) c.read<uint32_t>();
            v.count = c.read<uint64_t>();
            if (v.count > kMetaArrayMax) throw std::runtime_error("GGUF: implausible array length");
            v.data = c.pos();
            if (v.count > kMetaArrayKept || v.count > room) {   // its values read from the mapping when asked
                skip_values(c, v.elem, v.count, depth + 1);
                break;
            }
            room -= v.count;
            v.items.reserve((size_t) v.count);
            for (uint64_t i = 0; i < v.count; ++i) v.items.push_back(read_value(c, v.elem, room, depth + 1));
            break;
        }
        default: throw std::runtime_error("GGUF: unknown metadata value type");
    }
    return v;
}

/// A GGUF v3 header: its metadata and tensor directory, and where the directory ends (`end`: the data section
/// starts at the next multiple of `alignment`)
struct GgufHeader {
    uint32_t version = 0;
    std::map<std::string, MetaValue> meta;
    std::vector<TensorInfo> tensors;
    uint64_t alignment = 32;
    uint64_t end = 0;
};

/// read_gguf_header's parse, its errors without the file's path
inline void read_gguf_header_bytes(const uint8_t* base, uint64_t size, GgufHeader& h) {
    Cursor c(base, (size_t) size);
    const uint32_t magic = c.read<uint32_t>();
    if (magic != 0x46554747u) throw std::runtime_error("not a GGUF file (bad magic)");
    h.version = c.read<uint32_t>();
    if (h.version != 3) throw std::runtime_error("GGUF v" + std::to_string(h.version) + ", this reader handles v3");
    const uint64_t n_tensors = c.read<uint64_t>();
    const uint64_t n_kv = c.read<uint64_t>();
    if (n_kv > kMetaKeysMax)
        throw std::runtime_error("GGUF: " + std::to_string(n_kv) + " keys, more than " + std::to_string(kMetaKeysMax));
    uint64_t room = kMetaKeptTotal;
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key = c.str();
        MetaType t = (MetaType) c.read<uint32_t>();
        // a key twice is refused, as llama.cpp's gguf refuses it, not one of its values taken by position
        const auto [at, fresh] = h.meta.emplace(std::move(key), read_value(c, t, room));
        if (!fresh) throw std::runtime_error("GGUF: duplicate key '" + at->first + "'");
    }
    h.alignment = 32;
    if (const auto a = h.meta.find("general.alignment"); a != h.meta.end()) {   // as llama.cpp's gguf takes
                                                                                // it: a uint32 power of two
        if (a->second.type != MetaType::U32 || a->second.u == 0 || (a->second.u & (a->second.u - 1)) != 0)
            throw std::runtime_error("GGUF: general.alignment is not a power-of-two uint32");
        h.alignment = a->second.u;
    }
    // (a count no file could hold is refused before a reservation for it)
    if (n_tensors > size / 24) throw GgufTruncated("GGUF: unexpected end of file in header");
    h.tensors.reserve((size_t) n_tensors);
    // GGUF has no index to arbitrate between two tensors of one name: find() is first-match, so a
    // duplicate would silently win by position.  Refuse the file at open instead, naming both.
    std::set<std::string> names;
    for (uint64_t i = 0; i < n_tensors; ++i) {
        TensorInfo t;
        t.name = c.str();
        if (!names.insert(t.name).second) throw std::runtime_error("GGUF: duplicate tensor name '" + t.name + "'");
        const uint32_t nd = c.read<uint32_t>();
        if (nd > 4) throw std::runtime_error("GGUF: bad n_dims for " + t.name);
        t.shape.resize(nd);
        for (uint32_t d = 0; d < nd; ++d) t.shape[d] = c.read<uint64_t>();
        if (nd == 0) t.shape = {1};   // a scalar (gguf-py writes a 0-d array so), one value as ggml reads it
        t.type = c.read<uint32_t>();
        t.offset = c.read<uint64_t>();
        // where a reader may take the data's alignment for granted, as llama.cpp's gguf does
        if (t.offset % h.alignment != 0)
            throw std::runtime_error("GGUF: " + t.name + "'s offset " + std::to_string(t.offset) +
                                     " is not a multiple of the alignment, " + std::to_string(h.alignment));
        h.tensors.push_back(std::move(t));
    }
    // no two payloads share a byte (in data order; a tensor of no known size bounds none)
    std::vector<const TensorInfo*> by_offset;
    by_offset.reserve(h.tensors.size());
    for (const TensorInfo& t : h.tensors) by_offset.push_back(&t);
    std::sort(by_offset.begin(), by_offset.end(),
              [](const TensorInfo* a, const TensorInfo* b) { return a->offset < b->offset; });
    for (size_t i = 0; i + 1 < by_offset.size(); ++i) {
        const TensorInfo& a = *by_offset[i];
        const uint64_t bytes = tensor_payload_bytes(a);
        if (bytes != 0 && bytes > by_offset[i + 1]->offset - a.offset)
            throw std::runtime_error("GGUF: " + a.name + " (" + std::to_string(bytes) + " bytes at " +
                                     std::to_string(a.offset) + ") runs into " + by_offset[i + 1]->name + " (at " +
                                     std::to_string(by_offset[i + 1]->offset) + ")");
    }
    h.end = c.pos();
}

/// The header at the start of the `size` bytes at `base`, a file's: `path` leads its errors (none where it is "").
/// Throws GgufTruncated where those bytes end inside it, std::runtime_error where they are no GGUF v3 header.
inline void read_gguf_header(const uint8_t* base, uint64_t size, const std::string& path, GgufHeader& h) {
    try {
        read_gguf_header_bytes(base, size, h);
    } catch (const GgufTruncated& e) {
        if (path.empty()) throw;
        throw GgufTruncated(path + ": " + e.what());
    } catch (const std::runtime_error& e) {
        if (path.empty()) throw;
        throw std::runtime_error(path + ": " + e.what());
    }
}

/// The rows a qwen4exp file's merged weights split at (split_merged): the hyper-connections' streams
/// (hyper_connection.count) and the GDN mixer's value width (ssm.inner_size); 0 where the metadata does not say.
struct MergedRows {
    int64_t hc = 0, value_dim = 0;
};

/// MergedRows from a metadata shard's keys; false where it is no qwen4exp file's (another architecture, or none: a
/// later shard of a split model)
inline bool merged_rows_of(const std::map<std::string, MetaValue>& meta, MergedRows& m) {
    const auto arch = meta.find("general.architecture");
    if (arch == meta.end() || arch->second.type != MetaType::STRING || arch->second.s != "qwen4exp") return false;
    auto num = [&](const char* key) -> int64_t {
        const auto v = meta.find(std::string("qwen4exp.") + key);
        return v != meta.end() && v->second.is_int() && (int64_t) v->second.u > 0 ? (int64_t) v->second.u : 0;
    };
    m.hc = num("hyper_connection.count");
    m.value_dim = num("ssm.inner_size");
    return true;
}

/// llama.cpp's converter (since its 2280f0fd, "merge tensors on convert") writes the qwen4exp matrices that read one
/// input as one weight [a | b], a's rows then b's: hc_{attn,ffn}_down_inject (the hyper-connection read's down
/// projection, then its injection's `hc` rows), attn_qkv_gate (the GDN mixer's qkv, then its gate's `value_dim` rows)
/// and ssm_beta_alpha (beta, then alpha: half each).  Each is listed in its place by its halves' names, as the files
/// before it store them: two row ranges of the stored bytes, nothing copied.  One whose rows `m` does not give, whose
/// rows are not whole blocks, or whose half's name the directory holds already, stays as it is.
inline void split_merged(std::vector<TensorInfo>& tensors, const MergedRows& m) {
    enum Second { kHc, kValue, kHalf };   // what the second half's rows are
    struct Rule {
        const char *merged, *a, *b;
        Second second;
    };
    static const Rule rules[] = {
        {".hc_attn_down_inject.weight", ".hc_attn_down.weight", ".hc_attn_inject.weight", kHc},
        {".hc_ffn_down_inject.weight", ".hc_ffn_down.weight", ".hc_ffn_inject.weight", kHc},
        {".attn_qkv_gate.weight", ".attn_qkv.weight", ".attn_gate.weight", kValue},
        {".ssm_beta_alpha.weight", ".ssm_beta.weight", ".ssm_alpha.weight", kHalf},
    };
    std::set<std::string> names;
    for (const TensorInfo& t : tensors) names.insert(t.name);
    std::vector<TensorInfo> out;
    out.reserve(tensors.size());
    for (TensorInfo& t : tensors) {
        const Rule* r = nullptr;
        for (const Rule& x : rules)
            if (t.name.ends_with(x.merged)) r = &x;
        int be = 0, bb = 0;
        uint64_t rows = t.shape.size() == 2 ? t.shape[1] : 0, b_rows = 0;
        if (r != nullptr)
            b_rows = r->second == kHc ? (uint64_t) m.hc : r->second == kValue ? (uint64_t) m.value_dim : rows / 2;
        if (r == nullptr || b_rows == 0 || b_rows >= rows || (r->second == kHalf && rows % 2 != 0) ||
            !block_geometry(t.type, be, bb) || t.shape[0] % (uint64_t) be != 0) {
            out.push_back(std::move(t));
            continue;
        }
        const std::string stem = t.name.substr(0, t.name.size() - std::strlen(r->merged));
        TensorInfo a = t, b = t;
        a.name = stem + r->a;
        b.name = stem + r->b;
        if (names.count(a.name) != 0 || names.count(b.name) != 0) {
            out.push_back(std::move(t));
            continue;
        }
        a.shape[1] = rows - b_rows;
        b.shape[1] = b_rows;
        b.offset = t.offset + a.shape[1] * (t.shape[0] / (uint64_t) be * (uint64_t) bb);
        out.push_back(std::move(a));
        out.push_back(std::move(b));
    }
    tensors = std::move(out);
}

/// How many bytes the GGUF header at the start of the `n` bytes at `p` takes (its metadata and tensor directory), or 0
/// while those bytes end inside it: how much of a file to fetch before its header can be read.  Throws
/// std::runtime_error where they are no GGUF v3 header.
inline uint64_t gguf_header_length(const uint8_t* p, uint64_t n) {
    GgufHeader h;
    try {
        read_gguf_header_bytes(p, n, h);
    } catch (const GgufTruncated&) {
        return 0;
    }
    return h.end;
}

class GgufFile {
public:
    explicit GgufFile(const std::string& path) : path_(path) {
        try {
            open();
        } catch (...) {
            close();
            throw;
        }
    }
    ~GgufFile() { close(); }
    GgufFile(const GgufFile&) = delete;
    GgufFile& operator=(const GgufFile&) = delete;

    /// The tensor directory, a merged weight listed by its halves (split_merged)
    const std::vector<TensorInfo>& tensors() const { return tensors_; }
    /// The directory's own count of tensors, a merged weight one
    size_t stored_tensors() const { return stored_; }
    /// A split model's later shard (no metadata of its own) lists its merged weights by their halves, at the rows the
    /// first shard's metadata gives (GgufModel); a directory split already is left as it is
    void split_merged_rows(const MergedRows& m) { split_merged(tensors_, m); }
    const std::map<std::string, MetaValue>& metadata() const { return meta_; }
    uint32_t version() const { return version_; }
    uint64_t data_start() const { return data_start_; }
    uint64_t file_size() const { return size_; }
    uint64_t alignment() const { return alignment_; }
    const std::string& path() const { return path_; }

    const TensorInfo* find(const std::string& name) const {
        for (const auto& t : tensors_)
            if (t.name == name) return &t;
        return nullptr;
    }
    /// Whether `t` (a tensor of this file's) has a known byte count that lies inside the file.
    bool in_bounds(const TensorInfo& t) const {
        const uint64_t bytes = tensor_payload_bytes(t);
        const uint64_t payload = size_ - data_start_;
        return bytes != 0 && t.offset <= payload && bytes <= payload - t.offset;
    }
    uint64_t count_type(const char* tn) const {
        uint64_t n = 0;
        for (const auto& t : tensors_)
            if (std::strcmp(t.type_name(), tn) == 0) ++n;
        return n;
    }
    const MetaValue* get(const std::string& key) const {
        auto it = meta_.find(key);
        return it == meta_.end() ? nullptr : &it->second;
    }
    /// A numeric array's every element, read from the mapping (MetaValue keeps short arrays' alone): integers
    /// sign-extended to 64 bits as MetaValue::u holds them, BOOL as 0 / 1, floats converted.  False when the key is
    /// missing or not an array of numbers.
    /// A per-layer key's `n` values: an array of n numbers, or one number for every layer; "" or what is wrong
    std::string numbers_or_one(const std::string& key, size_t n, std::vector<uint64_t>& out) const {
        if (const MetaValue* v = get(key); v && v->is_num()) {
            out.assign(n, v->u);
            return {};
        }
        if (!numbers(key, &out)) return key + " is missing, or not a number or an array of numbers";
        if (out.size() != n) return key + " has " + std::to_string(out.size()) + " values, not " + std::to_string(n);
        return {};
    }
    bool numbers(const std::string& key, std::vector<uint64_t>* ints, std::vector<double>* reals = nullptr) const {
        const MetaValue* v = get(key);
        if (v == nullptr || v->type != MetaType::ARRAY) return false;
        size_t sz = 0;
        switch (v->elem) {
            case MetaType::U8:
            case MetaType::I8:
            case MetaType::BOOL: sz = 1; break;
            case MetaType::U16:
            case MetaType::I16: sz = 2; break;
            case MetaType::U32:
            case MetaType::I32:
            case MetaType::F32: sz = 4; break;
            case MetaType::U64:
            case MetaType::I64:
            case MetaType::F64: sz = 8; break;
            default: return false;
        }
        if (v->data + v->count * sz > size_) return false;
        if (ints) ints->resize((size_t) v->count);
        if (reals) reals->resize((size_t) v->count);
        const uint8_t* p = base_ + v->data;
        for (uint64_t i = 0; i < v->count; ++i, p += sz) {
            uint64_t u = 0;
            double f = 0;
            switch (v->elem) {
                case MetaType::U8: u = *p; break;
                case MetaType::BOOL: u = *p ? 1 : 0; break;
                case MetaType::I8: u = (uint64_t) (int64_t) (int8_t) *p; break;
                case MetaType::U16: {
                    uint16_t x;
                    std::memcpy(&x, p, 2);
                    u = x;
                    break;
                }
                case MetaType::I16: {
                    int16_t x;
                    std::memcpy(&x, p, 2);
                    u = (uint64_t) (int64_t) x;
                    break;
                }
                case MetaType::U32: {
                    uint32_t x;
                    std::memcpy(&x, p, 4);
                    u = x;
                    break;
                }
                case MetaType::I32: {
                    int32_t x;
                    std::memcpy(&x, p, 4);
                    u = (uint64_t) (int64_t) x;
                    break;
                }
                case MetaType::U64:
                case MetaType::I64: std::memcpy(&u, p, 8); break;
                case MetaType::F32: {
                    float x;
                    std::memcpy(&x, p, 4);
                    f = x;
                    break;
                }
                case MetaType::F64: std::memcpy(&f, p, 8); break;
                default: break;
            }
            const bool real = v->elem == MetaType::F32 || v->elem == MetaType::F64;
            if (ints) (*ints)[(size_t) i] = real ? (uint64_t) (int64_t) f : u;
            if (reals)
                (*reals)[(size_t) i] = real ? f : meta_type_is_signed(v->elem) ? (double) (int64_t) u : (double) u;
        }
        return true;
    }
    /// The index of a string array's first element that starts with `prefix` (`exact`: that is `prefix`), read from
    /// the mapping (MetaValue keeps short arrays' alone), or -1
    int64_t find_string(const std::string& key, const std::string& prefix, bool exact = false) const {
        const MetaValue* v = get(key);
        if (v == nullptr || v->type != MetaType::ARRAY || v->elem != MetaType::STRING) return -1;
        uint64_t at = v->data;
        for (uint64_t i = 0; i < v->count; ++i) {
            uint64_t n = 0;
            if (at + 8 > size_) return -1;
            std::memcpy(&n, base_ + at, 8);
            at += 8;
            if (n > size_ - at) return -1;
            if ((exact ? n == prefix.size() : n >= prefix.size()) &&
                std::memcmp(base_ + at, prefix.data(), prefix.size()) == 0)
                return (int64_t) i;
            at += n;
        }
        return -1;
    }
    /// The vocabulary's token whose text is `text` (tokenizer.ggml.tokens), or -1
    int64_t token_id(const std::string& text) const { return find_string("tokenizer.ggml.tokens", text, true); }
    /// The tokenizer's end-of-text token (tokenizer.ggml.eos_token_id), -1 where the file names none
    int32_t eos_id() const {
        const MetaValue* v = get("tokenizer.ggml.eos_token_id");
        return v && v->is_int() ? (int32_t) v->u : -1;
    }
    /// The tokens an answer ends with: the tokenizer's eos and eot tokens and those whose text is in kEndTexts (Qwen's
    /// <|endoftext|> and <|im_end|>, which llama.cpp's end-of-generation list holds too), each once, ascending
    std::vector<int64_t> end_ids() const {
        std::set<int64_t> ids;
        for (const char* key : {"tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id"})
            if (const MetaValue* v = get(key); v && v->is_int()) ids.insert((int64_t) v->u);
        for (const char* text : kEndTexts)
            if (const int64_t id = token_id(text); id >= 0) ids.insert(id);
        return {ids.begin(), ids.end()};
    }
    /// The vocabulary's control and user-defined tokens (tokenizer.ggml.token_type's: Qwen's turns, thinking and
    /// tool-call tags), ascending; none where the file has no token types
    std::vector<int32_t> special_ids() const {
        constexpr uint64_t kControl = 3, kUserDefined = 4;   // llama.cpp's token types
        std::vector<uint64_t> types;
        std::vector<int32_t> ids;
        if (!numbers("tokenizer.ggml.token_type", &types)) return ids;
        for (size_t i = 0; i < types.size(); ++i)
            if (types[i] == kControl || types[i] == kUserDefined) ids.push_back((int32_t) i);
        return ids;
    }
    /// Qwen's chat grammar's tokens in this vocabulary, by their text
    ChatTokens chat_tokens() const {
        return {token_id("<|im_start|>"), token_id("<|im_end|>"), token_id("<|image_pad|>"), token_id("<|video_pad|>")};
    }
    static constexpr const char* kEndTexts[] = {"<|endoftext|>", "<|im_end|>"};
    const uint8_t* tensor_data(const TensorInfo& t) const { return base_ + data_start_ + t.offset; }

private:
    /// What failed on the file, its path and the system's words for `code`
    [[noreturn]] void fail(const char* what, std::error_code code) const {
        throw std::runtime_error(std::string(what) + " " + path_ + ": " + code.message());
    }
    void open() {
#ifdef _WIN32
        HANDLE h = CreateFileA(path_.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                               FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h == INVALID_HANDLE_VALUE) fail("cannot open", {(int) GetLastError(), std::system_category()});
        file_ = h;   // (close() releases what open() took, as far as it got)
        LARGE_INTEGER li{};
        if (!GetFileSizeEx(h, &li)) fail("cannot read the size of", {(int) GetLastError(), std::system_category()});
        size_ = (uint64_t) li.QuadPart;
        if (size_ == 0) throw std::runtime_error(path_ + " is empty: not a GGUF file");
        HANDLE m = CreateFileMappingA(h, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!m) fail("cannot map", {(int) GetLastError(), std::system_category()});
        map_ = m;
        base_ = (const uint8_t*) MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0);
        if (!base_) fail("cannot map", {(int) GetLastError(), std::system_category()});
#else
        const int fd = ::open(path_.c_str(), O_RDONLY);
        if (fd < 0) fail("cannot open", {errno, std::generic_category()});
        fd_ = fd;
        struct stat st{};
        if (fstat(fd, &st) != 0) fail("cannot read the size of", {errno, std::generic_category()});
        size_ = (uint64_t) st.st_size;
        if (size_ == 0) throw std::runtime_error(path_ + " is empty: not a GGUF file");
        void* p = mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0);
        if (p == MAP_FAILED) fail("cannot map", {errno, std::generic_category()});
        base_ = (const uint8_t*) p;
#endif
        parse();
    }
    void close() {
#ifdef _WIN32
        if (base_) UnmapViewOfFile(base_);
        if (map_) CloseHandle((HANDLE) map_);
        if (file_) CloseHandle((HANDLE) file_);
#else
        if (base_) munmap((void*) base_, size_);
        if (fd_ >= 0) ::close(fd_);
#endif
    }

    void parse() {
        GgufHeader h;
        read_gguf_header(base_, size_, path_, h);
        version_ = h.version;
        meta_ = std::move(h.meta);
        tensors_ = std::move(h.tensors);
        alignment_ = h.alignment;
        data_start_ = (h.end + alignment_ - 1) / alignment_ * alignment_;
        if (data_start_ > size_) {
            // A file with tensors needs its data section.  One without (a split model's metadata-only first
            // shard) may end at its header, before the aligned start - unsloth's UD-Q5_K_XL and Dynamic 3.1
            // UD-Q4_K_XL shard 1 end 6 bytes short, and llama.cpp's gguf-py reads them.  Nothing is read there; the
            // clamp keeps `file_size() - data_start()` (the payload checks downstream) at 0 instead of wrapping.
            if (!tensors_.empty()) throw std::runtime_error(path_ + ": GGUF: data section starts past EOF");
            data_start_ = size_;
        }
        resolve_type43();
        stored_ = tensors_.size();
        if (MergedRows m; merged_rows_of(meta_, m)) split_merged(tensors_, m);
    }

    /// unsloth's Inkling fork wrote MXFP8 (33 bytes a 32 values) as type 43 until mainline took 43 for F8_E4M3 (one
    /// byte a value; the fork's MXFP8 is 63 since).  A type-43 tensor is MXFP8 where the bytes it spans in the data
    /// section fit MXFP8 and not F8_E4M3, as the fork's own reader tells them apart: the span to the next tensor in
    /// data order equals the padded size, the last one's lies between the size and the padded size.  Where both fit
    /// (a small tensor at an alignment above 32), the rest of the file decides: a type-43 tensor that fits one alone,
    /// a type-63 tensor or general.file_type 42 (MOSTLY_F8_E4M3); with nothing to go on the file is refused, not
    /// guessed.
    void resolve_type43() {
        enum Fit { None, F8, Mx, Both };
        const uint64_t data_end = size_ - data_start_;
        std::vector<uint64_t> offsets;
        offsets.reserve(tensors_.size());
        for (const TensorInfo& t : tensors_) offsets.push_back(t.offset);
        std::sort(offsets.begin(), offsets.end());
        auto pad = [&](uint64_t n) { return (n + alignment_ - 1) / alignment_ * alignment_; };
        std::vector<Fit> fit(tensors_.size(), None);
        bool old_ids = false, new_ids = false;
        for (size_t i = 0; i < tensors_.size(); ++i) {
            const TensorInfo& t = tensors_[i];
            if (t.type == GgmlType::MXFP8) new_ids = true;
            if (t.type != GgmlType::F8_E4M3) continue;
            const uint64_t f8 = tensor_payload_bytes(t);
            if (f8 == 0 || t.shape[0] % 32 != 0) {   // (no whole MXFP8 rows)
                fit[i] = F8;
                new_ids = true;
                continue;
            }
            const uint64_t mx = f8 / 32 * 33;
            const auto next = std::upper_bound(offsets.begin(), offsets.end(), t.offset);
            bool fits_mx = false, fits_f8 = false;
            if (next != offsets.end()) {
                fits_mx = *next - t.offset == pad(mx);
                fits_f8 = *next - t.offset == pad(f8);
            } else {
                const uint64_t span = data_end > t.offset ? data_end - t.offset : 0;
                fits_mx = span >= mx && span <= pad(mx);
                fits_f8 = span >= f8 && span <= pad(f8);
            }
            fit[i] = fits_mx && fits_f8 ? Both : fits_mx ? Mx : fits_f8 ? F8 : None;
            old_ids = old_ids || fit[i] == Mx;
            new_ids = new_ids || fit[i] == F8;
        }
        if (const MetaValue* ft = get("general.file_type"); ft && ft->type == MetaType::U32 && ft->u == 42)
            new_ids = true;
        for (size_t i = 0; i < tensors_.size(); ++i) {
            if (fit[i] == Both) {
                if (old_ids == new_ids)
                    throw std::runtime_error(path_ + ": GGUF: " + tensors_[i].name +
                                             " has type 43, and its bytes fit both MXFP8 (43 in the files unsloth's "
                                             "Inkling fork wrote before mainline took 43) and F8_E4M3 at alignment " +
                                             std::to_string(alignment_) + "; nothing else in the file tells which");
                fit[i] = old_ids ? Mx : F8;
            }
            if (fit[i] == Mx) tensors_[i].type = GgmlType::MXFP8;
        }
    }

    std::string path_;
    const uint8_t* base_ = nullptr;
    uint64_t size_ = 0, data_start_ = 0, alignment_ = 32;
    uint32_t version_ = 0;
#ifdef _WIN32
    void* file_ = nullptr;
    void* map_ = nullptr;
#else
    int fd_ = -1;
#endif
    std::vector<TensorInfo> tensors_;
    size_t stored_ = 0;
    std::map<std::string, MetaValue> meta_;
};

/// A geometry's numbers under its key prefix ("<architecture>."): the first problem kept in `err` (a key that must be
/// there and is not, a value that is not a number, or not an integer where one is read), the number's target then
/// left as it was
struct MetaNumbers {
    const GgufFile& f;
    std::string prefix;
    std::string err;
    const MetaValue* num(const std::string& k, bool need) {
        const MetaValue* v = f.get(prefix + k);
        if (!v && need && err.empty()) err = "missing " + prefix + k;
        if (v && !v->is_num() && err.empty()) err = prefix + k + " is not a number";
        return v && v->is_num() ? v : nullptr;
    }
    void i64(const std::string& k, int64_t& dst, bool need = true) {
        const MetaValue* v = num(k, need);
        if (v && !v->is_int() && err.empty()) err = prefix + k + " is not an integer";
        if (v && v->is_int()) dst = (int64_t) v->u;
    }
    template <class T> void real(const std::string& k, T& dst, bool need = true) {
        if (const MetaValue* v = num(k, need)) dst = (T) v->num();
    }
};

// The shards of one model (lamina::gguf_split_paths), opened together; tensors are looked up across all of them.
// From eddoursul/Lamina 8029fa9, with the split-key validation of #255 (gopinath87607) made a property of the
// model rather than of one loader: a split GGUF carries the model's metadata (general.architecture and the
// qwen4exp keys) in its FIRST shard only, and the later shards just declare split.count / split.no /
// split.tensors.count.  Unsloth's UD-Q4_K_XL is the extreme case: shard 1 holds the metadata and no tensor at
// all, output.weight and token_embd.weight live in shard 2, and the PLE table in shard 4 (shard 2 in the
// Dynamic 3.0 upload).  So the architecture is checked on `meta()` and a tensor is read from the shard that
// holds it.
//
// Refused at construction: a later shard whose split keys disagree with shard 1's (another model's shard, or a
// shard renamed into the family) or that names another architecture, a split model whose tensor directories do not
// add up to split.tensors.count,
// and a tensor name present in two shards (GGUF has no index to say which one is meant).  Shards left out
// (gguf_split_paths' table_apart) are taken where they held the per-layer embedding table alone: one tensor short of
// split.tensors.count, per_layer_token_embd.weight in none of the shards present.
class GgufModel {
public:
    explicit GgufModel(const std::vector<std::string>& paths) {
        if (paths.empty()) throw std::runtime_error("GGUF: a model needs at least one shard");
        for (const auto& p : paths) shards_.push_back(std::make_unique<GgufFile>(p));
        validate_split();
        // a later shard's merged weights by their halves, at the rows the metadata shard gives
        if (MergedRows m; merged_rows_of(shards_[0]->metadata(), m))
            for (size_t i = 1; i < shards_.size(); ++i) shards_[i]->split_merged_rows(m);
        for (size_t i = 0; i < shards_.size(); ++i)
            for (const auto& t : shards_[i]->tensors()) {
                const auto ins = index_.emplace(t.name, std::make_pair(i, &t));
                if (!ins.second)
                    throw std::runtime_error("GGUF: tensor " + t.name + " is in two shards (" +
                                             shards_[ins.first->second.first]->path() + " and " + shards_[i]->path() +
                                             ")");
            }
    }
    /// Opens every shard of the model that `any_shard` belongs to (throws when one is missing).
    static GgufModel open(const std::string& any_shard) { return GgufModel(gguf_split_paths(any_shard)); }

    size_t size() const { return shards_.size(); }
    const GgufFile& shard(size_t i) const { return *shards_[i]; }
    /// The metadata shard: general.architecture and the model's keys.
    const GgufFile& meta() const { return *shards_[0]; }
    /// The tensor named `name` (its shard index in `*shard`), or nullptr.
    const TensorInfo* find(const std::string& name, size_t* shard = nullptr) const {
        const auto it = index_.find(name);
        if (it == index_.end()) return nullptr;
        if (shard) *shard = it->second.first;
        return it->second.second;
    }
    /// Whether `t` (a tensor of shard `s`) has a known byte count that lies inside its file.
    bool in_bounds(const TensorInfo& t, size_t s) const { return shards_[s]->in_bounds(t); }

private:
    /// A split key of `g`, nullptr where it has none; one that is not an integer is refused, as llama.cpp's split
    /// loading refuses it (its value would read as 0)
    static const MetaValue* split_key(const GgufFile& g, const char* key) {
        const MetaValue* v = g.get(key);
        if (v && !v->is_int()) throw std::runtime_error("GGUF: " + g.path() + "'s " + key + " is not an integer");
        return v;
    }
    void validate_split() const {
        const size_t n = shards_.size();
        const MetaValue* count0 = split_key(*shards_[0], "split.count");
        const MetaValue* no0 = split_key(*shards_[0], "split.no");
        const uint64_t declared = count0 ? count0->u : 1;
        if (n == 1 && declared <= 1) return;
        if (!no0 || no0->u != 0)
            throw std::runtime_error("GGUF: " + shards_[0]->path() + " is " +
                                     (no0 ? "shard " + std::to_string(no0->u + 1) : std::string("a shard")) + " of " +
                                     std::to_string(declared) + ", but it was opened as a whole model");
        if (!shards_[0]->get("general.architecture"))
            throw std::runtime_error("GGUF: " + shards_[0]->path() +
                                     " has no general.architecture; the first shard "
                                     "of a split model carries the metadata");
        const MetaValue* total = split_key(*shards_[0], "split.tensors.count");
        const std::string arch = shards_[0]->get("general.architecture")->s;
        uint64_t tensors = 0, last = 0;
        bool table = false;
        for (size_t i = 0; i < n; ++i) {
            const GgufFile& g = *shards_[i];
            const MetaValue* count = split_key(g, "split.count");
            const MetaValue* no = split_key(g, "split.no");
            const MetaValue* tc = split_key(g, "split.tensors.count");
            // in split order; a shard left out where n is below split.count
            if (!count || !no || count->u != declared || no->u >= declared || (i > 0 && no->u <= last) ||
                (n == declared && no->u != i) || (total && (!tc || tc->u != total->u)))
                throw std::runtime_error("GGUF: " + g.path() + " does not declare itself shard " +
                                         std::to_string(i + 1) + " of " + std::to_string(declared) +
                                         " of this model (split.count / split.no / "
                                         "split.tensors.count)");
            // a later shard naming an architecture (a re-split repeats it on every shard) names the first's
            if (const MetaValue* a = g.get("general.architecture"); a != nullptr && a->s != arch)
                throw std::runtime_error("GGUF: " + g.path() + " is a shard of a " + a->s + " model, " +
                                         shards_[0]->path() + " of a " + arch + " model");
            last = no->u;
            tensors += g.stored_tensors();
            for (const auto& t : g.tensors()) table = table || t.name == "per_layer_token_embd.weight";
        }
        if (n < declared) {
            if (!total || total->u != tensors + 1 || table)
                throw std::runtime_error("GGUF: " + std::to_string(declared - n) + " of the model's " +
                                         std::to_string(declared) +
                                         " shards are missing, and they hold more than its per-layer embedding table "
                                         "(the one a model may be short of, its --ple-gguf named)");
        } else if (total && tensors != total->u) {
            throw std::runtime_error("GGUF: the " + std::to_string(n) + " shards hold " + std::to_string(tensors) +
                                     " tensors, but split.tensors.count is " + std::to_string(total->u));
        }
    }

    std::vector<std::unique_ptr<GgufFile>> shards_;
    std::map<std::string, std::pair<size_t, const TensorInfo*>> index_;
};

/// The family of the model whose metadata shard is `g` (Unknown when it has no or another architecture).
inline ModelFamily model_family(const GgufFile& g) {
    const MetaValue* arch = g.get("general.architecture");
    return arch ? model_family_from_arch(arch->s) : ModelFamily::Unknown;
}
/// The metadata shard's own architecture string, "" where it has none: its keys' prefix ("<arch>.block_count"), and
/// the name a message gives the file.  A family may have more than one (Inkling 2: inkling2, inkling2_loop).
/// The string key `key` of `g`, "" where it is absent or of another type
inline std::string meta_string(const GgufFile& g, const std::string& key) {
    const MetaValue* v = g.get(key);
    return v != nullptr && v->type == MetaType::STRING ? v->s : std::string();
}

inline std::string architecture(const GgufFile& g) { return meta_string(g, "general.architecture"); }

/// The guard of Qwen3.6-35B-A3B (qwen35moe) and Qwen3.8-27B (qwen35, a dense FFN): every key the geometry is read
/// from must be present (core::geometry_from_gguf), and the few that the layer pattern depends on must have the values
/// the models have.  nextn_predict_layers alone may be absent: a file converted without the MTP block (a merged
/// fine-tune's) has none, as llama.cpp reads it.
inline std::string check_architecture_qwen35(const GgufFile& g, const std::string& arch, bool moe) {
    static const char* const common[] = {
        "block_count",          "embedding_length",       "attention.head_count", "attention.head_count_kv",
        "attention.key_length", "attention.value_length", "ssm.conv_kernel",      "ssm.state_size",
        "ssm.group_count",      "ssm.time_step_rank",     "ssm.inner_size",       "full_attention_interval",
    };
    static const char* const experts[] = {
        "expert_count",
        "expert_used_count",
        "expert_feed_forward_length",
        "expert_shared_feed_forward_length",
    };
    static const char* const dense[] = {"feed_forward_length"};
    auto need = [&](const char* k) -> std::string {   // (every one an integer)
        const MetaValue* v = g.get(arch + "." + k);
        if (!v) return "missing " + arch + "." + k;
        if (!v->is_int()) return arch + "." + k + " is not an integer";
        return {};
    };
    for (const char* k : common)
        if (std::string e = need(k); !e.empty()) return e;
    if (moe) {
        for (const char* k : experts)
            if (std::string e = need(k); !e.empty()) return e;
    } else {
        for (const char* k : dense)
            if (std::string e = need(k); !e.empty()) return e;
    }
    const MetaValue* nl = g.get(arch + ".block_count");
    if (const MetaValue* mtp = g.get(arch + ".nextn_predict_layers")) {
        if (!mtp->is_int()) return arch + ".nextn_predict_layers is not an integer";
        if (mtp->u >= nl->u) return arch + ".nextn_predict_layers is not smaller than " + arch + ".block_count";
    }
    if (g.get(arch + ".full_attention_interval")->u < 2)
        return arch + ".full_attention_interval must be at least 2 (the GDN / attention pattern)";
    return {};
}

// ---- the model's geometry from its metadata, and the architecture guard.  The engine runs ONE
// architecture, qwen4exp.  Its dimensions are read from the file (llama.cpp's key names under the arch prefix)
// and then checked against the shape the kernels are compiled for (core/geometry.hpp), so a file of another
// shape is refused with the key that differs rather than silently mis-run.

/// "" when the file's rope.dimension_sections (under prefix `p`), if it has them, are the M-RoPE sections the rotary
/// kernels take over its n_rot / 2 pairs: a picture's h and w positions would rotate other pairs
inline std::string imrope_sections_problem(const GgufFile& f, const std::string& p, int64_t n_rot) {
    const std::string key = p + "rope.dimension_sections";
    if (f.get(key) == nullptr) return {};
    std::vector<uint64_t> sec;
    if (!f.numbers(key, &sec)) return key + " is not a list of numbers";
    const auto& want = kernels::kImropeSections;
    int64_t pairs = 0;
    bool same = sec.size() >= std::size(want);
    for (size_t i = 0; i < sec.size(); ++i) same = same && sec[i] == (uint64_t) (i < std::size(want) ? want[i] : 0);
    for (const int64_t s : want) pairs += s;
    if (same && n_rot / 2 <= pairs) return {};
    std::string have;
    for (const uint64_t s : sec) have += (have.empty() ? "" : "/") + std::to_string(s);
    return key + " = " + have + " over " + std::to_string(n_rot / 2) + " rotated pairs, the M-RoPE kernels take " +
           std::to_string(want[0]) + "/" + std::to_string(want[1]) + "/" + std::to_string(want[2]) + "/" +
           std::to_string(want[3]) + " over at most " + std::to_string(pairs);
}

/// Fills `g` from the metadata shard `f`.  Returns "" or the first problem.  Another architecture is refused by
/// name first: its keys carry another prefix, and "missing qwen4exp.block_count" would hide what is wrong.  The six
/// keys every qwen4exp file has carried since the first guard are required; any other key the file does not carry
/// keeps the compiled value.  The keys that describe one thing twice (the interval and `compress_ratios`, the key
/// and value head widths, the routed and shared expert widths) must agree.  An MTP block inside the file
/// (nextn_predict_layers) is counted in n_mtp_layers, not in the trunk's n_layers.
inline std::string read_geometry(const GgufFile& f, core::ModelGeometry& g) {
    g = core::kCompiledGeometry;
    const MetaValue* arch = f.get("general.architecture");
    if (!arch) return "missing general.architecture";
    if (arch->s != "qwen4exp") return "architecture is '" + arch->s + "', this engine requires 'qwen4exp'";
    const std::string p = "qwen4exp.";
    std::string err;
    // an integer key into `out`: present and positive, or absent and not `required`
    auto read_int = [&](const char* key, int64_t& out, bool required) {
        const MetaValue* v = f.get(p + key);
        if (!v) {
            if (required) err = "missing " + p + key;
            return !required;
        }
        if (!v->is_num() || v->type == MetaType::F32 || v->type == MetaType::F64 || v->type == MetaType::BOOL) {
            err = p + key + " is not an integer";
            return false;
        }
        if ((int64_t) v->u <= 0) {
            err = p + key + " = " + std::to_string((int64_t) v->u) + ", it must be positive";
            return false;
        }
        out = (int64_t) v->u;
        return true;
    };
    struct Key {
        const char* key;
        int64_t core::ModelGeometry::* field;
        bool required;
    };
    const Key keys[] = {
        {"block_count", &core::ModelGeometry::n_layers, true},
        {"embedding_length", &core::ModelGeometry::n_embd, true},
        {"expert_count", &core::ModelGeometry::n_expert, true},
        {"expert_used_count", &core::ModelGeometry::n_expert_used, true},
        {"attention.head_count", &core::ModelGeometry::n_head, true},
        {"attention.head_count_kv", &core::ModelGeometry::n_head_kv, true},
        {"full_attention_interval", &core::ModelGeometry::qsa_interval, false},
        {"ssm.state_size", &core::ModelGeometry::ssm_state_size, false},
        {"ssm.group_count", &core::ModelGeometry::ssm_k_heads, false},
        {"ssm.time_step_rank", &core::ModelGeometry::ssm_v_heads, false},
        {"ssm.conv_kernel", &core::ModelGeometry::ssm_d_conv, false},
        {"ssm.inner_size", &core::ModelGeometry::ssm_value_dim, false},
        {"attention.key_length", &core::ModelGeometry::head_dim, false},
        {"rope.dimension_count", &core::ModelGeometry::n_rot, false},
        {"attention.indexer.head_count", &core::ModelGeometry::idx_q_heads, false},
        {"attention.indexer.key_length", &core::ModelGeometry::idx_key_dim, false},
        {"attention.indexer.top_k", &core::ModelGeometry::idx_top_k, false},
        {"hyper_connection.count", &core::ModelGeometry::hc, false},
        {"hyper_connection.low_rank", &core::ModelGeometry::hc_lr, false},
        {"expert_feed_forward_length", &core::ModelGeometry::n_ff, false},
    };
    for (const Key& k : keys)
        if (!read_int(k.key, g.*k.field, k.required)) return err;
    // an MTP block inside the file, after the trunk (nextn_predict_layers, which block_count counts, as llama.cpp
    // writes it): not one of the trunk's layers (the drafter reads it: core/mtp.hpp)
    const int64_t block_count = g.n_layers;
    if (const MetaValue* v = f.get(p + "nextn_predict_layers")) {
        if (!v->is_int() || (int64_t) v->u < 0 || (int64_t) v->u >= block_count)
            return p + "nextn_predict_layers is not a count of layers below block_count";
        g.n_mtp_layers = (int64_t) v->u;
        g.n_layers = block_count - g.n_mtp_layers;
    }

    int64_t value_length = g.head_dim, ff_shexp = g.n_ff;
    if (!read_int("attention.value_length", value_length, false) ||
        !read_int("expert_shared_feed_forward_length", ff_shexp, false))
        return err;
    if (value_length != g.head_dim)
        return p + "attention.value_length = " + std::to_string(value_length) +
               " and attention.key_length = " + std::to_string(g.head_dim) +
               ": the attention kernels use one head width for both";
    if (ff_shexp != g.n_ff)
        return p + "expert_shared_feed_forward_length = " + std::to_string(ff_shexp) +
               " and expert_feed_forward_length = " + std::to_string(g.n_ff) +
               ": the shared expert is read with the routed experts' width";
    g.n_ff_shexp = ff_shexp;
    // the PLE block's layer: one, of the trunk's linear-attention layers (llama.cpp's reading takes one alone)
    if (f.get(p + "ple.layers") != nullptr) {
        std::vector<uint64_t> layers;
        if (!f.numbers(p + "ple.layers", &layers) || layers.size() != 1 || layers[0] >= (uint64_t) g.n_layers ||
            core::is_qsa_layer(g, (int64_t) layers[0]))
            return p + "ple.layers must name one linear-attention layer of the trunk";
        g.ple_layer = (int64_t) layers[0];
    }
    if (const MetaValue* v = f.get(p + "attention.layer_norm_rms_epsilon")) {
        if (!v->is_num() || !(v->num() > 0)) return p + "attention.layer_norm_rms_epsilon must be a positive number";
        g.rms_eps = v->num();
    }
    if (const MetaValue* v = f.get(p + "rope.freq_base")) {
        if (!v->is_num() || !(v->num() > 1)) return p + "rope.freq_base must be a number above 1";
        g.rope_base = v->num();
    }
    if (const MetaValue* v = f.get("tokenizer.ggml.tokens")) {
        if (v->type != MetaType::ARRAY || v->count == 0) return "tokenizer.ggml.tokens is not a list of tokens";
        g.n_vocab = (int64_t) v->count;
    }

    if (g.n_head % g.n_head_kv != 0)
        return p + "attention.head_count = " + std::to_string(g.n_head) +
               " is not a multiple of head_count_kv = " + std::to_string(g.n_head_kv);
    // GDN's value heads are as wide as its key heads (the state is square)
    if (g.ssm_value_dim != g.ssm_state_size * g.ssm_v_heads)
        return p + "ssm.inner_size = " + std::to_string(g.ssm_value_dim) +
               ", but ssm.state_size x ssm.time_step_rank = " + std::to_string(g.ssm_state_size * g.ssm_v_heads) +
               ": the GDN kernels take square heads";
    g.ssm_conv_channels = 2 * g.ssm_state_size * g.ssm_k_heads + g.ssm_value_dim;
    if (g.n_expert_used > g.n_expert || g.n_expert_used > 64)
        return p + "expert_used_count = " + std::to_string(g.n_expert_used) + ", the router takes 1.." +
               std::to_string(std::min<int64_t>(g.n_expert, 64)) + " of " + std::to_string(g.n_expert) + " experts";
    if (g.n_rot > g.head_dim || g.n_rot > g.idx_key_dim || g.n_rot % 2)
        return p + "rope.dimension_count = " + std::to_string(g.n_rot) + " is not an even slice of the head widths";
    if (std::string e = imrope_sections_problem(f, p, g.n_rot); !e.empty()) return e;

    // The layer split, twice over: the interval, and a ratio per layer that is non-zero (the indexer's pooling
    // block) exactly on the full-attention layers.
    if (const MetaValue* v = f.get(p + "attention.compress_ratios")) {
        // (an integer each: a float entry's MetaValue::u is 0, which would read as the placeholder below)
        if (v->type != MetaType::ARRAY || !meta_type_is_int(v->elem) || v->count != (uint64_t) block_count ||
            v->items.size() != v->count)
            return p + "attention.compress_ratios must list one integer for each of the " +
                   std::to_string(block_count) + " layers";
        // A list of zeros only is a converter's placeholder, not a layer split (#2396: orcarouter's
        // Qwen3.8-Flash-Next-Uncensored GGUFs carry 48 zeros; 0.1.43 never read the key): it is treated as absent
        // and the compiled pooling block is used.  A list with any non-zero entry is checked in full below.
        bool given = false;
        for (int64_t l = 0; l < g.n_layers && !given; ++l) given = v->items[(size_t) l].u != 0;
        if (!given) {
            static std::atomic<bool> said{false};   // the guard runs several times in one process: one line
            if (!said.exchange(true)) {
                std::fprintf(stderr,
                             "lamina: %sattention.compress_ratios is all zeros (a converter's placeholder): "
                             "using the compiled pooling block of %lld cells (#2396)\n",
                             p.c_str(), (long long) g.idx_block);
            }
            return {};
        }
        int64_t block = 0;
        for (int64_t l = 0; l < g.n_layers; ++l) {
            const int64_t r = (int64_t) v->items[(size_t) l].u;
            if ((r != 0) != core::is_qsa_layer(g, l) || r < 0 || (block && r && r != block))
                return p + "attention.compress_ratios[" + std::to_string(l) + "] = " + std::to_string(r) +
                       ", but full_attention_interval = " + std::to_string(g.qsa_interval) + " makes layer " +
                       std::to_string(l) + (core::is_qsa_layer(g, l) ? " full attention" : " linear attention") +
                       (block && r ? " (and the other full-attention layers pool " + std::to_string(block) + ")" : "");
            if (r) block = r;
        }
        if (block) g.idx_block = block;
    }
    return {};
}

/// Returns "" when the compiled kernels can run `g` (its dimensions one of core::kCompiledShapes'), else the first
/// metadata key whose value they are not compiled for, against the shape of the file's width (Flash-Next's where
/// none has it).  The layer count and the vocabulary are free: the engine takes them at run time (the head and the
/// embedding their tensors' shapes); the experts per token are the shape's, and the expert count one the router
/// kernels are compiled for at that (kernels::with_routing: a pruned file's half of Flash-Next's 512).
inline std::string geometry_unsupported(const core::ModelGeometry& g) {
    const int width_shape = core::shape_of_width(g.n_embd);
    const core::ModelGeometry& c = core::kCompiledShapes[width_shape >= 0 ? width_shape : core::kShapeFlashNext];
    struct Pin {
        const char* key;
        int64_t core::ModelGeometry::* field;
    };
    const Pin pins[] = {
        {"embedding_length", &core::ModelGeometry::n_embd},
        {"full_attention_interval", &core::ModelGeometry::qsa_interval},
        {"ssm.state_size", &core::ModelGeometry::ssm_state_size},
        {"ssm.group_count", &core::ModelGeometry::ssm_k_heads},
        {"ssm.time_step_rank", &core::ModelGeometry::ssm_v_heads},
        {"ssm.conv_kernel", &core::ModelGeometry::ssm_d_conv},
        {"ssm.inner_size", &core::ModelGeometry::ssm_value_dim},
        {"attention.head_count", &core::ModelGeometry::n_head},
        {"attention.head_count_kv", &core::ModelGeometry::n_head_kv},
        {"attention.key_length", &core::ModelGeometry::head_dim},
        {"rope.dimension_count", &core::ModelGeometry::n_rot},
        {"attention.indexer.head_count", &core::ModelGeometry::idx_q_heads},
        {"attention.indexer.key_length", &core::ModelGeometry::idx_key_dim},
        {"attention.compress_ratios", &core::ModelGeometry::idx_block},
        {"attention.indexer.top_k", &core::ModelGeometry::idx_top_k},
        {"hyper_connection.count", &core::ModelGeometry::hc},
        {"hyper_connection.low_rank", &core::ModelGeometry::hc_lr},
        {"expert_feed_forward_length", &core::ModelGeometry::n_ff},
        {"expert_used_count", &core::ModelGeometry::n_expert_used},
    };
    for (const Pin& pin : pins)
        if (g.*pin.field != c.*pin.field)
            return std::string("qwen4exp.") + pin.key + " = " + std::to_string(g.*pin.field) +
                   ", the kernels are compiled for " + std::to_string(c.*pin.field);
    // one constant in the norm kernels; the files carry it as an f32, so compare at f32 precision
    if (std::abs(g.rms_eps - c.rms_eps) > 1e-6 * c.rms_eps) {
        char buf[160];
        std::snprintf(buf, sizeof buf,
                      "qwen4exp.attention.layer_norm_rms_epsilon = %g, the kernels are compiled for %g", g.rms_eps,
                      c.rms_eps);
        return buf;
    }
    if (!kernels::with_routing((int) g.n_expert, (int) g.n_expert_used, [](auto, auto) {})) {
        using namespace kernels;
        return "qwen4exp.expert_count = " + std::to_string(g.n_expert) + ", the router kernels are compiled for " +
               std::to_string(kRouteExperts) + " or " + std::to_string(kRoutePrunedExperts) + " at " +
               std::to_string(kRoutePicks) + " a token and " + std::to_string(kRouteA3BExperts) + " at " +
               std::to_string(kRouteA3BPicks);
    }
    return {};
}

namespace detail {
/// `ints`, then `reals`, under `a` (the architecture and a dot): present, integers and numbers; "" or the first that
/// is not
template <size_t NI, size_t NR>
std::string check_keys(const GgufFile& f, const std::string& a, const char* const (&ints)[NI],
                       const char* const (&reals)[NR]) {
    for (const char* k : ints) {
        const MetaValue* v = f.get(a + k);
        if (!v) return "missing " + a + k;
        if (!v->is_int()) return a + k + " is not an integer";
    }
    for (const char* k : reals) {
        const MetaValue* v = f.get(a + k);
        if (!v) return "missing " + a + k;
        if (!v->is_num()) return a + k + " is not a number";
    }
    return {};
}
}   // namespace detail

/// Hy4-flash's keys, present and of their types (integers, reals; arrays: per-layer arrays of `block_count`); the
/// shapes and the rest are lamina/hy4/geometry.hpp's (hy4::read_geometry), which the engine path reads.
inline std::string check_architecture_hy4(const GgufFile& g) {
    const std::string a = "hy_v4_flash.";
    static const char* const nums[] = {
        "block_count",
        "embedding_length",
        "attention.head_count_kv",
        "attention.q_lora_rank",
        "attention.kv_lora_rank",
        "attention.key_length_mla",
        "attention.value_length_mla",
        "rope.dimension_count",
        "expert_count",
        "expert_used_count",
        "expert_feed_forward_length",
        "expert_shared_count",
        "leading_dense_block_count",
        "feed_forward_length",
        "hyper_connection.count",
        "attention.sliding_window",
    };
    static const char* const reals[] = {"rope.freq_base", "rope.freq_base_swa", "attention.layer_norm_rms_epsilon"};
    if (std::string e = detail::check_keys(g, a, nums, reals); !e.empty()) return e;
    const uint64_t n = g.get(a + "block_count")->u;
    for (const char* k : {"attention.head_count", "attention.sliding_window_pattern"}) {
        const MetaValue* v = g.get(a + k);
        if (!v) return "missing " + a + k;
        if (v->type != MetaType::ARRAY || v->count != n) return a + k + " is not an array of block_count values";
    }
    return {};
}

/// Inkling 2's keys in either layout (inkling2: unsloth's files; inkling2_loop: mainline llama.cpp's), present and of
/// their types; the shapes, the loop and the rest are lamina/inkling2/geometry.hpp's (inkling2::read_geometry).
inline std::string check_architecture_inkling2(const GgufFile& f) {
    const MetaValue* arch = f.get("general.architecture");
    if (!arch || (arch->s != "inkling2" && arch->s != "inkling2_loop")) return "not an Inkling 2 model";
    const std::string a = arch->s + ".";
    static const char* const nums[] = {
        "block_count",
        "embedding_length",
        "expert_count",
        "expert_used_count",
        "expert_feed_forward_length",
        "attention.key_length",
        "attention.value_length",
        "attention.sliding_window",
        "attention.relative_length",
        "attention.relative_extent",
        "attention.log_scale_floor",
        "shortconv.l_cache",
        "attn_res.block_size",
        "vocab_size",
        "vocab_size_unpadded",
    };
    static const char* const reals[] = {
        "attention.layer_norm_rms_epsilon", "attention.qk_clip",    "attention.relative_clip",
        "attention.log_scale_alpha",        "activation.situ_beta", "activation.situ_linear_beta",
    };
    if (std::string e = detail::check_keys(f, a, nums, reals); !e.empty()) return e;
    const MetaValue* p = f.get(a + "attention.sliding_window_pattern");
    if (!p || p->type != MetaType::ARRAY) return "missing " + a + "attention.sliding_window_pattern";
    return {};
}

/// Gemma 4's keys, present and of their types; the shapes and the rest are lamina/gemma4/geometry.hpp's
/// (gemma4::read_geometry).
inline std::string check_architecture_gemma4(const GgufFile& f) {
    const std::string a = "gemma4.";
    static const char* const nums[] = {
        "block_count",          "embedding_length",         "context_length",
        "attention.head_count", "attention.key_length",     "attention.key_length_swa",
        "rope.dimension_count", "rope.dimension_count_swa", "attention.sliding_window",
    };
    static const char* const reals[] = {"attention.layer_norm_rms_epsilon", "rope.freq_base", "rope.freq_base_swa"};
    if (std::string e = detail::check_keys(f, a, nums, reals); !e.empty()) return e;
    for (const char* k : {"attention.sliding_window_pattern", "attention.head_count_kv", "feed_forward_length"})
        if (!f.get(a + k)) return "missing " + a + k;
    return {};
}

/// The architecture guard: "" when the engine can read the model whose metadata shard is `f`, else the first problem.
/// Qwen3.8-Flash-Next (qwen4exp) is read and checked against the shape the kernels are compiled for; Qwen3.6-35B-A3B
/// (qwen35moe) and Qwen3.8-27B (qwen35) must carry every key their geometry is read from (core::geometry_from_gguf),
/// Hy4-flash, Inkling 2 and Gemma 4 the keys their paths read (check_architecture_hy4, check_architecture_inkling2,
/// check_architecture_gemma4); in every family an end-of-text token id is an integer.
inline std::string check_architecture(const GgufFile& f) {
    const MetaValue* arch = f.get("general.architecture");
    if (!arch) return "missing general.architecture";
    // the ids an answer ends with, as llama.cpp takes them: integers, or the file is refused (a float's would read 0)
    for (const char* key : {"tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id"})
        if (const MetaValue* v = f.get(key); v && !v->is_int()) return std::string(key) + " is not an integer";
    const ModelFamily family = model_family_from_arch(arch->s);
    if (family == ModelFamily::Qwen35Moe) return check_architecture_qwen35(f, "qwen35moe", true);
    if (family == ModelFamily::Qwen35) return check_architecture_qwen35(f, "qwen35", false);
    if (family == ModelFamily::HyV4Flash) return check_architecture_hy4(f);
    if (family == ModelFamily::Inkling2) return check_architecture_inkling2(f);
    if (family == ModelFamily::Gemma4) return check_architecture_gemma4(f);
    core::ModelGeometry g;   // anything else is refused by name by read_geometry
    std::string err = read_geometry(f, g);
    if (err.empty()) err = geometry_unsupported(g);
    return err;
}

/// One tensor of a layout table: its GGUF name, its GGUF shape, and whether a file may leave it out
struct TensorWant {
    std::string name;
    std::vector<int64_t> shape;
    bool optional = false;
};

/// Every entry of `want` present in `m` (all shards) with its shape (a dimension of 1 past either's last ignored, as
/// llama.cpp's loader ignores it), inside its file, of a type with a known block size (an optional one may be missing),
/// and with `complete` no tensor the table does not name: "" when they hold, else what does not (the first in the
/// table's order).  `title` names the layout in the messages ("the Qwen3.6-35B-A3B layout", "Hy4-flash's layout");
/// `checked` counts the entries found.
inline std::string check_tensor_table(const GgufModel& m, const std::vector<TensorWant>& want, const std::string& title,
                                      bool complete, size_t* checked = nullptr) {
    std::set<std::string> named;
    size_t n = 0;
    for (const TensorWant& w : want) {
        named.insert(w.name);
        size_t s = 0;
        const TensorInfo* t = m.find(w.name, &s);
        if (!t) {
            if (w.optional) continue;
            return "missing " + w.name;
        }
        // as llama.cpp's loader compares them (check_tensor_dims): a dimension past either's last is 1, so a
        // vector written [N, 1] is the table's [N]
        bool same = true;
        for (size_t i = 0; same && i < std::max(t->shape.size(), w.shape.size()); ++i)
            same = (i < t->shape.size() ? t->shape[i] : 1) == (i < w.shape.size() ? (uint64_t) w.shape[i] : 1);
        if (!same) {
            std::string got, wanted;
            for (uint64_t x : t->shape) got += (got.empty() ? "" : ", ") + std::to_string(x);
            for (int64_t x : w.shape) wanted += (wanted.empty() ? "" : ", ") + std::to_string(x);
            return w.name + " is [" + got + "], " + title + " wants [" + wanted + "]";
        }
        if (!m.in_bounds(*t, s))
            return w.name + " (" + t->type_name() + ") has no known size inside " + m.shard(s).path();
        ++n;
    }
    if (complete)
        for (size_t s = 0; s < m.size(); ++s)
            for (const TensorInfo& t : m.shard(s).tensors())
                if (!named.count(t.name)) return t.name + " is not in " + title;
    if (checked) *checked = n;
    return {};
}

}   // namespace lamina
