// include/lamina/core/gguf_loader.hpp - a model's GGUF tensors into a path's memory (the qwen35, Hy4-flash and
// Inkling 2 paths): a tensor found by name (a missing one ends the run), the ones a path wants read ahead in large
// pieces, a tensor's bytes on the device with a zeroed tail, its values as floats on the host or the device (the
// path's WeightArena); and the parallel upload of many tensors' bytes through pinned staging (Flash-Next's dense
// matrices, the qwen35 path's), or of pieces its caller writes there (a draft layer's experts).
#pragma once

#include "lamina/artifact/gguf_reader.hpp"
#include "lamina/core/weight_arena.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

namespace lamina::platform {
class FileAt;
}

namespace lamina::core {

/// A matrix on the device in its GGUF blocks: n_out rows of n_in values of ggml type `type`
struct Mat {
    const uint8_t* d = nullptr;
    int type = -1;
    int n_in = 0, n_out = 0;
};
/// Tensor `t`'s matrix shape and type, its data not placed yet
inline Mat mat_shape(const TensorInfo& t) {
    Mat m;
    m.type = (int) t.type;
    m.n_in = (int) t.shape[0];
    m.n_out = (int) t.rows();
    return m;
}

/// A routed expert's stride in an array of them: `bytes` (its blob, with whatever a path keeps after it) rounded up to
/// whole blocks of both its matrices' types (the expert kernels step from one expert to the next by blocks) and to
/// `align` - each path's own, since another moves the blobs
inline size_t expert_stride(int gu_type, int d_type, size_t bytes, size_t align) {
    auto block = [](int type) {
        int elems = 0, b = 0;
        return lamina::block_geometry((uint32_t) type, elems, b) && b > 0 ? (size_t) b : (size_t) 1;
    };
    const size_t unit = std::lcm(std::lcm(block(gu_type), block(d_type)), align);
    return (bytes + unit - 1) / unit * unit;
}

/// Whether tensor_floats reads `t`: F32, BF16, F16, or Q8_0 of whole blocks (the rule the file checks hold a path's
/// float vectors to).
bool tensor_floats_reads(const lamina::TensorInfo& t);
/// `t`'s values as floats from its bytes `src` (F32 as it is, BF16 / F16 widened, Q8_0 scaled); false for a type
/// tensor_floats_reads refuses.
bool tensor_floats(const lamina::TensorInfo& t, const uint8_t* src, std::vector<float>& h);

/// One upload of upload_parallel: `bytes` from `src` (host memory or a mapping) to `dev` on the current device
struct Upload {
    void* dev;
    const uint8_t* src;
    uint64_t bytes;
};
/// The threads of an upload through pinned staging (upload_pieces, upload_parallel, upload_filled)
inline constexpr size_t kUploadThreads = 8;
/// Piece i of upload_pieces: written into `stage` (`stage_bytes` at most), its bytes and their place on the current
/// device set; false with why in `why`.  Called from several threads at once.
using UploadPiece = std::function<bool(size_t i, uint8_t* stage, void*& dev, uint64_t& bytes, std::string& why)>;
/// `count` pieces into the current device's memory from up to kUploadThreads threads, each with a stream and two
/// halves of `stage_bytes` of pinned staging (pageable where the driver pins no more): a thread writes a piece into one
/// half (`piece`: a copy, a read, a conversion) and sends it while it writes the next into the other.  The copies go
/// after the caller's work on the default stream (a zeroing of their places); all have landed when it returns.  False
/// with why in `err`: a piece's own (what it throws too), else `what` and the CUDA error.
bool upload_pieces(size_t count, uint64_t stage_bytes, const UploadPiece& piece, const char* what, std::string& err);
/// The jobs' bytes into the current device's memory in 8 MiB pieces, upload_pieces' way: a thread copies a piece from
/// the source (taking a mapping's page faults) into its staging.  False with why in `err`, `what` naming the upload.
bool upload_parallel(const std::vector<Upload>& jobs, const char* what, std::string& err);
/// A file's bytes to send: `bytes` at `offset` of `file` to `dev`
struct FileUpload {
    void* dev;
    const lamina::platform::FileAt* file;
    uint64_t offset;
    uint64_t bytes;
};
/// upload_parallel's way, each piece read from its file straight into a thread's staging: a mapping's pages come a
/// fault at a time, which took the upload twice as long or more from the file cache here.
bool upload_files(const std::vector<FileUpload>& jobs, const char* what, std::string& err);
/// Each shard of `model` to read at offsets (FileAt, through the file cache) as `files`; false with why in `err`
bool shard_readers(const lamina::GgufModel& model, std::vector<lamina::platform::FileAt>& files, std::string& err);
/// Piece i of upload_filled written into `stage`; false with why in `why`.  Called from several threads at once.
using UploadFill = std::function<bool(size_t i, uint8_t* stage, std::string& why)>;
/// `n` pieces of `bytes` bytes at `dev`, `dev` + bytes, ... on the current device, upload_parallel's way, each one
/// written into the staging by `fill` (a conversion on those threads: an expert's blob from a model's tensors).  False
/// with why in `err`: a fill's own, else `what` and the CUDA error.
bool upload_filled(void* dev, size_t n, uint64_t bytes, const UploadFill& fill, const char* what, std::string& err);

/// A model's tensors by name, for a path's load: those it places on a device in `arena` (the path's model's)
class GgufLoader {
public:
    GgufLoader(const lamina::GgufModel& model, WeightArena& weights) : gm(model), arena(weights) {}
    GgufLoader(const GgufLoader&) = delete;
    GgufLoader& operator=(const GgufLoader&) = delete;

    const lamina::GgufModel& gm;
    WeightArena& arena;

    /// Every tensor `want` takes, read in large pieces into host memory (read_slices on `threads` threads, past the
    /// OS file cache with `uncached`): a copy out of the mapping faults its pages in a few at a time.  Without the
    /// host memory for them (more than the RAM the system has available, or refused), the mapping's (true); false when
    /// a read fails.  A read-ahead before is dropped first.
    bool read_ahead(const std::function<bool(const std::string&)>& want, int threads, bool uncached, std::string& e);
    /// The read-ahead freed (the mapping's from here)
    void drop_ahead();
    /// The tensor (its shard in *s): a missing one is said and ends the run (Fatal{1})
    const lamina::TensorInfo* find(const std::string& name, size_t* s = nullptr) const;
    bool has(const std::string& name) const { return gm.find(name) != nullptr; }
    /// Its bytes on the host: the read-ahead's, else the mapping's
    const uint8_t* host(const std::string& name, const lamina::TensorInfo** ti = nullptr) const;
    /// Its bytes on the current device with kWeightPad zero bytes after them (the arena's)
    uint8_t* device_bytes(const std::string& name, const lamina::TensorInfo** ti = nullptr) const;
    /// The same buffer with its zeroed tail, the bytes' copy queued in `jobs` for upload_parallel (on this device)
    uint8_t* device_room(const std::string& name, std::vector<Upload>& jobs,
                         const lamina::TensorInfo** ti = nullptr) const;
    /// Its values as floats (tensor_floats; another type is said and ends the run)
    std::vector<float> floats(const std::string& name) const;
    /// ... on the current device
    const float* f32(const std::string& name) const { return arena.floats(floats(name)); }

private:
    std::map<const lamina::TensorInfo*, const uint8_t*> pre_;   // tensors read ahead
    std::unique_ptr<uint8_t[]> pre_buf_;
};

}   // namespace lamina::core
