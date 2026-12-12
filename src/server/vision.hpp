// src/server/vision.hpp - the resident image encoder (upstream's Vision, serve/server.py).
//
// The engine's encoder (include/lamina/vision, on the model's mmproj file) in this process: on a GPU the engine's own
// kernels, on a card the config names, its memory taken before the engine sizes its caches; on the CPU a ggml graph.
// A picture's embeddings are written to a file the engine reads and cached by the picture's hash, so a conversation
// that sends the same picture every turn (most clients do) encodes it once.  A video (Qwen's and Hy4-flash's
// projectors) is planned as its model's processor plans it (include/lamina/vision/video.hpp), its frames read through
// ffmpeg (video.hpp) and encoded a group at a time into one file, a record a group, cached by the video's key.  A
// picture or video a client uploads (POST /v1/media) is kept in the same folder and named by "lamina-media:<id>"
// after that, so a chat app's conversation carries a reference every turn, not the bytes; its rows are found by the
// id (its bytes' hash) without the upload being read, and an earlier turn's upload this server no longer has leaves
// its reference in its place, as text.  With a "cache_dir" (--vision-cache-dir) the uploads and the bytes of the
// picture and video URLs downloaded are kept in that folder by their hash, across restarts (media_cache.hpp): an
// upload named after a restart is still there, and a URL whose rows are gone is read from it, not downloaded again
// while its server says it is unchanged (an earlier turn's: not asked).  A local file a request names (a path or a
// file:// URL) is read where the server's "media_path" (--media-path) holds it; without one any file, unless the server
// listens beyond this computer (then none).  A URL is fetched only from a public address unless
// "media_allow_private_urls"
// (--media-allow-private-urls) is set.  A picture's or video's
// http(s) URL is remembered with its bytes' hash and its server's validators: named again while its rows are cached,
// it is reused without a request while its server's Cache-Control max-age or Expires says it is fresh, then asked for
// with the validators, and an unchanged one (304) is not downloaded again.  A build without the
// encoder (LAMINA_BUILD_VISION=OFF) has the class and refuses to make one.
#pragma once

#include "json.hpp"
#include "media_cache.hpp"
#include "sync.hpp"
#include "video.hpp"

#include "lamina/platform/spill.hpp"

#include <atomic>
#include <chrono>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace lamina {

/// an image URL or file is read up to this much (the web app attaches pictures of up to 20 MB)
inline constexpr size_t kImageBytesMax = 32u << 20;
inline constexpr int kImageFetchTimeoutS = 60;   ///< an image URL's download
/// the pixels a picture the server decodes may have: Pillow's limit (twice Image.MAX_IMAGE_PIXELS), where it
/// refuses a decompression bomb
inline constexpr uint64_t kImagePixelsMax = 178956970;
/// an upload's reference, where a picture's or a video's URL goes: kMediaScheme + its id
inline constexpr std::string_view kMediaScheme = "lamina-media:";
/// the uploads kept at most, the least recently used leaving first (never the newest)
inline constexpr uintmax_t kMediaBytesMax = (uintmax_t) 4 << 30;
/// the largest video an http(s) URL may download, where the section's "video_max" sets none
inline constexpr uint64_t kVideoMaxDefault = (uint64_t) 1 << 30;
/// the picture and video URLs remembered (their bytes' hashes and validators) at most
inline constexpr size_t kUrlFilesMax = 256;
/// the videos' probes kept at most (each by its file's key), so that a video checked before its request
/// (POST /v1/media/check) and planned again by it is probed once: a Matroska file's frames are its packets counted, the
/// whole file read
inline constexpr size_t kProbesMax = 64;

/// an earlier turn's picture or video by URL whose rows this server no longer holds (a restart, an eviction), or by an
/// upload's reference that it no longer has: it is not fetched again (the model answered it; the history holds that),
/// and leaves the prompt with its URL or reference in its place; what() says why, for the log
struct MediaNotHeld : std::invalid_argument {
    using std::invalid_argument::invalid_argument;
};

/// a request's video, before the turn: its plan, then its frames
struct VideoJob {
    std::string key;   ///< the video's (VideoFile::key, with its range): an encoded one is found by it
    std::shared_ptr<VideoFile> file;
    VideoInfo info;
    int64_t first = 0;             ///< the range's first frame (0: the whole video), where the reading seeks
    std::vector<int64_t> frames;   ///< the plan's frames in order (an index can repeat)
    int width = 0, height = 0, per_group = 1, group_tokens = 0;
    std::vector<double> times;                  ///< each group's time in seconds
    std::vector<std::vector<uint8_t>> pixels;   ///< the frames read and resized (read_video), as `frames`
    bool cached = false;                        ///< the encoder had its rows when it was planned
    std::shared_ptr<void> pin;                  ///< (cached) its rows held until the request is done with them
    int groups() const { return per_group > 0 ? (int) (frames.size() / (size_t) per_group) : 0; }
};

/// a request's picture or video, in prompt order
struct Medium {
    std::string source;   ///< a picture's: what load() reads, or its bytes (`is_bytes`)
    bool is_bytes = false;
    std::shared_ptr<VideoJob> video;   ///< a video's, planned (and read) before the turn
    /// a picture whose URL's server said it is unchanged: its cached rows (file, tokens), held by `pin` until the
    /// request is done with them (none of the cache's evictions takes it)
    std::optional<std::pair<std::string, int64_t>> cached;
    std::shared_ptr<void> pin;
};

/// a medium's embeddings: its file (a record a picture, one each group of a video's), each record's rows and the key
/// the engine matches it by (16 hex digits)
struct EncodedMedium {
    std::string file;
    std::vector<int64_t> rows;
    std::vector<std::string> keys;
};

class Vision {
public:
    /// the config's "vision" section (mmproj, gpu, cuda_device, threads, max_tokens, min_tokens, q8, lend, ffmpeg,
    /// ffprobe, video_max, temp_dir, cache_dir, cache_dir_max_size; its paths absolute), with the server's own
    /// "media_path" (absolute, or "/") and "media_allow_private_urls" beside them, and "media_local_files" false where
    /// a request's local files are refused (a server listening beyond this computer without a "media_path"); loaded now
    /// unless `lazy`. std::runtime_error when the build has no encoder, the projector is not one it reads, its GPU is
    /// not there, "video_max" is not a size or is over half the RAM without a "temp_dir", that folder or the
    /// "cache_dir" cannot be used, "cache_dir_max_size" is not a size, or "media_path" is not a folder.
    explicit Vision(const json& cfg, bool lazy = false);
    /// "lend": on a GPU the encoder holds nothing between pictures.  For a request's new pictures it is loaded into
    /// VRAM `lend` gets from the engine (Engine::lend: its expert cache's last slots on that card, which a prompt's
    /// buffers take too) and `unlend` gives back; where the engine lends none, into the card's free VRAM; where
    /// that has no room, the CPU encodes.  Set once the engine exists, and called under the service's turn.
    using Lend = std::function<void*(int device, uint64_t bytes, std::string& why)>;
    void set_lender(Lend lend, std::function<void()> unlend);
    /// whether it borrows ("lend" with a GPU)
    bool lends() const { return lend_; }
    /// a borrowing encoder, the engine running: a picture at the projector's limit through a loan, so that the
    /// first picture's time is a picture's; the log says what the loan took
    void warm_up();
    /// for good (#914): the encoder's memory goes back and its directory (one .sve file per picture) with it
    ~Vision();
    bool alive();
    /// frees the encoder (its RAM, or its VRAM: the process keeps its CUDA context on the card); the encoded
    /// pictures stay cached on disk
    void unload();
    /// loads it again after an unload; the cache is kept
    void restart();
    void close();
    /// a picture's bytes from a data: URL or a local file, a file's at most kImageBytesMax (std::invalid_argument when
    /// it cannot; an http(s) URL is fetch_picture()'s)
    static std::string load(const std::string& source);
    /// A picture's http(s) URL as a request's Medium, outside the turn: its bytes (at most kImageBytesMax), or, where
    /// it was downloaded before and its rows are cached, those rows (Medium::cached): with no request while its
    /// server's freshness holds, else when its server answers its validators (ETag, Last-Modified) with 304.  An
    /// `earlier` turn's is never asked for: its cached rows, else MediaNotHeld.  std::invalid_argument when it cannot
    /// be read.
    Medium fetch_picture(const std::string& url, bool earlier = false);
    /// An earlier turn's upload (its lamina-media: reference) as a request's Medium: its cached rows (held as
    /// fetch_picture's), else the reference, for encode() to read the upload; MediaNotHeld where this server has
    /// neither (a restart, an eviction): the model answered it, the history holds that
    Medium earlier_upload(const std::string& ref);
    /// the formats the encoder's decoder reads pass through (PNG, BMP, GIF, WebP, a JPEG stored upright); any other is
    /// converted (stb_image's others, then Windows' codecs, then ffmpeg's: TIFF, AVIF, HEIF, ...), a JPEG stored turned
    /// (its EXIF Orientation) is turned upright (std::invalid_argument when it cannot be read, or has over
    /// kImagePixelsMax)
    std::string normalize(const std::string& data);
    /// "" where the encoder takes videos (Qwen's and Hy4-flash's projectors, with ffmpeg), else why not
    std::string video_refusal();
    /// ffmpeg and ffprobe for the pictures ffmpeg converts: the encoder's, or the config's before it starts
    FfmpegTools picture_ffmpeg();
    /// A video planned, outside the turn: its file opened (a URL's bytes downloaded), its stream probed (or its probe
    /// kept: probed()), its frames, their size and its groups settled as its model's processor settles them, or its
    /// rows found in the cache. Its
    /// part from `start` to `end` seconds alone where either is 0 or more (vision::VideoRange).
    /// std::invalid_argument when it cannot be read.
    /// An http(s) URL in an `earlier` turn is never asked for: its cached rows, else MediaNotHeld; an upload's rows
    /// are found by its id before its file is, and one in an `earlier` turn that this server no longer has is
    /// MediaNotHeld too.
    std::shared_ptr<VideoJob> plan_video(const std::string& source, bool is_bytes, double start = -1, double end = -1,
                                         bool earlier = false);
    /// its frames decoded and resized (bicubic, a thread each of half the CPU's), outside the turn; nothing for a
    /// video the cache holds
    void read_video(VideoJob& job, Cancel* cancel);
    /// the pictures and videos of one request in prompt order (a picture: encode()): the files of its earlier ones
    /// are never evicted for a later one (#1072); a request whose client left encodes no more (#1999: ClientGone)
    std::vector<EncodedMedium> encode_all(const std::vector<Medium>& media, Cancel* cancel);
    /// (its embeddings file, its image tokens); `source`: what load() reads, or the picture's bytes (`is_bytes`);
    /// `keep`: files the caller still needs.  An upload's reference is looked up by its id (its bytes' hash) before its
    /// file is read: one whose rows are cached is not read at all.
    std::pair<std::string, int64_t> encode(const std::string& source, bool is_bytes = false,
                                           const std::vector<std::string>& keep = {});
    /// a picture's or video's bytes kept (the same bytes again: the one file) -> its id, 32 hex digits of their
    /// SHA-256: in the cache folder where there is one (and they fit), else this process's own
    /// (std::invalid_argument for none, std::runtime_error when they cannot be written)
    std::string put_media(const std::string& bytes);
    /// an upload's size, where this server has it (made the most recently used; the cache folder's too)
    std::optional<uintmax_t> media_bytes(const std::string& id);
    /// `source` as load() and open_video() read it: an upload's reference as its file's path, anything else as it is
    /// (std::invalid_argument for an upload this server does not have)
    std::string resolve_media(const std::string& source);
    /// files of the caches (encode_all's) a request's list names: none of them leaves a cache until release()
    void hold(const std::vector<std::string>& files);
    void release(const std::vector<std::string>& files);
    /// the folder whose files alone requests may name ("" or "/": any file): the server's "media_path"
    const std::string& media_path() const { return media_path_; }
    /// whether requests may name local files at all (not: listening beyond this computer without a "media_path")
    bool local_files() const { return local_files_; }
    std::string dir;   ///< the pictures' files: a path without a space (#480: the GENI line splits at spaces)

private:
    std::string media_path_;      ///< "media_path"
    bool local_files_ = true;     ///< "media_local_files"
    bool private_urls_ = false;   ///< "media_allow_private_urls": URLs may name private or local addresses
    /// `source` as load() and open_video() read it: a data: URL as it is, an upload's reference as its file, a path
    /// or a file:// URL where media_path holds it (media_path_file; `what`: "an image", "a video")
    std::string readable(const std::string& source, const char* what);
    lamina::platform::SpillDir own_dir_;   ///< `dir`: this process's folder (work_dir)
    struct Loaded;                         ///< an encoder: its GPU kept from the engine's resets, or the loan it is in
    struct Plan;                           ///< what the section asks for, settled at the start
    void start();
    /// `file` held from the caches' evictions and the cache folder's pruning until the pointer goes
    std::shared_ptr<void> pinned(const std::string& file);
    /// (mu_ taken) `job` as the cache's entry for `key`, where it has one
    bool cached_video(VideoJob& job, const std::string& key);
    /// the video `file`'s probe (probe_video), kept by its key (kProbesMax)
    VideoInfo probed(const VideoFile& file);
    /// (mu_ taken) the cached rows of the picture `key` (the hash of the bytes it came as, or of those the encoder
    /// read) in `m`, held until the request is done with them and made the most recently used; false for none
    bool held_picture(const std::string& key, Medium& m);
    /// a video's groups through the encoder into its file (mu_ held by the caller's lock)
    EncodedMedium encode_video(VideoJob& job, const std::vector<std::string>& keep);
    /// the encoder for a picture (mu_ held): the resident one, or a borrowing one's lease, made now
    void* encoder_now(std::string& err);
    void lease_end();

    json cfg_;
    std::unique_ptr<Plan> plan_;
    std::unique_ptr<Loaded> loaded_;   ///< the resident encoder; a borrowing one's lease, for a request's pictures
    std::unique_ptr<Loaded> cpu_;      ///< borrowing: the CPU's encoder, once a picture found no VRAM
    bool lend_ = false;
    int holds_ = 0;   ///< encode_all runs: a lease stays for its pictures
    Lend lender_;
    std::function<void()> unlender_;
    std::atomic<bool> alive_{false};
    std::mutex mu_;   ///< the encoder and the cache:
                      ///< a picture at a time
    /// an encoded picture: `key` the hash of the bytes the encoder reads (its file's name), `sent` that of the bytes a
    /// request last sent it as (where normalize() changed them: a JPEG turned upright, a format converted)
    struct Picture {
        std::string key, sent;
        std::pair<std::string, int64_t> enc;   ///< (file, tokens)
    };
    std::vector<Picture> cache_;   ///< oldest first
    struct Upload {
        std::string id, path;
        uintmax_t bytes = 0;
    };
    std::mutex media_mu_;
    std::vector<Upload> media_;   ///< the uploads this process keeps itself, the least recently used first
    std::unique_ptr<MediaCache> media_cache_;   ///< "cache_dir"'s folder (none: no cache folder)
    /// (media_mu_ taken) an upload's file, made the most recently used: this process's own, else the cache folder's;
    /// "" for none
    std::string media_file(const std::string& id);
    /// a URL's bytes `key` read from the cache folder (none: "")
    std::string kept_picture(const std::string& key);
    /// a URL's download kept in the cache folder by its hash, where there is one
    void keep_download(const std::string& key, std::string_view bytes);
    /// a video URL's download moved into the cache folder by its hash, where there is one: `f` then names that file
    void keep_download(VideoFile& f);
    /// a URL downloaded: its bytes' hash (a video's file key, a picture's `sent`), the validators and the caching
    /// headers its server gave, and until when it is fresh (used without asking)
    struct UrlFile {
        std::string url, key, etag, modified, cache_control, expires;
        std::chrono::steady_clock::time_point fresh_until{};
    };
    std::vector<UrlFile> url_files_;   ///< (media_mu_) the least recently downloaded first
    /// a URL's last download: its key, its validators as a conditional request's headers, whether it is still fresh
    struct UrlCheck {
        std::string key;
        HttpHeaders validators;
        bool fresh = false;
    };
    /// (media_mu_ taken) what `url`'s last download left
    UrlCheck url_file(const std::string& url);
    /// (media_mu_ taken) `url` downloaded as `key`: its server's reply's validators and freshness
    void remember_url(const std::string& url, const std::string& key, const HttpReply& reply);
    /// (media_mu_ taken) `url` unchanged (a 304): the reply's validators and caching headers over the stored ones,
    /// its freshness from them
    void refresh_url(const std::string& url, const HttpReply& reply);
    uint64_t video_max_ = kVideoMaxDefault;   ///< "video_max"
    lamina::platform::SpillDir temp_own_;     ///< "temp_dir"'s folder of this process (none: downloads in RAM)
    std::string temp_dir_;
    /// where a video's or an upload's bytes are written for a while: "temp_dir"'s folder, else `dir`
    const std::string& temp_files() const { return temp_dir_.empty() ? dir : temp_dir_; }
    /// (media_mu_ held) the upload `id`, made the most recently used, or none
    Upload* touch_media(const std::string& id);
    /// a video's rows and plan
    struct VideoEntry {
        EncodedMedium enc;
        VideoJob plan;   ///< (no file, no pixels)
        uintmax_t bytes = 0;
    };
    std::vector<std::pair<std::string, VideoEntry>> video_cache_;   ///< key -> its rows, oldest first
    std::deque<std::pair<std::string, VideoInfo>> probes_;          ///< (mu_) a file's key -> its probe, oldest first
    std::mutex use_mu_;                     ///< in_use_ (beside mu_: a request's end waits for no encoding)
    std::map<std::string, int> in_use_;     ///< hold()'s files: the requests that name each
    bool in_use(const std::string& file);   ///< (a cache's eviction)
    FfmpegTools ff_;
};

/// whether this build has the image encoder (LAMINA_BUILD_VISION)
bool vision_built();
/// what a build without it says of itself
const char* vision_not_built();
/// a projector file's type (clip.projector_type; "" for a file that names none or cannot be read)
std::string projector_type(const std::string& mmproj);
/// the types the encoder reads: qwen3vl_merger (Qwen3.8-Flash-Next, Qwen3.6-35B-A3B, Qwen3.8-27B), hy_v4_flash,
/// inkling2v (Inkling 2 Mini), gemma4v (Gemma 4 E2B, E4B, 26B-A4B and 31B) and gemma4uv (Gemma 4 12B)
inline constexpr const char* kProjectorTypes[] = {"qwen3vl_merger", "hy_v4_flash", "inkling2v", "gemma4v", "gemma4uv"};
/// the encoder's types in words: "qwen3vl_merger, hy_v4_flash, ... and gemma4uv"
std::string projector_types_text();
bool projector_type_read(const std::string& type);
/// why the image encoder would refuse the projector file, from its header as its load reads it (vision::Projector's
/// open: its type, its tower's shape, tensors the encoder does not read); "" where it reads it, or in a build without
/// the encoder
std::string projector_refusal(const std::string& mmproj);
/// a path in Windows' device or object namespace (\\.\pipe\x, \\?\C:\x, \??\UNC\x), which names no file to read
bool device_path(const std::string& path);
/// a network share's path (\\host\share\x, //host/share/x), not a device's
bool share_path(const std::string& path);
/// a file's path from a path or a file:// URL (as urllib's url2pathname reads one: file://host/share/x is
/// \\host\share\x); a network share's is read on Windows, as \\host\share\x. std::invalid_argument for a device's path,
/// or a share's off Windows (`what`: "an image", "a video", for the message)
std::string media_file_path(const std::string& source, const char* what);
/// whether `media_path` (the server's "media_path", --media-path) names "/" (or "\"): any file, on every system
bool media_path_any(const std::string& media_path);
/// The file a request's path or file:// URL names (media_file_path), where the server's `media_path` lets it be read:
/// none ("", the default) or "/" takes any file as it is; a folder takes the files in it alone (a relative path from
/// it; compared by the paths' text, ".." resolved, a symbolic link in the folder followed; without case on Windows).
/// std::invalid_argument saying why not.
std::string media_path_file(const std::string& source, const std::string& media_path, const char* what);
/// where one request's list of its pictures' and videos' files goes: the encoder's own directory
std::string media_list_path(const std::string& vision_dir);
/// `parts` (the encoder's files, in prompt order) as the list the engine reads in place of one file of rows
/// (program/serve_io.hpp, read_vision_records: "SVL1", then a path a line)
void write_media_list(const std::string& path, const std::vector<std::string>& parts);
/// a timeout from the environment (LAMINA_ENGINE_STALL_S ...): seconds, nullopt for no limit (0 or less)
std::optional<double> timeout_env(const char* name, double dflt);

}   // namespace lamina
