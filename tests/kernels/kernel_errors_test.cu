// tests/kernels/kernel_errors_test.cu - the kernels' errors reach their callers and never end the process (lamina's
// server runs the engine on a thread of its own: an engine's error ends that engine): an argument a wrapper refuses as
// std::invalid_argument, before anything is launched; an error a launch's check finds (here a failed runtime call's,
// left pending) as std::runtime_error, which takes it off the thread; and the device works on after both.  A GPU,
// well under a second; no device: skipped (77).
#include "lamina/artifact/ggml_type.hpp"
#include "lamina/kernels/dequant_f16.hpp"
#include "lamina/kernels/draft_proxy.hpp"
#include "lamina/kernels/fused_gdn.hpp"
#include "lamina/kernels/fused_gr.hpp"
#include "lamina/kernels/gemm.hpp"
#include "lamina/kernels/iq_kernels.hpp"
#include "lamina/kernels/mapped_copy.hpp"
#include "lamina/kernels/native_gr_postops.hpp"
#include "lamina/kernels/native_mma.hpp"
#include "lamina/kernels/native_mmvq.hpp"
#include "lamina/kernels/native_router.hpp"
#include "lamina/kernels/nvfp4_gemm.hpp"
#include "lamina/kernels/qsa_decode_attn.hpp"
#include "lamina/kernels/qsa_select.hpp"
#include "lamina/kernels/quantize_act.hpp"
#include "lamina/kernels/s2_expert_grouped.hpp"
#include "lamina/kernels/sampler.hpp"
#include "lamina/kernels/verify_kernels.hpp"
#include "lamina/prefill/kernels.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <exception>
#include <functional>
#include <stdexcept>
#include <string>

namespace {

namespace K = lamina::kernels;

constexpr int64_t kFloats = 1024;   // the device buffer's floats: room for every valid call below
// the tensor-core products' zeroed buffer: a Q6_K matrix of 2,048 rows of 512 values (the table's least rows on the
// tensor cores), the columns' interleaved copy at 1 MiB, the outputs at 1.5 MiB
constexpr size_t kMmaBytes = 2u << 20, kMmaIl = 1u << 20, kMmaY = 3u << 19;
constexpr int kMmaIn = 512, kMmaOut = 2048, kMmaQ80In = 768;
constexpr int kBadType = 999;   // no ggml type
int g_fail = 0;

void check(bool ok, const char* what, const std::string& detail) {
    std::printf("  %s %s: %s\n", ok ? "ok  " : "FAIL", what, detail.c_str());
    if (!ok) ++g_fail;
}

/// Whether `call` throws an E (its message in `what`); "returned" or another exception's message otherwise
template <class E> bool throws(const std::function<void()>& call, std::string& what) {
    try {
        call();
    } catch (const E& e) {
        what = e.what();
        return true;
    } catch (const std::exception& e) {
        what = std::string("another exception: ") + e.what();
        return false;
    }
    what = "returned";
    return false;
}

struct Case {
    const char* name;
    std::function<void()> call;
};

}   // namespace

int main() {
    std::printf("kernel_errors_test\n");
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("no CUDA device: skipped\n");
        return 77;
    }
    float* buf = nullptr;       // floats, zeroed: every valid call's input and output
    int32_t* ids = nullptr;     // zeroed ids: row 0
    uint8_t* bytes = nullptr;   // zeroed blocks
    uint8_t* mma = nullptr;     // zeroed: the tensor-core products' matrices, copies and outputs
    cudaStream_t s = nullptr;
    if (cudaMalloc((void**) &buf, kFloats * sizeof(float)) != cudaSuccess ||
        cudaMalloc((void**) &mma, kMmaBytes) != cudaSuccess || cudaMemset(mma, 0, kMmaBytes) != cudaSuccess ||
        cudaMalloc((void**) &ids, kFloats * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc((void**) &bytes, kFloats * sizeof(float)) != cudaSuccess || cudaStreamCreate(&s) != cudaSuccess ||
        cudaMemset(buf, 0, kFloats * sizeof(float)) != cudaSuccess ||
        cudaMemset(ids, 0, kFloats * sizeof(int32_t)) != cudaSuccess ||
        cudaMemset(bytes, 0, kFloats * sizeof(float)) != cudaSuccess) {
        std::printf("FAIL: the buffers\n");
        return 1;
    }

    std::printf("refused arguments: std::invalid_argument, nothing launched\n");
    K::SamplerParams penalized;
    penalized.penalty_last_n = 64;   // with no history
    K::SamplerParams greedy;
    greedy.greedy = true;
    float* const* tab = reinterpret_cast<float* const*>(bytes);   // a state table (refused before it is read)
    const auto router = [&] {   // a verify_router call it takes, which each case below breaks one way
        K::VerifyRouterArgs a;
        a.x = buf;
        a.w = (const uint16_t*) bytes;
        a.logits = a.weights = buf;
        a.ids = ids;
        a.seq = (uint32_t*) ids;
        a.counter = (unsigned*) ids;
        a.n_tok = 1;
        a.n_embd = 512;
        a.n_expert = 512;
        return a;
    };
    const Case refused[] = {
        {"copy_from_mapped_multi, 9 copies", [&] { K::copy_from_mapped_multi(nullptr, 9, s); }},
        {"doorbell_publish, k 1025", [&] { K::doorbell_publish(buf, ids, buf, 1, 1025, buf, ids, buf, nullptr, s); }},
        {"fetch_blobs, 15-byte blobs", [&] { K::fetch_blobs(nullptr, ids, bytes, 15, 1, s); }},
        {"fetch_listed_rows, a fourth part",
         [&] { K::fetch_listed_rows(ids, nullptr, buf, ids, 1, 4, s, K::kListedParts); }},
        {"gather_rows, 3-byte rows", [&] { K::gather_rows(bytes, 3, ids, 1, bytes, s); }},
        {"native_gr_post, the output over the block output",
         [&] { K::native_gr_post(buf, buf + 64, buf + 32, buf + 64, 16, 2, s); }},
        {"qsa_block_scores, no grid blocks",
         [&] {
             K::QsaShapes sh;
             sh.idx_dim = 128;
             sh.idx_n_head = 4;
             sh.idx_block = 4;
             K::qsa_block_scores(buf, buf, buf, ids, 1, 4, sh, buf, s, 0);
         }},
        {"qsa_decode_attn_batch, pages of no cells",
         [&] {
             K::QsaShapes sh = K::qsa_real_shapes();
             sh.page_size = 0;
             K::QsaAttnPools pools;
             pools.k_pool = pools.v_pool = (const uint16_t*) bytes;
             pools.page_table = ids;
             K::qsa_decode_attn_batch(buf, pools, ids, ids, 1, sh, buf, buf, 1, s);
         }},
        {"quantize_q8_K, 100 values", [&] { K::quantize_q8_K(buf, bytes, 100, s); }},
        {"quantize_q8_0_scaled, 31 values", [&] { K::quantize_q8_0_scaled(buf, bytes, buf, 31, s); }},
        {"sample_tokens, a penalty without history",
         [&] { K::sample_tokens(buf, 1, 16, nullptr, 0, penalized, ids, s); }},
        {"iq_mmvq, no such type", [&] { K::iq_mmvq(kBadType, bytes, bytes, buf, 256, 4, 1, s); }},
        {"iq_mmvq, 100 values", [&] { K::iq_mmvq(lamina::GgmlType::IQ3_S, bytes, bytes, buf, 100, 4, 1, s); }},
        {"iq_mmvq, no rows", [&] { K::iq_mmvq(lamina::GgmlType::IQ3_S, bytes, bytes, buf, 256, 0, 1, s); }},
        {"quantize_q8_1_rows, rows of 100", [&] { K::quantize_q8_1_rows(buf, 2, 100, bytes, s); }},
        {"draft_proxy_top1, Q4_K rows",
         [&] { K::draft_proxy_top1(lamina::GgmlType::Q4_K, bytes, bytes, bytes, 1, nullptr, ids, buf, bytes, s, 0); }},
        {"native_expert_grouped, a Q8_0 hidden under q8_1 gate/up",
         [&] {
             const K::NativeExpertLayout L =
                 K::native_expert_layout(lamina::GgmlType::Q4_K, lamina::GgmlType::Q8_0, 2048, 512,
                                         lamina::GgmlType::Q8_1, lamina::GgmlType::Q8_0);
             K::native_expert_grouped(L, nullptr, ids, ids, ids, ids, 1, 1, bytes, 2048 / 32 * 36, bytes, buf, s);
         }},
        {"native_expert_grouped, exact with Inkling 2's activation",
         [&] {
             K::NativeExpertLayout L = K::native_expert_layout(lamina::GgmlType::Q4_K, lamina::GgmlType::Q8_0, 2048,
                                                               512, lamina::GgmlType::Q8_K, lamina::GgmlType::Q8_0);
             L.act = K::ExpertAct::inkling;
             K::native_expert_grouped(L, nullptr, ids, ids, ids, ids, 1, 1, bytes, 2048, bytes, buf, s);
         }},
        {"native_expert_grouped, folded with Inkling 2's activation",
         [&] {
             K::NativeExpertLayout L = K::native_expert_layout(lamina::GgmlType::TQP5, lamina::GgmlType::TQP5, 2560,
                                                               640, lamina::GgmlType::Q8_1, lamina::GgmlType::Q8_1);
             L.had_block = 128;
             L.act = K::ExpertAct::inkling;
             K::native_expert_grouped(L, nullptr, ids, ids, ids, ids, 1, 1, bytes, 2560 / 32 * 36, bytes, buf, s);
         }},
        {"hadamard_rows, 100 values", [&] { K::hadamard_rows(buf, buf, 1, 100, nullptr, s); }},
        {"iq_dequant_f16, 100 values",
         [&] { K::iq_dequant_f16(lamina::GgmlType::IQ4_NL, bytes, 100, (uint16_t*) bytes, s); }},
        {"dequant_f16, no such type", [&] { K::dequant_f16(kBadType, bytes, 0, 1, 256, (uint16_t*) bytes, s); }},
        {"fused_gdn_seq, null pointers",
         [&] {
             K::fused_gdn_seq(nullptr, nullptr, nullptr, nullptr, 0, nullptr, nullptr, nullptr, nullptr, 0.0f, nullptr,
                              1, 1, 1, false, false, s);
         }},
        {"fused_gdn_seq, two groups without a state table",
         [&] {
             K::fused_gdn_seq(buf, buf, buf, buf, 0, buf, buf, nullptr, nullptr, 0.0f, nullptr, 1, 1, 1, false, false,
                              s, 2);
         }},
        {"fused_gdn_seq, a state table without slot rows",
         [&] {
             K::fused_gdn_seq(nullptr, buf, buf, buf, 0, buf, buf, nullptr, nullptr, 0.0f, nullptr, 1, 1, 1, false,
                              false, s, 1, tab);
         }},
        {"verify_router, a mapped copy of x beside rotated rows",
         [&] {
             K::VerifyRouterArgs a = router();
             a.x_rows = buf;
             a.x_out = buf;
             a.xq1 = bytes;
             K::verify_router(a, s);
         }},
        {"verify_router, a mapped copy of x 8 bytes off its float4s",
         [&] {
             K::VerifyRouterArgs a = router();
             a.x_out = buf + 2;
             K::verify_router(a, s);
         }},
        {"verify_router, a hit plan an entry short of a token's picks",
         [&] {
             K::VerifyRouterArgs a = router();
             a.plan = ids;
             a.res = ids;
             a.slot_ptr = (const unsigned long long*) bytes;
             a.cap = a.k - 1;
             K::verify_router(a, s);
         }},
        {"fused_gr_read_multi, no tokens", [&] { K::fused_gr_read_multi(nullptr, 0, buf, s); }},
        {"moe_group_resident, no entries",
         [&] { K::moe_group_resident(ids, 0, 1, bytes, 16, nullptr, ids, ids, ids, ids, s); }},
        {"nvfp4_gemm_halves, 15 columns", [&] { K::nvfp4_gemm_halves(buf, ids, bytes, 1, 15, s); }},
        {"prefill route, 7 experts", [&] { lamina::prefill::route(buf, ids, buf, 1, s, 7, 3); }},
        {"gemm32, a scratch a word past 16 bytes",
         [&] {
             K::Gemm32 g;
             g.x = buf;
             g.w = buf;
             g.y = buf + 64;
             g.T = g.N = 1;
             g.K = 16;
             K::gemm32(g, K::GemmScratch{buf + 129, 256}, s);
         }},
        {"native_mma, no stream",
         [&] {
             (void) K::native_mma(lamina::GgmlType::Q6_K, mma, mma + kMmaIl, (float*) (mma + kMmaY), kMmaIn, kMmaOut, 2,
                                  nullptr);
         }},
        {"native_mma_q8_0, no stream",
         [&] {
             const K::MmaJob job{mma, mma + kMmaIl, (float*) (mma + kMmaY), 16};
             (void) K::native_mma_q8_0(&job, 1, kMmaQ80In, 2, nullptr);
         }},
        {"native_mmvq_jobs, no stream",
         [&] {
             const K::MmvqJob job{mma, mma + kMmaIl, (float*) (mma + kMmaY), 16};
             (void) K::native_mmvq_jobs(lamina::GgmlType::Q8_0, &job, 1, kMmaIn, 1, nullptr);
         }},
        {"native_mmvq_il_jobs, no stream",
         [&] {
             const K::MmvqJob job{mma, mma, (float*) (mma + kMmaY), 16, mma + kMmaIl};
             (void) K::native_mmvq_il_jobs(lamina::GgmlType::Q8_0, &job, 1, kMmaIn, 2, nullptr);
         }},
        {"native_mmvq_il, no values a column on the tensor cores' format",
         [&] {
             K::native_mmvq_il(lamina::GgmlType::Q6_K, mma, mma, mma + kMmaIl, (float*) (mma + kMmaY), 0, kMmaOut, 2,
                               s);
         }},
        {"native_mmvq_il, 0 columns",
         [&] {
             K::native_mmvq_il(lamina::GgmlType::Q8_0, mma, mma, mma + kMmaIl, (float*) (mma + kMmaY), kMmaIn, 16, 0,
                               s);
         }},
        {"native_mmvq_il, a copy a word past 16 bytes",
         [&] {
             K::native_mmvq_il_tune(2, false);   // its own kernels for any shape (reset below)
             K::native_mmvq_il(lamina::GgmlType::Q8_0, mma, mma, mma + kMmaIl + 4, (float*) (mma + kMmaY), kMmaIn, 16,
                               2, s);
         }},
    };
    for (const Case& c : refused) {
        std::string what;
        const bool ok = throws<std::invalid_argument>(c.call, what);
        check(ok && cudaPeekAtLastError() == cudaSuccess, c.name, what);
    }
    K::native_mmvq_il_tune(0, false);

    std::printf("no work: returned, nothing launched\n");
    const Case empty[] = {
        {"copy_indexed, 0 floats", [&] { K::copy_indexed(buf, buf, 1, ids, 0, s); }},
        {"gdn_ab_multi, 0 heads",
         [&] {
             K::gdn_ab_multi(buf, (const uint16_t*) bytes, (const uint16_t*) bytes, buf, buf, buf, buf, 8, 0, 1, s);
         }},
        {"prefill rope, 0 tokens", [&] { lamina::prefill::rope(buf, 0, 1, 256, 256, 0, K::RopeScaling{}, s); }},
        {"iq_dequant_f16, 0 values",
         [&] { K::iq_dequant_f16(lamina::GgmlType::IQ4_NL, bytes, 0, (uint16_t*) bytes, s); }},
    };
    for (const Case& c : empty) {
        std::string what = "returned";
        try {
            c.call();
        } catch (const std::exception& e) {
            what = e.what();
        }
        const cudaError_t e = cudaStreamSynchronize(s);
        check(what == "returned" && e == cudaSuccess && cudaGetLastError() == cudaSuccess, c.name,
              e == cudaSuccess ? what : cudaGetErrorString(e));
    }

    std::printf(
        "a launch's check: the error a failed runtime call left, as std::runtime_error, taken off the thread\n");
    const Case launched[] = {
        {"copy_from_mapped", [&] { K::copy_from_mapped(buf, buf + 4, 8, s); }},
        // (the card's first product: its description checks before its queries clear their own errors)
        {"gemm32",
         [&] {
             K::Gemm32 g;
             g.x = buf;
             g.w = buf;
             g.y = buf + 64;
             g.T = g.N = 1;
             g.K = 16;
             K::gemm32(g, K::GemmScratch{}, s);
         }},
        {"quantize_q8_K", [&] { K::quantize_q8_K(buf, bytes, 256, s); }},
        {"gather_rows", [&] { K::gather_rows(bytes, 16, ids, 1, bytes + 16, s); }},
        {"sample_tokens, greedy", [&] { K::sample_tokens(buf, 1, 16, nullptr, 0, greedy, ids, s); }},
        {"iq_dequant_f16",
         [&] { K::iq_dequant_f16(lamina::GgmlType::IQ4_NL, bytes, 256, (uint16_t*) (bytes + 512), s); }},
        // (a declined product returns: its case fails)
        {"native_mma",
         [&] {
             (void) K::native_mma(lamina::GgmlType::Q6_K, mma, mma + kMmaIl, (float*) (mma + kMmaY), kMmaIn, kMmaOut, 2,
                                  s);
         }},
        {"native_mma_q8_0",
         [&] {
             const K::MmaJob job{mma, mma + kMmaIl, (float*) (mma + kMmaY), 16};
             (void) K::native_mma_q8_0(&job, 1, kMmaQ80In, 2, s);
         }},
    };
    for (const Case& c : launched) {
        (void) cudaSetDevice(-1);   // cudaErrorInvalidDevice, pending on the thread
        std::string what;
        const bool ok = throws<std::runtime_error>(c.call, what);
        check(ok && cudaGetLastError() == cudaSuccess, c.name, what);
    }

    std::printf("the device after them\n");
    K::copy_from_mapped(buf, buf + 4, 8, s);
    const cudaError_t e = cudaStreamSynchronize(s);
    check(e == cudaSuccess && cudaGetLastError() == cudaSuccess, "a copy and a sync", cudaGetErrorString(e));
    cudaStreamDestroy(s);
    cudaFree(mma);
    cudaFree(bytes);
    cudaFree(ids);
    cudaFree(buf);
    std::printf(g_fail == 0 ? "all passed\n" : "%d FAILED\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
