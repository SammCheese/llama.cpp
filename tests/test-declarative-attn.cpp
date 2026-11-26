#include "declarative-attn.h"
#include "llama-kv-cells.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define DA_CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "DA_CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        exit(1); \
    } \
} while (0)

static void test_kv_cells_vis_ranges() {
    llama_kv_cells cells;
    cells.resize(64);

    for (uint32_t i = 0; i < 40; ++i) {
        cells.pos_set(i, (llama_pos) i);
        cells.seq_add(i, 0);
    }

    // visible: [0, 5) U [15, 25) U [35, +inf)
    llama_pos_ranges_t vis = {
        { 0, 5 },
        { 15, 25 },
        { 35, std::numeric_limits<llama_pos>::max() },
    };

    const uint32_t n_vis = cells.seq_n_cells(0, -1, vis);
    DA_CHECK(n_vis == 5 + 10 + 5);

    llama_kv_rows_slice slice;
    slice.seq_ids = { 0 };
    slice.p_min = -1;
    slice.vis_ranges = &vis;

    std::vector<int32_t> out(32, -99);
    cells.get_seq_cells({ slice }, out.data(), 32);

    std::vector<int32_t> expected;
    for (int32_t i = 0; i < 5; ++i) expected.push_back(i);
    for (int32_t i = 15; i < 25; ++i) expected.push_back(i);
    for (int32_t i = 35; i < 40; ++i) expected.push_back(i);

    for (size_t k = 0; k < expected.size(); ++k) {
        DA_CHECK(out[k] == expected[k]);
    }
    for (size_t k = expected.size(); k < out.size(); ++k) {
        DA_CHECK(out[k] == -1);
    }

    // clear vis_ranges -> restores all 40 cells reversibly
    slice.vis_ranges = nullptr;
    out.assign(64, -99);
    cells.get_seq_cells({ slice }, out.data(), 64);
    for (int32_t i = 0; i < 40; ++i) {
        DA_CHECK(out[i] == i);
    }
    DA_CHECK(out[40] == -1);
}

static void test_da_transitions() {
    common_da_state da;
    da.enabled = true;
    da.pos_prefix_end = 64;
    da.pos_gen_start  = 6064;
    da.chunks = {
        { 1, 64,   2064 },
        { 2, 2064, 4064 },
        { 3, 4064, 6064 },
    };

    DA_CHECK(!da.feed_token("Inspecting <fo"));
    DA_CHECK(!da.feed_token("cus chunks=\"2, "));
    DA_CHECK( da.feed_token("3\"> body"));
    DA_CHECK(da.mode == COMMON_DA_MODE_FOCUS);
    DA_CHECK(da.active_ids.size() == 2 && da.active_ids[0] == 2 && da.active_ids[1] == 3);
    DA_CHECK(da.describe_mode() == "focus[2,3]");

    // switch to <local> split across tokens
    DA_CHECK(!da.feed_token(" reasoning <loc"));
    DA_CHECK( da.feed_token("al> arithmetic"));
    DA_CHECK(da.mode == COMMON_DA_MODE_LOCAL);
    DA_CHECK(da.active_ids.empty());
    DA_CHECK(da.describe_mode() == "local");

    // <focus>1</focus> body syntax
    DA_CHECK(!da.feed_token(" recheck <focus>1"));
    DA_CHECK( da.feed_token("</focus> done"));
    DA_CHECK(da.mode == COMMON_DA_MODE_FOCUS);
    DA_CHECK(da.active_ids.size() == 1 && da.active_ids[0] == 1);

    // return to <global>
    DA_CHECK( da.feed_token(" summarize <GLOBAL> final answer"));
    DA_CHECK(da.mode == COMMON_DA_MODE_GLOBAL);
    DA_CHECK(da.n_transitions == 4);
}

static int run_model_bench(const char * model_path, int n_prompt, int n_decode, ggml_type kv_type) {
    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 99;

    // offload MoE expert tensors to CPU so 26B A4B fits in 8 GB VRAM
    static llama_model_tensor_buft_override ov[2];
    ov[0].pattern = "\\.ffn_.*_exps\\.";
    ov[0].buft    = ggml_backend_cpu_buffer_type();
    ov[1].pattern = nullptr;
    ov[1].buft    = nullptr;
    mparams.tensor_buft_overrides = ov;

    llama_model * model = llama_model_load_from_file(model_path, mparams);
    if (!model) {
        fprintf(stderr, "failed to load model: %s\n", model_path);
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx           = n_prompt + n_decode + 128;
    cparams.n_batch         = 512;
    cparams.n_ubatch        = 512;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cparams.kv_unified      = true;
    cparams.swa_full        = false;
    cparams.type_k          = kv_type;
    cparams.type_v          = kv_type;
    cparams.type_k_swa      = GGML_TYPE_F16;
    cparams.type_v_swa      = GGML_TYPE_F16;

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        fprintf(stderr, "failed to create context\n");
        llama_model_free(model);
        return 1;
    }

    llama_memory_t mem = llama_get_memory(ctx);

    // prefill synthetic prompt of length n_prompt
    std::vector<llama_token> prompt(n_prompt);
    prompt[0] = llama_vocab_bos(vocab);
    for (int i = 1; i < n_prompt; ++i) {
        prompt[i] = 1000 + (i * 37) % 10000;
    }

    llama_batch batch = llama_batch_init(512, 0, 1);
    for (int off = 0; off < n_prompt; off += 512) {
        const int cur_n = std::min(512, n_prompt - off);
        batch.n_tokens = cur_n;
        for (int i = 0; i < cur_n; ++i) {
            batch.token[i]     = prompt[off + i];
            batch.pos[i]       = off + i;
            batch.n_seq_id[i]  = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i]    = (off + i == n_prompt - 1) ? 1 : 0;
        }
        DA_CHECK(llama_decode(ctx, batch) == 0);
    }

    const llama_token probe_tok = 420;
    auto eval_probe = [&](std::vector<float> & out_logits) {
        llama_memory_seq_rm(mem, 0, n_prompt, -1);
        batch.n_tokens     = 1;
        batch.token[0]     = probe_tok;
        batch.pos[0]       = n_prompt;
        batch.n_seq_id[0]  = 1;
        batch.seq_id[0][0] = 0;
        batch.logits[0]    = 1;
        DA_CHECK(llama_decode(ctx, batch) == 0);
        const float * l = llama_get_logits_ith(ctx, 0);
        DA_CHECK(l != nullptr);
        out_logits.assign(l, l + n_vocab);
    };

    // 1) verify reversibility: global -> focus -> local -> global
    std::vector<float> l_global1, l_focus, l_local, l_global2;
    DA_CHECK(llama_memory_seq_mask_set(mem, 0, nullptr, 0));
    eval_probe(l_global1);

    const llama_pos_range focus_ranges[] = { { 0, 128 }, { 2000, 4000 }, { n_prompt, -1 } };
    DA_CHECK(llama_memory_seq_mask_set(mem, 0, focus_ranges, 3));
    eval_probe(l_focus);

    const llama_pos_range local_ranges[] = { { 0, 128 }, { n_prompt, -1 } };
    DA_CHECK(llama_memory_seq_mask_set(mem, 0, local_ranges, 2));
    eval_probe(l_local);

    DA_CHECK(llama_memory_seq_mask_set(mem, 0, nullptr, 0));
    eval_probe(l_global2);

    float max_diff_rev = 0.0f;
    float max_diff_focus = 0.0f;
    float max_diff_local = 0.0f;
    for (int i = 0; i < n_vocab; ++i) {
        max_diff_rev   = std::max(max_diff_rev,   std::fabs(l_global1[i] - l_global2[i]));
        max_diff_focus = std::max(max_diff_focus, std::fabs(l_global1[i] - l_focus[i]));
        max_diff_local = std::max(max_diff_local, std::fabs(l_global1[i] - l_local[i]));
    }
    printf("DA reversibility check (n_prompt=%d, kv=%s):\n", n_prompt, ggml_type_name(kv_type));
    printf("  max |global1 - global2| = %.6e (expected 0)\n", max_diff_rev);
    printf("  max |global1 - focus|   = %.6f (expected > 0)\n", max_diff_focus);
    printf("  max |global1 - local|   = %.6f (expected > 0)\n", max_diff_local);
    DA_CHECK(max_diff_rev < 1e-4f);
    DA_CHECK(max_diff_focus > 1e-3f);
    DA_CHECK(max_diff_local > 1e-3f);

    // 2) decode speed benchmark: global vs focus (1 chunk = 2000 tok) vs local
    auto bench_mode = [&](const char * label, const llama_pos_range * ranges, size_t nr) {
        llama_memory_seq_rm(mem, 0, n_prompt, -1);
        DA_CHECK(llama_memory_seq_mask_set(mem, 0, ranges, nr));
        // warmup 2 tokens
        for (int i = 0; i < 2; ++i) {
            batch.n_tokens     = 1;
            batch.token[0]     = 500 + i;
            batch.pos[0]       = n_prompt + i;
            batch.n_seq_id[0]  = 1;
            batch.seq_id[0][0] = 0;
            batch.logits[0]    = 1;
            DA_CHECK(llama_decode(ctx, batch) == 0);
        }
        llama_synchronize(ctx);
        const int64_t t0 = ggml_time_us();
        for (int i = 2; i < 2 + n_decode; ++i) {
            batch.n_tokens     = 1;
            batch.token[0]     = 500 + i;
            batch.pos[0]       = n_prompt + i;
            batch.n_seq_id[0]  = 1;
            batch.seq_id[0][0] = 0;
            batch.logits[0]    = 1;
            DA_CHECK(llama_decode(ctx, batch) == 0);
        }
        llama_synchronize(ctx);
        const double sec = (ggml_time_us() - t0) / 1e6;
        printf("  %-12s: %d tokens in %.3f s (%.2f tok/s, %.2f ms/tok)\n",
                label, n_decode, sec, n_decode / sec, (sec * 1000.0) / n_decode);
    };

    bench_mode("<global>", nullptr, 0);
    bench_mode("<focus 1ch>", focus_ranges, 3);
    bench_mode("<local>", local_ranges, 2);

    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}

int main(int argc, char ** argv) {
    test_kv_cells_vis_ranges();
    test_da_transitions();
    printf("test-declarative-attn: unit tests PASSED\n");

    if (argc >= 2) {
        const int n_prompt = argc >= 3 ? atoi(argv[2]) : 16384;
        const int n_decode = argc >= 4 ? atoi(argv[3]) : 32;
        const ggml_type kv_type = (argc >= 5 && strcmp(argv[4], "q8_0") == 0) ? GGML_TYPE_Q8_0 : GGML_TYPE_F16;
        return run_model_bench(argv[1], n_prompt, n_decode, kv_type);
    }

    return 0;
}
