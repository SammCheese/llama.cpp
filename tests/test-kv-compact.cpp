#include "arg.h"
#include "common.h"
#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static std::string read_file_text(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        throw std::runtime_error("cannot open file: " + path);
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

static std::vector<float> split_floats(const std::string & s) {
    std::vector<float> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) {
            out.push_back(std::stof(item));
        }
    }
    return out;
}

static std::vector<int32_t> split_ints(const std::string & s) {
    std::vector<int32_t> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) {
            out.push_back(std::stoi(item));
        }
    }
    return out;
}

static void batch_add(llama_batch & batch, llama_token id, llama_pos pos, llama_seq_id seq_id, bool logits) {
    batch.token   [batch.n_tokens]    = id;
    batch.pos     [batch.n_tokens]    = pos;
    batch.n_seq_id[batch.n_tokens]    = 1;
    batch.seq_id  [batch.n_tokens][0] = seq_id;
    batch.logits  [batch.n_tokens]    = logits;
    batch.n_tokens++;
}

static bool decode_tokens(llama_context * ctx, const std::vector<llama_token> & toks, int32_t pos0, int32_t n_batch, bool logits_all_last_only) {
    const int32_t n = (int32_t) toks.size();
    for (int32_t i = 0; i < n; i += n_batch) {
        const int32_t cur = std::min(n_batch, n - i);
        llama_batch batch = llama_batch_init(cur, 0, 1);
        for (int32_t j = 0; j < cur; ++j) {
            const bool need_logits = !logits_all_last_only || (i + j == n - 1);
            batch_add(batch, toks[i + j], pos0 + i + j, 0, need_logits);
        }
        const int rc = llama_decode(ctx, batch);
        llama_batch_free(batch);
        if (rc != 0) {
            fprintf(stderr, "llama_decode failed with rc=%d at pos=%d\n", rc, pos0 + i);
            return false;
        }
    }
    return true;
}

struct eval_dist {
    std::vector<std::vector<float>> log_probs; // [n_eval][n_vocab]
    std::vector<int32_t>            top1;      // [n_eval]
    double                          mean_nll = 0.0;
};

static bool eval_continuation(
        llama_context * ctx,
        const llama_vocab * vocab,
        const std::vector<llama_token> & eval_toks,
        int32_t pos0,
        int32_t n_batch,
        bool save_full_dist,
        const eval_dist * ref,
        eval_dist & out,
        double & kld_out,
        double & same_top_out) {
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    const int32_t n_eval  = (int32_t) eval_toks.size();
    // We predict eval_toks[t] from logits after decoding token eval_toks[t-1] (and eval_toks[0] from the last prefix logit!)
    // So grab the already-computed last logit from prefix first, then decode eval_toks[0..n_eval-2].
    if (save_full_dist) {
        out.log_probs.assign(n_eval, std::vector<float>(n_vocab));
    }
    out.top1.assign(n_eval, -1);

    auto score_logits = [&](int32_t step, const float * logits, llama_token target, double & nll_acc, double & kld_acc, int32_t & same_acc) {
        float mx = logits[0];
        int32_t argmax = 0;
        for (int32_t v = 1; v < n_vocab; ++v) {
            if (logits[v] > mx) {
                mx = logits[v];
                argmax = v;
            }
        }
        double sum_exp = 0.0;
        for (int32_t v = 0; v < n_vocab; ++v) {
            sum_exp += std::exp((double) logits[v] - (double) mx);
        }
        const double lse = (double) mx + std::log(sum_exp);
        out.top1[step] = argmax;
        nll_acc += -(logits[target] - lse);

        if (save_full_dist) {
            auto & lp = out.log_probs[step];
            for (int32_t v = 0; v < n_vocab; ++v) {
                lp[v] = (float) ((double) logits[v] - lse);
            }
        }
        if (ref) {
            if (argmax == ref->top1[step]) {
                same_acc++;
            }
            const auto & lp_ref = ref->log_probs[step];
            double kl = 0.0;
            for (int32_t v = 0; v < n_vocab; ++v) {
                const double lpr = (double) lp_ref[v];
                if (lpr < -20.0) {
                    continue;
                }
                const double pr  = std::exp(lpr);
                const double lpq = (double) logits[v] - lse;
                kl += pr * (lpr - lpq);
            }
            kld_acc += std::max(0.0, kl);
        }
    };

    double nll_acc = 0.0;
    double kld_acc = 0.0;
    int32_t same_acc = 0;

    // Step 0: from the last prefix token's logits (already computed)
    const float * logits0 = llama_get_logits_ith(ctx, -1);
    if (!logits0) {
        fprintf(stderr, "missing prefix logits\n");
        return false;
    }
    score_logits(0, logits0, eval_toks[0], nll_acc, kld_acc, same_acc);

    // Steps 1..n_eval-1: decode eval_toks[0..n_eval-2] in small chunks requesting all logits
    const int32_t n_rem = n_eval - 1;
    const int32_t step_batch = std::min<int32_t>(n_batch, 64);
    for (int32_t i = 0; i < n_rem; i += step_batch) {
        const int32_t cur = std::min(step_batch, n_rem - i);
        llama_batch batch = llama_batch_init(cur, 0, 1);
        for (int32_t j = 0; j < cur; ++j) {
            batch_add(batch, eval_toks[i + j], pos0 + i + j, 0, true);
        }
        const int rc = llama_decode(ctx, batch);
        llama_batch_free(batch);
        if (rc != 0) {
            fprintf(stderr, "eval decode failed rc=%d\n", rc);
            return false;
        }
        for (int32_t j = 0; j < cur; ++j) {
            const float * lg = llama_get_logits_ith(ctx, j);
            score_logits(1 + i + j, lg, eval_toks[1 + i + j], nll_acc, kld_acc, same_acc);
        }
    }

    out.mean_nll = nll_acc / (double) n_eval;
    kld_out      = ref ? kld_acc / (double) n_eval : 0.0;
    same_top_out = ref ? 100.0 * (double) same_acc / (double) n_eval : 100.0;
    return true;
}

static std::string greedy_generate(llama_context * ctx, const llama_vocab * vocab, int32_t pos0, int32_t max_tok) {
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    std::string out;
    int32_t pos = pos0;
    for (int32_t step = 0; step < max_tok; ++step) {
        const float * logits = llama_get_logits_ith(ctx, -1);
        int32_t best = 0;
        float mx = logits[0];
        for (int32_t v = 1; v < n_vocab; ++v) {
            if (logits[v] > mx) {
                mx = logits[v];
                best = v;
            }
        }
        if (llama_vocab_is_eog(vocab, best)) {
            break;
        }
        out += common_token_to_piece(vocab, best, false);
        llama_batch batch = llama_batch_init(1, 0, 1);
        batch_add(batch, best, pos++, 0, true);
        if (llama_decode(ctx, batch) != 0) {
            llama_batch_free(batch);
            break;
        }
        llama_batch_free(batch);
    }
    return out;
}

static const char * mode_name(int32_t mode) {
    switch (mode) {
        case 0: return "AM-full";
        case 1: return "evict-only";
        case 2: return "AM-beta";
        default: return "unknown";
    }
}

static std::string to_lower(std::string s) {
    for (char & c : s) {
        if (c >= 'A' && c <= 'Z') {
            c = (char) (c - 'A' + 'a');
        }
    }
    return s;
}

int main(int argc, char ** argv) {
    std::string kld_file;
    std::string recall_file;
    std::string chat_fmt = "gemma4"; // gemma4 | qwen
    std::vector<float>   ratios = { 2.0f, 4.0f, 8.0f };
    std::vector<int32_t> modes  = { 1, 2, 0 };
    int32_t prefix_len    = 2048;
    int32_t eval_len      = 256;
    int32_t target_tokens = 0;
    int32_t n_sink        = 8;
    int32_t n_recent      = 64;
    int32_t n_qref        = 256;
    int32_t max_chunk     = 512;
    int32_t probe_repeat  = 0; // if > 0, append a short chat-formatted self-study prompt to Q_ref without clearing existing queries
    float   ridge_beta    = 1e-2f;
    float   ridge_v       = 1e-2f;

    std::vector<char *> llama_argv;
    llama_argv.push_back(argv[0]);
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char * opt) -> std::string {
            if (i + 1 >= argc) {
                fprintf(stderr, "missing value for %s\n", opt);
                std::exit(1);
            }
            return argv[++i];
        };
        if      (a == "--kld-file")      { kld_file      = need("--kld-file"); }
        else if (a == "--recall-file")   { recall_file   = need("--recall-file"); }
        else if (a == "--chat-fmt")      { chat_fmt      = need("--chat-fmt"); }
        else if (a == "--ratios")        { ratios        = split_floats(need("--ratios")); }
        else if (a == "--modes")         { modes         = split_ints(need("--modes")); }
        else if (a == "--prefix-len")    { prefix_len    = std::stoi(need("--prefix-len")); }
        else if (a == "--eval-len")      { eval_len      = std::stoi(need("--eval-len")); }
        else if (a == "--target-tokens") { target_tokens = std::stoi(need("--target-tokens")); }
        else if (a == "--n-sink")        { n_sink        = std::stoi(need("--n-sink")); }
        else if (a == "--n-recent")      { n_recent      = std::stoi(need("--n-recent")); }
        else if (a == "--n-qref")        { n_qref        = std::stoi(need("--n-qref")); }
        else if (a == "--max-chunk")     { max_chunk     = std::stoi(need("--max-chunk")); }
        else if (a == "--probe-repeat")  { probe_repeat  = std::stoi(need("--probe-repeat")); }
        else if (a == "--ridge-beta")    { ridge_beta    = std::stof(need("--ridge-beta")); }
        else if (a == "--ridge-v")       { ridge_v       = std::stof(need("--ridge-v")); }
        else { llama_argv.push_back(argv[i]); }
    }

    common_params params;
    if (!common_params_parse((int) llama_argv.size(), llama_argv.data(), params, LLAMA_EXAMPLE_COMPLETION)) {
        return 1;
    }
    params.kv_compact = true;
    const bool wants_am_full = std::find(modes.begin(), modes.end(), 0) != modes.end();
    params.kv_compact_mode = wants_am_full ? 0 : (modes.empty() ? 2 : modes[0]);

    common_init();
    llama_backend_init();
    llama_numa_init(params.numa);

    auto llama_init = common_init_from_params(params);
    llama_model * model = llama_init->model();
    llama_context * ctx = llama_init->context();
    if (!model || !ctx) {
        fprintf(stderr, "failed to load model/context\n");
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_batch = params.n_batch;

    auto run_probe_if_requested = [&](const std::vector<llama_token> &, int32_t pos_end) {
        if (probe_repeat <= 0) {
            return;
        }
        // Append a short post-prefix self-study query (do NOT clear real conversation Q_ref!), then remove its KV cells
        std::string probe_txt;
        if (chat_fmt == "gemma4") {
            probe_txt =
                "<|turn>user\nBriefly summarize all key facts, names, pronouns, places, objects, colors, codes, and rules from the earlier scenes.<turn|>\n"
                "<|turn>model\n<|thought>\n<thought|>";
        } else {
            probe_txt =
                "<|im_start|>user\nBriefly summarize all key facts, names, pronouns, places, objects, colors, codes, and rules from the earlier scenes.<|im_end|>\n"
                "<|im_start|>assistant\n<think>\n</think>\n";
        }
        auto ptoks = common_tokenize(vocab, probe_txt, false, true);
        decode_tokens(ctx, ptoks, pos_end, n_batch, true);
        llama_memory_seq_rm(llama_get_memory(ctx), 0, pos_end, -1);
    };

    //
    // 1. KLD + PPL benchmark
    //
    if (!kld_file.empty()) {
        std::string text = read_file_text(kld_file);
        auto all_toks = common_tokenize(vocab, text, true, true);
        if ((int32_t) all_toks.size() < prefix_len + eval_len) {
            fprintf(stderr, "kld-file has only %zu tokens, need %d\n", all_toks.size(), prefix_len + eval_len);
            return 1;
        }
        std::vector<llama_token> prefix_toks(all_toks.begin(), all_toks.begin() + prefix_len);
        std::vector<llama_token> eval_toks(all_toks.begin() + prefix_len, all_toks.begin() + prefix_len + eval_len);

        printf("\n=== KLD BENCHMARK: prefix=%d eval=%d n_sink=%d n_recent=%d n_qref=%d probe_repeat=%d ===\n",
               prefix_len, eval_len, n_sink, n_recent, n_qref, probe_repeat);

        // Baseline (uncompacted)
        llama_memory_clear(llama_get_memory(ctx), true);
        llama_kv_compact_qref_enable(ctx, 0);
        if (!decode_tokens(ctx, prefix_toks, 0, n_batch, true)) {
            return 1;
        }
        eval_dist ref_dist;
        double dummy_kld = 0.0, dummy_top = 0.0;
        if (!eval_continuation(ctx, vocab, eval_toks, prefix_len, n_batch, true, nullptr, ref_dist, dummy_kld, dummy_top)) {
            return 1;
        }
        const double ppl_ref = std::exp(ref_dist.mean_nll);
        printf("BASELINE (uncompacted): PPL=%.4f  NLL=%.5f  (prefix=%d, eval=%d)\n\n", ppl_ref, ref_dist.mean_nll, prefix_len, eval_len);
        printf("%-10s | %6s | %11s | %6s | %8s | %8s | %7s | %10s | %8s\n",
               "mode", "ratio", "middle T->M", "freed", "time_ms", "PPL", "PPLx", "KLD(nats)", "same_top");
        printf("-----------+--------+-------------+--------+----------+----------+---------+------------+---------\n");

        std::vector<llama_token> prefix_body(prefix_toks.begin(), prefix_toks.end() - 1);
        std::vector<llama_token> prefix_last = { prefix_toks.back() };

        for (float ratio : ratios) {
            for (int32_t mode : modes) {
                llama_memory_clear(llama_get_memory(ctx), true);
                llama_kv_compact_qref_enable(ctx, n_qref);
                llama_kv_compact_qref_clear(ctx);

                // Prefill all but the last prefix token, compact, then decode the last prefix token
                // through the compacted KV cache (avoids partial seq_rm on hybrid recurrent models).
                if (!decode_tokens(ctx, prefix_body, 0, n_batch, true)) {
                    return 1;
                }
                run_probe_if_requested(prefix_body, prefix_len - 1);

                llama_kv_compact_params cp = llama_kv_compact_default_params();
                cp.ratio         = ratio;
                cp.target_tokens = target_tokens;
                cp.n_sink        = n_sink;
                cp.n_recent      = n_recent;
                cp.max_chunk     = max_chunk;
                cp.n_qref        = n_qref;
                cp.ridge_beta    = ridge_beta;
                cp.ridge_v       = ridge_v;
                cp.mode          = mode;

                const int64_t t0 = ggml_time_us();
                const int32_t freed = llama_kv_compact_seq(ctx, 0, cp);
                const double ms = (ggml_time_us() - t0) / 1000.0;
                if (freed < 0) {
                    fprintf(stderr, "llama_kv_compact_seq failed: %d\n", freed);
                    return 1;
                }

                // Disable qref recording during eval
                llama_kv_compact_qref_enable(ctx, 0);

                if (!decode_tokens(ctx, prefix_last, prefix_len - 1, 1, true)) {
                    return 1;
                }

                eval_dist comp_dist;
                double kld = 0.0, same_top = 0.0;
                if (!eval_continuation(ctx, vocab, eval_toks, prefix_len, n_batch, false, &ref_dist, comp_dist, kld, same_top)) {
                    return 1;
                }
                const int32_t T = (prefix_len - 1) - n_sink - n_recent;
                const int32_t M = T - freed;
                const double ppl = std::exp(comp_dist.mean_nll);
                printf("%-10s | %5.1fx | %5d->%-4d | %6d | %8.1f | %8.4f | %6.3fx | %10.5f | %7.2f%%\n",
                       mode_name(mode), ratio, T, M, freed, ms, ppl, ppl / ppl_ref, kld, same_top);
                fflush(stdout);
            }
        }
    }

    //
    // 2. Multi-turn long-context needle & continuity recall benchmark
    //
    if (!recall_file.empty()) {
        std::string wiki = read_file_text(recall_file);
        std::string f1 = wiki.size() > 9000  ? wiki.substr(1000, 5000) : wiki;
        std::string f2 = wiki.size() > 17000 ? wiki.substr(9500, 5000) : wiki;

        std::string sys_txt =
            "You are a careful, faithful story narrator. Follow these permanent world rules strictly:\n"
            "- Elena uses she/her pronouns. Marcus uses he/him pronouns. Priya uses she/her pronouns.\n"
            "- Elena ALREADY got out of her silver hatchback and locked it in Scene 1.\n"
            "- Marcus bakes sourdough in a brick oven (never a toaster).\n"
            "- The brass key code is 4719. The vault code is 8823.\n"
            "- Answer concisely and accurately based only on prior scenes.";

        std::string u1 =
            "[Scene 1]\nElena stepped out of her silver hatchback, locked the doors, and walked into Marcus's bakery. "
            "Marcus pulled sourdough from the brick oven and handed her brass key 4719.\n"
            "[Archive Log A]\n" + f1 + "\n\nConfirm Scene 1 briefly.";
        std::string a1 = "Elena (she/her) exited and locked her silver hatchback, entered Marcus's bakery where he baked sourdough in his brick oven, and received brass key 4719.";
        std::string u2 =
            "[Scene 2]\nPriya arrived carrying a green satchel containing vault code 8823. Marcus poured chamomile tea into a blue mug.\n"
            "[Archive Log B]\n" + f2 + "\n\nConfirm Scene 2 briefly.";
        std::string a2 = "Priya (she/her) arrived with her green satchel holding vault code 8823 while Marcus poured chamomile tea into a blue mug.";
        std::string u3 =
            "Now answer all 5 questions concisely in one paragraph:\n"
            "1) What are the pronouns for Elena, Marcus, and Priya?\n"
            "2) What color and type of car did Elena already exit?\n"
            "3) What appliance did Marcus use to bake sourdough?\n"
            "4) What are the brass key code and the vault code?\n"
            "5) What colors are Priya's satchel and the tea mug?";

        std::string p_prefix, p_suffix;
        if (chat_fmt == "gemma4") {
            p_prefix =
                "<|turn>system\n" + sys_txt + "<turn|>\n"
                "<|turn>user\n" + u1 + "<turn|>\n"
                "<|turn>model\n<|thought>\n<thought|>" + a1 + "<turn|>\n"
                "<|turn>user\n" + u2 + "<turn|>\n"
                "<|turn>model\n<|thought>\n<thought|>" + a2 + "<turn|>\n";
            p_suffix =
                "<|turn>user\n" + u3 + "<turn|>\n"
                "<|turn>model\n<|thought>\n<thought|>";
        } else {
            p_prefix =
                "<|im_start|>system\n" + sys_txt + "<|im_end|>\n"
                "<|im_start|>user\n" + u1 + "<|im_end|>\n"
                "<|im_start|>assistant\n<think>\n</think>\n" + a1 + "<|im_end|>\n"
                "<|im_start|>user\n" + u2 + "<|im_end|>\n"
                "<|im_start|>assistant\n<think>\n</think>\n" + a2 + "<|im_end|>\n";
            p_suffix =
                "<|im_start|>user\n" + u3 + "<|im_end|>\n"
                "<|im_start|>assistant\n<think>\n</think>\n";
        }

        auto pre_toks = common_tokenize(vocab, p_prefix, true, true);
        auto suf_toks = common_tokenize(vocab, p_suffix, false, true);
        const int32_t n_pre = (int32_t) pre_toks.size();
        const int32_t n_suf = (int32_t) suf_toks.size();

        auto score_needles = [](const std::string & ans) {
            std::string lo = to_lower(ans);
            const char * needles[] = { "hatchback", "silver", "brick oven", "4719", "8823", "green", "blue" };
            int hits = 0;
            for (const char * nd : needles) {
                if (lo.find(nd) != std::string::npos) {
                    hits++;
                }
            }
            return hits;
        };

        printf("\n=== MULTI-TURN RECALL BENCHMARK (chat=%s, prefix=%d toks, question=%d toks) ===\n",
               chat_fmt.c_str(), n_pre, n_suf);

        // Baseline uncompacted
        llama_memory_clear(llama_get_memory(ctx), true);
        llama_kv_compact_qref_enable(ctx, 0);
        decode_tokens(ctx, pre_toks, 0, n_batch, true);
        decode_tokens(ctx, suf_toks, n_pre, n_batch, true);
        std::string ans_base = greedy_generate(ctx, vocab, n_pre + n_suf, 128);
        printf("[BASELINE] needles=%d/7\n  %s\n\n", score_needles(ans_base), ans_base.c_str());

        for (float ratio : ratios) {
            for (int32_t mode : modes) {
                llama_memory_clear(llama_get_memory(ctx), true);
                llama_kv_compact_qref_enable(ctx, n_qref);
                llama_kv_compact_qref_clear(ctx);

                decode_tokens(ctx, pre_toks, 0, n_batch, true);
                run_probe_if_requested(pre_toks, n_pre);

                llama_kv_compact_params cp = llama_kv_compact_default_params();
                cp.ratio         = ratio;
                cp.target_tokens = target_tokens;
                cp.n_sink        = n_sink;
                cp.n_recent      = n_recent;
                cp.max_chunk     = max_chunk;
                cp.n_qref        = n_qref;
                cp.ridge_beta    = ridge_beta;
                cp.ridge_v       = ridge_v;
                cp.mode          = mode;

                const int64_t t0 = ggml_time_us();
                const int32_t freed = llama_kv_compact_seq(ctx, 0, cp);
                const double ms = (ggml_time_us() - t0) / 1000.0;
                llama_kv_compact_qref_enable(ctx, 0);

                decode_tokens(ctx, suf_toks, n_pre, n_batch, true);
                std::string ans = greedy_generate(ctx, vocab, n_pre + n_suf, 128);
                printf("[%-10s ratio=%4.1fx freed=%d time=%.1fms] needles=%d/7\n  %s\n\n",
                       mode_name(mode), ratio, freed, ms, score_needles(ans), ans.c_str());
                fflush(stdout);
            }
        }
    }

    llama_backend_free();
    return 0;
}
