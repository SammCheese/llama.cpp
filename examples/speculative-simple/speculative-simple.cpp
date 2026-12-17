#include "arg.h"
#include "common.h"
#include "sampling.h"
#include "speculative.h"
#include "log.h"
#include "llama.h"

#include <algorithm>
#include <clocale>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cinttypes>
#include <string>
#include <vector>
#include <utility>

namespace {

struct beam_cand {
    llama_token id    = 0;
    float       logit = 0.0f;
    float       log_p = 0.0f;
    float       prob  = 0.0f;
};

static float analyze_logits_beam(
        const float * logits,
        int32_t       n_vocab,
        int32_t       max_w,
        float         min_p_rel,
        std::vector<beam_cand> & out_cands) {
    out_cands.clear();
    float max_l = logits[0];
    for (int32_t i = 1; i < n_vocab; ++i) {
        if (logits[i] > max_l) {
            max_l = logits[i];
        }
    }
    double sum_exp = 0.0;
    std::vector<std::pair<float, llama_token>> near_top;
    near_top.reserve(64);
    const float cut_sum = max_l - 16.0f;
    const float cut_top = max_l - 12.0f;
    for (int32_t i = 0; i < n_vocab; ++i) {
        const float v = logits[i];
        if (v >= cut_sum) {
            sum_exp += std::exp((double) (v - max_l));
            if (v >= cut_top) {
                near_top.push_back({ v, (llama_token) i });
            }
        }
    }
    const float lse = max_l + (float) std::log(std::max(sum_exp, 1e-30));
    std::sort(near_top.begin(), near_top.end(), [](const auto & a, const auto & b) {
        return a.first > b.first;
    });

    double entropy = 0.0;
    const size_t n_ent = std::min<size_t>(near_top.size(), 64);
    for (size_t i = 0; i < n_ent; ++i) {
        const double lp = (double) (near_top[i].first - lse);
        const double p  = std::exp(lp);
        if (p > 1e-12) {
            entropy -= p * lp;
        }
    }

    if (!near_top.empty()) {
        const float p0 = std::exp(near_top[0].first - lse);
        const float thresh = min_p_rel * p0;
        for (size_t i = 0; i < near_top.size() && (int32_t) out_cands.size() < max_w; ++i) {
            const float lp = near_top[i].first - lse;
            const float p  = std::exp(lp);
            if (i == 0 || p >= thresh) {
                out_cands.push_back({ near_top[i].second, near_top[i].first, lp, p });
            }
        }
    }
    return (float) entropy;
}

static float exact_log_prob(const float * logits, int32_t n_vocab, llama_token tok) {
    float max_l = logits[0];
    for (int32_t i = 1; i < n_vocab; ++i) {
        if (logits[i] > max_l) {
            max_l = logits[i];
        }
    }
    double sum_exp = 0.0;
    const float cut = max_l - 16.0f;
    for (int32_t i = 0; i < n_vocab; ++i) {
        if (logits[i] >= cut) {
            sum_exp += std::exp((double) (logits[i] - max_l));
        }
    }
    return logits[tok] - (max_l + (float) std::log(std::max(sum_exp, 1e-30)));
}

static llama_token argmax_token(const float * logits, int32_t n_vocab) {
    int32_t best = 0;
    float best_v = logits[0];
    for (int32_t i = 1; i < n_vocab; ++i) {
        if (logits[i] > best_v) {
            best_v = logits[i];
            best   = i;
        }
    }
    return (llama_token) best;
}

static llama_token best_draft_token(llama_context * ctx_dft, int32_t row, int32_t n_vocab) {
    const uint32_t n_cand = llama_get_sampled_candidates_count_ith(ctx_dft, row);
    const uint32_t n_lgt  = llama_get_sampled_logits_count_ith(ctx_dft, row);
    if (n_cand > 0 && n_lgt == n_cand) {
        const llama_token * cands = llama_get_sampled_candidates_ith(ctx_dft, row);
        const float       * lgts  = llama_get_sampled_logits_ith(ctx_dft, row);
        uint32_t best = 0;
        for (uint32_t i = 1; i < n_cand; ++i) {
            if (lgts[i] > lgts[best]) {
                best = i;
            }
        }
        return cands[best];
    }
    return argmax_token(llama_get_logits_ith(ctx_dft, row), n_vocab);
}

} // namespace

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

    common_params params;

    common_init();

    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_SPECULATIVE)) {
        return 1;
    }

    if (params.n_predict < -1) {
        LOG_ERR("%s: --n-predict must be >= -1\n", __func__);
        return 1;
    }

    const auto output_limits = common_speculative_get_output_limits(
            params.n_batch, params.n_parallel, common_speculative_n_max(&params.speculative));
    const int32_t beam_min_out = params.mtp_beam_width > 1
        ? std::max<int32_t>(params.mtp_beam_width, params.mtp_beam_depth + 1)
        : 0;
    params.n_outputs_max         = std::max<int32_t>(output_limits.total,   beam_min_out);
    params.n_outputs_max_per_seq = std::max<int32_t>(output_limits.per_seq, beam_min_out);

    // init llama.cpp
    llama_backend_init();
    llama_numa_init(params.numa);

    llama_model * model_tgt = NULL;

    llama_context * ctx_tgt = NULL;

    // the draft context is created with the target context as its ctx_other below, --fit counts their compute buffers once
    params.speculative.draft.ctx_paired = true;

    // load the target model
    auto llama_init_tgt = common_init_from_params(params);

    model_tgt = llama_init_tgt->model();
    ctx_tgt   = llama_init_tgt->context();

    const llama_vocab * vocab = llama_model_get_vocab(model_tgt);

    // load the draft model (if any) - this also creates the MTP draft context when MTP speculation is enabled
    common_speculative_init_result_ptr spec_init;

    {
        common_params params_dft = common_base_params_to_speculative(params);

        spec_init = common_speculative_init_from_params(params_dft, model_tgt, ctx_tgt);

        params.speculative.draft.ctx_tgt = ctx_tgt;
        params.speculative.draft.ctx_dft = spec_init->context();
    }

    llama_context * ctx_dft = params.speculative.draft.ctx_dft;

    // check if the context supports partial sequence removal
    const bool use_ckpt_tgt = common_context_can_seq_rm(ctx_tgt) == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;
    const bool use_ckpt_dft = common_context_can_seq_rm(ctx_dft) == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;

    if (use_ckpt_tgt) {
        LOG_INF("speculative decoding will use checkpoints (context does not support partial sequence removal)\n");
    }

    // Tokenize the prompt
    std::vector<llama_token> inp;
    inp = common_tokenize(ctx_tgt, params.prompt, true, true);

    if (llama_n_ctx(ctx_tgt) < (uint32_t) inp.size()) {
        LOG_ERR("%s: the prompt exceeds the context size (%d tokens, ctx %d)\n", __func__, (int) inp.size(), llama_n_ctx(ctx_tgt));

        return 1;
    }

    if (llama_n_batch(ctx_tgt) < (uint32_t) inp.size()) {
        LOG_ERR("%s: the prompt exceeds the batch size (%d tokens, batch %d)\n", __func__, (int) inp.size(), llama_n_batch(ctx_tgt));

        return 1;
    }

    LOG("\n\n");

    for (auto id : inp) {
        LOG("%s", common_token_to_piece(ctx_tgt, id).c_str());
    }

    int n_predict        = 0;
    int n_drafted        = 0;
    int n_accept         = 0;
    int n_beam_triggers  = 0;
    int n_beam_overrides = 0;

    const bool use_mtp_beam = params.mtp_beam_width >= 2 && ctx_dft != nullptr && !use_ckpt_tgt;
    const int32_t n_vocab_tgt = llama_vocab_n_tokens(vocab);
    const int32_t n_embd_tgt  = llama_model_n_embd_out(model_tgt);
    common_batch batch_beam_dft;
    if (use_mtp_beam) {
        batch_beam_dft = common_batch(ctx_dft);
    }
    common_batch batch_beam_tgt(ctx_tgt);

    // used to determine end of generation
    bool has_eos = false;

    llama_seq_id seq_id = 0;

    // ================================================
    // everything until here is standard initialization
    // the relevant stuff for speculative decoding starts here

    const auto t_enc_start = ggml_time_us();

    // target model sampling context
    common_sampler_ptr smpl(common_sampler_init(model_tgt, params.sampling));

    // init the speculator
    const auto & params_spec = params.speculative;

    struct common_speculative * spec = nullptr;
    try {
        spec = common_speculative_init(params.speculative, 1);
    } catch (const std::exception & e) {
        LOG_ERR("%s: %s\n", __func__, e.what());
    }

    if (spec == nullptr) {
        LOG_ERR("%s", "failed to initialize speculative decoding\n");
        return 1;
    }

    // eval the prompt on the target and feed it to the speculative implementation(s)
    {
        common_batch batch_prompt(ctx_tgt);
        for (size_t i = 0; i < inp.size() - 1; ++i) {
            batch_prompt.add(inp[i], i, seq_id, false);
        }

        llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch_prompt.get());

        if (!common_speculative_process(spec, batch_prompt)) {
            LOG_ERR("%s", "failed to process speculative prompt\n");
            return 1;
        }
    }

    // note: keep the last token separate!
    llama_token id_last = inp.back();

    // all tokens currently in the target context
    llama_tokens prompt_tgt(inp.begin(), inp.end() - 1);
    prompt_tgt.reserve(llama_n_ctx(ctx_tgt));

    int n_past = inp.size() - 1;

    common_speculative_begin(spec, seq_id, prompt_tgt);

    common_batch batch_tgt(ctx_tgt);

    llama_tokens draft;

    common_prompt_checkpoint ckpt;

    const auto t_enc_end = ggml_time_us();

    const auto t_dec_start = ggml_time_us();

    while (true) {
        // generate or reuse draft tokens
        //
        // this is the most important part of the speculation. the more probable tokens that are provided here
        // the better the performance will be. in theory, this computation can be performed asynchronously and even
        // offloaded to a remote device. it doesn't even have to be based on an LLM. instead, it can provide tokens
        // from a cache or lookup tables.
        //
        if (draft.empty()) {
            ckpt.update_pos(
                    prompt_tgt.size(),
                    llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), seq_id),
                    llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), seq_id));

            if (use_ckpt_dft) {
                ckpt.update_dft(ctx_dft, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
            }

            // determine the max draft that fits the remaining context and generation budget
            int n_draft_max = (int) llama_n_ctx(ctx_tgt) - n_past - 2;
            if (params.n_predict >= 0) {
                n_draft_max = std::min(n_draft_max, params.n_predict - n_predict - 1);
            }
            n_draft_max = std::max(n_draft_max, 0);

            // generate a new draft
            common_speculative_get_draft_params(spec, seq_id) = {
                /* .drafting   = */ true,
                /* .n_max      = */ n_draft_max,
                /* .pos0       = */ n_past,
                /* .id_last    = */ id_last,
                /* .prompt     = */ &prompt_tgt,
                /* .result     = */ &draft, // output
            };
            common_speculative_draft(spec);

            // save a checkpoint of the target context before evaluating the draft
            // this allows us to restore the state if partial draft acceptance occurs
            if (!draft.empty()) {
                if (use_ckpt_tgt) {
                    ckpt.update_tgt(ctx_tgt, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                }
            }

            // reset the draft context to the checkpoint before verification
            if (ctx_dft) {
                if (use_ckpt_dft) {
                    GGML_ASSERT(ckpt.load_dft(ctx_dft, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
                }

                llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, ckpt.pos_max + 1, -1);
            }
        } else {
            // we have a previous (partial) draft to reuse from checkpoint restoration
            if (use_ckpt_tgt) {
                GGML_ASSERT(!ckpt.empty());
            }
        }

        // always have a token to evaluate from before - id_last
        const int pos_base = n_past;
        batch_tgt.clear();
        batch_tgt.add(id_last, n_past++, seq_id, true);

        // evaluate the target model on [id_last, draft0, draft1, ..., draftN-1]
        {
            for (size_t i = 0; i < draft.size(); ++i) {
                batch_tgt.add(draft[i], n_past + i, seq_id, true);
            }


            llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch_tgt.get());
        }

        // feed the batch to the speculative implementation(s) - this drives the draft model, MTP, Eagle3, etc.
        if (!common_speculative_process(spec, batch_tgt)) {
            LOG_ERR("%s", "failed to process speculative batch\n");
            break;
        }

        // only save the sampler sampler state if we use checkpoints
        common_sampler_ptr smpl_save;
        if (use_ckpt_tgt) {
            smpl_save.reset(common_sampler_clone(smpl.get()));
        }

        // save the size of the draft being verified
        const size_t n_draft = draft.size();

        // sample from the full target batch and return the accepted tokens based on the target sampler
        //
        // for each token to be accepted, the sampler would have to sample that same token
        // in such cases, instead of decoding the sampled token as we normally do, we simply continue with the
        // available logits from the batch and sample the next token until we run out of logits or the sampler
        // disagrees with the draft
        //
        llama_tokens ids;
        if (!use_mtp_beam) {
            ids = common_sampler_sample_and_accept_n(smpl.get(), ctx_tgt, draft);
        } else {
            // entropy-gated MTP lookahead mini-beam: run normal fast acceptance on low-entropy tokens,
            // and expand top-W candidates with MTP + target verification on high-entropy fork tokens
            std::vector<beam_cand> cands;
            const int32_t n_steps = (int32_t) draft.size() + 1;

            for (int32_t m = 0; m < n_steps; ++m) {
                const float * logits_m = llama_get_logits_ith(ctx_tgt, m);
                const float ent = analyze_logits_beam(logits_m, n_vocab_tgt, params.mtp_beam_width, params.mtp_beam_min_p, cands);

                const int32_t pos_fork = pos_base + m;
                const bool room_for_beam = pos_fork + 1 + params.mtp_beam_depth < (int32_t) llama_n_ctx(ctx_tgt);
                const float * h_fork_ptr = llama_get_embeddings_nextn_ith(ctx_tgt, m);

                if (ent >= params.mtp_beam_entropy && cands.size() >= 2 && room_for_beam && h_fork_ptr != nullptr) {
                    n_beam_triggers++;
                    std::vector<float> h_fork(h_fork_ptr, h_fork_ptr + n_embd_tgt);

                    // trim KV cache back to pos_fork so MTP and target verification attend only to the committed prefix
                    llama_memory_seq_rm(llama_get_memory(ctx_tgt), seq_id, pos_fork + 1, -1);

                    const int32_t w_act = (int32_t) cands.size();
                    const int32_t depth = params.mtp_beam_depth;
                    std::vector<llama_tokens> cont(w_act);
                    std::vector<std::vector<float>> h_cur(w_act, h_fork);
                    std::vector<bool> alive(w_act, true);
                    for (int32_t w = 0; w < w_act; ++w) {
                        if (llama_vocab_is_eog(vocab, cands[w].id)) {
                            alive[w] = false;
                        }
                    }

                    // draft D continuation tokens for each candidate branch via MTP (1-token calls reuse ctx_dft's graph)
                    for (int32_t w = 0; w < w_act; ++w) {
                        if (!alive[w]) {
                            continue;
                        }
                        for (int32_t d = 0; d < depth && alive[w]; ++d) {
                            batch_beam_dft.clear();
                            const llama_token tok = (d == 0) ? cands[w].id : cont[w].back();
                            const int32_t idx = batch_beam_dft.add(tok, pos_fork + 1, seq_id, true);
                            batch_beam_dft.set_embd_state(idx, { h_cur[w].data(), 1, (size_t) n_embd_tgt });
                            if (llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_beam_dft.get()) != 0) {
                                alive[w] = false;
                                break;
                            }
                            const llama_token next_tok = best_draft_token(ctx_dft, 0, n_vocab_tgt);
                            cont[w].push_back(next_tok);
                            if (llama_vocab_is_eog(vocab, next_tok)) {
                                alive[w] = false;
                            } else if (d + 1 < depth) {
                                const float * hn = llama_get_embeddings_nextn_ith(ctx_dft, 0);
                                if (hn) {
                                    h_cur[w].assign(hn, hn + n_embd_tgt);
                                } else {
                                    alive[w] = false;
                                }
                            }
                        }
                    }

                    // score every branch with the real target model and pick the highest mean log-prob path
                    int32_t best_w = 0;
                    float best_score = -1e30f;
                    for (int32_t w = 0; w < w_act; ++w) {
                        double total_lp = cands[w].log_p;
                        int32_t n_toks_scored = 1;
                        if (!cont[w].empty()) {
                            batch_beam_tgt.clear();
                            batch_beam_tgt.add(cands[w].id, pos_fork + 1, seq_id, true);
                            for (size_t t = 0; t + 1 < cont[w].size(); ++t) {
                                batch_beam_tgt.add(cont[w][t], pos_fork + 2 + (int32_t) t, seq_id, true);
                            }
                            if (llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch_beam_tgt.get()) == 0) {
                                for (size_t t = 0; t < cont[w].size(); ++t) {
                                    const float * vl = llama_get_logits_ith(ctx_tgt, (int32_t) t);
                                    total_lp += exact_log_prob(vl, n_vocab_tgt, cont[w][t]);
                                    n_toks_scored++;
                                }
                            }
                            llama_memory_seq_rm(llama_get_memory(ctx_tgt), seq_id, pos_fork + 1, -1);
                        }
                        const float score = (float) (total_lp / (double) n_toks_scored);
                        if (score > best_score) {
                            best_score = score;
                            best_w     = w;
                        }
                    }

                    if (best_w != 0) {
                        n_beam_overrides++;
                    }
                    const llama_token win_id = cands[best_w].id;
                    common_sampler_accept(smpl.get(), win_id, true);
                    ids.push_back(win_id);
                    break;
                }

                const llama_token id = common_sampler_sample(smpl.get(), ctx_tgt, m);
                common_sampler_accept(smpl.get(), id, true);
                ids.push_back(id);
                if (m == (int32_t) draft.size() || id != draft[m]) {
                    break;
                }
            }
        }

        //LOG_DBG("ids: %s\n", string_from(ctx_tgt, ids).c_str());

        GGML_ASSERT(ids.size() > 0); // there will always be at least one accepted token

        // check for partial draft acceptance:
        // if the context doesn't support partial sequence removal, restore the checkpoint
        // and make the accepted tokens the new partial draft for the next iteration
        if (use_ckpt_tgt && ids.size() - 1 < n_draft) {
            LOG_DBG("partial acceptance: %zu < %zu, restoring checkpoint\n", ids.size() - 1, n_draft);

            draft = std::move(ids);

            {
                GGML_ASSERT(ckpt.load_tgt(ctx_tgt, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));

                llama_memory_seq_rm(llama_get_memory(ctx_tgt), seq_id, ckpt.pos_max + 1, -1);
            }

            if (ctx_dft) {
                GGML_ASSERT(ckpt.load_dft(ctx_dft, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));

                llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, ckpt.pos_max + 1, -1);
            }

            prompt_tgt.resize(ckpt.n_tokens);
            smpl = std::move(smpl_save);

            n_past = (int) prompt_tgt.size();

            continue;
        }

        common_speculative_accept(spec, seq_id, ids.size() - 1);

        // full acceptance: consume the draft and commit accepted tokens
        n_past    += ids.size() - 1;
        n_drafted += n_draft; // note: we ignore the discarded small drafts
        n_accept  += ids.size() - 1;
        n_predict += ids.size();

        // process the accepted tokens and update contexts
        //
        // this is the standard token post-processing that we normally do
        // in this case, we do it for a group of accepted tokens at once
        //
        for (size_t i = 0; i < ids.size(); ++i) {
            prompt_tgt.push_back(id_last);

            id_last = ids[i];

            if (llama_vocab_is_eog(vocab, id_last)) {
                has_eos = true;
                break;
            }

            const std::string token_str = common_token_to_piece(ctx_tgt, id_last);

            if (params.use_color && i + 1 < ids.size()) {
                LOG("\u001b[%dm%s\u001b[37m", (36 - 0 % 6), token_str.c_str());
            } else {
                LOG("%s", token_str.c_str());
            }
        }

        LOG_DBG("accepted %d/%d draft tokens, the last target token is: (%d)\n", (int) ids.size() - 1, (int) draft.size(), id_last);

        // clear the draft since it has been consumed
        draft.clear();

        {
            LOG_DBG("clear kv cache from any extra tokens, n_past = %d\n", n_past);

            llama_memory_seq_rm(llama_get_memory(ctx_tgt), seq_id, n_past, -1);

            if (ctx_dft) {
                llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, n_past, -1);
            }
        }

        if ((params.n_predict >= 0 && n_predict > params.n_predict) || has_eos) {
            break;
        }
    }

    auto t_dec_end = ggml_time_us();

    const int n_input = inp.size();

    LOG("\n\n");

    LOG_INF("encoded %4d tokens in %8.3f seconds, speed: %8.3f t/s\n", n_input,   (t_enc_end - t_enc_start) / 1e6f, inp.size() / ((t_enc_end - t_enc_start) / 1e6f));
    LOG_INF("decoded %4d tokens in %8.3f seconds, speed: %8.3f t/s\n", n_predict, (t_dec_end - t_dec_start) / 1e6f, n_predict  / ((t_dec_end - t_dec_start) / 1e6f));

    LOG_INF("\n");
    LOG_INF("n_draft   = %d\n", params_spec.draft.n_max);
    LOG_INF("n_predict = %d\n", n_predict);
    LOG_INF("n_drafted = %d\n", n_drafted);
    LOG_INF("n_accept  = %d\n", n_accept);
    LOG_INF("accept    = %.3f%%\n", n_drafted > 0 ? 100.0f * n_accept / n_drafted : 0.0f);
    if (use_mtp_beam) {
        LOG_INF("mtp_beam  = width=%d depth=%d entropy=%.2f | triggers=%d overrides=%d (%.1f%%)\n",
                params.mtp_beam_width, params.mtp_beam_depth, params.mtp_beam_entropy,
                n_beam_triggers, n_beam_overrides,
                n_beam_triggers > 0 ? 100.0f * n_beam_overrides / n_beam_triggers : 0.0f);
    }

    LOG_INF("\n");
    LOG_INF("draft:\n\n");
    common_speculative_print_stats(spec);

    LOG_INF("\n");
    LOG_INF("target:\n\n");
    common_perf_print(ctx_tgt, smpl.get());


    common_speculative_free(spec);

    llama_backend_free();

    LOG("\n\n");

    return 0;
}
