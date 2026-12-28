#include "declarative-attn.h"
#include "common.h"

#include <algorithm>
#include <cctype>
#include <sstream>

static constexpr size_t DA_SCAN_BUF_MAX = 512;

static std::string to_lower_ascii(const std::string & s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        out.push_back((char) std::tolower(c));
    }
    return out;
}

static bool parse_nonneg_ints(const std::string & s, std::vector<int32_t> & out) {
    out.clear();
    size_t i = 0;
    while (i < s.size()) {
        if (std::isdigit((unsigned char) s[i])) {
            int64_t val = 0;
            while (i < s.size() && std::isdigit((unsigned char) s[i])) {
                if (val < 100000000) {
                    val = val * 10 + (s[i] - '0');
                }
                ++i;
            }
            out.push_back((int32_t) val);
        } else {
            ++i;
        }
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return !out.empty();
}

void common_da_state::reset() {
    enabled        = false;
    pos_prefix_end = 0;
    pos_gen_start  = 0;
    chunks.clear();
    mode = COMMON_DA_MODE_GLOBAL;
    active_ids.clear();
    scan_buf.clear();
    n_transitions = 0;
}

void common_da_state::init_from_prompt(
        const llama_vocab * vocab,
        const std::vector<llama_token> & tokens,
        int32_t target_chunk_size) {
    reset();

    chunk_size = std::max<int32_t>(256, target_chunk_size);
    const int64_t n_tok = (int64_t) tokens.size();
    if (vocab == nullptr || n_tok <= 0) {
        return;
    }

    pos_gen_start = (llama_pos) n_tok;

    // detokenize piecewise while tracking token index -> byte offset in prompt text
    std::string text;
    std::vector<size_t> tok_byte_off;
    tok_byte_off.reserve(tokens.size() + 1);
    text.reserve(tokens.size() * 4);

    for (size_t i = 0; i < tokens.size(); ++i) {
        tok_byte_off.push_back(text.size());
        text += common_token_to_piece(vocab, tokens[i], false);
    }
    tok_byte_off.push_back(text.size());

    auto byte_to_tok = [&](size_t byte_pos) -> llama_pos {
        auto it = std::upper_bound(tok_byte_off.begin(), tok_byte_off.end(), byte_pos);
        if (it == tok_byte_off.begin()) {
            return 0;
        }
        const size_t idx = (size_t) std::distance(tok_byte_off.begin(), it) - 1;
        return (llama_pos) std::min(idx, tokens.size());
    };

    // scan for explicit <chunk ...>...</chunk> spans (linear scan, no regex)
    const std::string lower = to_lower_ascii(text);
    size_t cur = 0;
    int32_t next_auto_id = 1;
    while (cur < lower.size()) {
        const size_t open = lower.find("<chunk", cur);
        if (open == std::string::npos) {
            break;
        }
        const size_t open_end = lower.find('>', open + 6);
        if (open_end == std::string::npos) {
            break;
        }
        const char after_kw = lower[open + 6];
        if (after_kw != '>' && after_kw != ' ' && after_kw != '\t' && after_kw != '\n' && after_kw != '\r') {
            cur = open + 6;
            continue;
        }

        const size_t close = lower.find("</chunk>", open_end + 1);
        const size_t next_open = lower.find("<chunk", open_end + 1);
        size_t span_end = text.size();
        if (close != std::string::npos && (next_open == std::string::npos || close < next_open)) {
            span_end = close + 8;
        } else if (next_open != std::string::npos) {
            span_end = next_open;
        }

        std::vector<int32_t> ids;
        const std::string header = lower.substr(open + 6, open_end - (open + 6));
        const int32_t cid = parse_nonneg_ints(header, ids) ? ids[0] : next_auto_id;
        next_auto_id = std::max(next_auto_id, cid + 1);

        const llama_pos p0 = byte_to_tok(open);
        const llama_pos p1 = byte_to_tok(span_end);
        if (p1 > p0) {
            chunks.push_back({ cid, p0, p1 });
        }
        cur = span_end;
    }

    if (!chunks.empty()) {
        pos_prefix_end = chunks.front().p0;
        pos_gen_start  = std::min<llama_pos>((llama_pos) n_tok, chunks.back().p1);
        enabled = true;
        return;
    }

    // no explicit <chunk> tags: auto-partition long prompts (> 2 chunks)
    if (n_tok < (int64_t) chunk_size * 2) {
        return;
    }

    const llama_pos keep_edge = (llama_pos) std::min<int64_t>(256, n_tok / 8);
    pos_prefix_end = keep_edge;
    const llama_pos body_end = (llama_pos) n_tok - keep_edge;
    pos_gen_start = body_end;

    int32_t cid = 1;
    for (llama_pos p = pos_prefix_end; p < body_end; p += chunk_size) {
        const llama_pos p1 = std::min(body_end, p + chunk_size);
        chunks.push_back({ cid++, p, p1 });
    }

    enabled = !chunks.empty();
}

bool common_da_state::feed_token(const std::string & piece) {
    if (!is_active() || piece.empty()) {
        return false;
    }

    scan_buf += piece;
    if (scan_buf.size() > DA_SCAN_BUF_MAX) {
        scan_buf.erase(0, scan_buf.size() - DA_SCAN_BUF_MAX);
    }

    bool changed = false;

    while (true) {
        const size_t lt = scan_buf.find('<');
        if (lt == std::string::npos) {
            scan_buf.clear();
            break;
        }
        if (lt > 0) {
            scan_buf.erase(0, lt);
        }

        const size_t gt = scan_buf.find('>');
        if (gt == std::string::npos) {
            // incomplete tag, keep waiting (bounded by DA_SCAN_BUF_MAX)
            break;
        }

        // if a bare '<' (e.g. math comparison) precedes another '<' before '>', advance to the inner '<'
        const size_t next_lt = scan_buf.find('<', 1);
        if (next_lt != std::string::npos && next_lt < gt) {
            scan_buf.erase(0, next_lt);
            continue;
        }

        const std::string inner = to_lower_ascii(scan_buf.substr(1, gt - 1));

        // trim leading/trailing ASCII whitespace
        size_t s0 = 0;
        while (s0 < inner.size() && std::isspace((unsigned char) inner[s0])) {
            ++s0;
        }
        size_t s1 = inner.size();
        while (s1 > s0 && std::isspace((unsigned char) inner[s1 - 1])) {
            --s1;
        }
        const std::string tag = inner.substr(s0, s1 - s0);

        // handle <focus>1, 3</focus> body syntax if tag is bare "focus"
        if (tag == "focus") {
            const std::string lower_rest = to_lower_ascii(scan_buf.substr(gt + 1));
            const size_t close_pos = lower_rest.find("</focus>");
            if (close_pos == std::string::npos) {
                // wait for closing </focus> unless buffer is full
                if (scan_buf.size() < DA_SCAN_BUF_MAX) {
                    break;
                }
                scan_buf.erase(0, gt + 1);
                continue;
            }
            const std::string body = lower_rest.substr(0, close_pos);
            std::vector<int32_t> ids;
            if (parse_nonneg_ints(body, ids)) {
                if (mode != COMMON_DA_MODE_FOCUS || active_ids != ids) {
                    mode = COMMON_DA_MODE_FOCUS;
                    active_ids = std::move(ids);
                    ++n_transitions;
                    changed = true;
                }
            }
            scan_buf.erase(0, gt + 1 + close_pos + 8);
            continue;
        }

        scan_buf.erase(0, gt + 1);

        if (tag == "global" || tag == "global/") {
            if (mode != COMMON_DA_MODE_GLOBAL || !active_ids.empty()) {
                mode = COMMON_DA_MODE_GLOBAL;
                active_ids.clear();
                ++n_transitions;
                changed = true;
            }
        } else if (tag == "local" || tag == "local/") {
            if (mode != COMMON_DA_MODE_LOCAL || !active_ids.empty()) {
                mode = COMMON_DA_MODE_LOCAL;
                active_ids.clear();
                ++n_transitions;
                changed = true;
            }
        } else if (tag.rfind("focus", 0) == 0 && tag.size() > 5 &&
                   (std::isspace((unsigned char) tag[5]) || tag[5] == ':' || tag[5] == '=')) {
            std::vector<int32_t> ids;
            if (parse_nonneg_ints(tag.substr(5), ids)) {
                if (mode != COMMON_DA_MODE_FOCUS || active_ids != ids) {
                    mode = COMMON_DA_MODE_FOCUS;
                    active_ids = std::move(ids);
                    ++n_transitions;
                    changed = true;
                }
            }
        }
    }

    return changed;
}

bool common_da_state::apply_mask(llama_memory_t mem, llama_seq_id seq_id) const {
    if (!mem || !is_active()) {
        return false;
    }

    if (mode == COMMON_DA_MODE_GLOBAL) {
        return llama_memory_seq_mask_set(mem, seq_id, nullptr, 0);
    }

    std::vector<llama_pos_range> ranges;
    if (pos_prefix_end > 0) {
        ranges.push_back({ 0, pos_prefix_end });
    }

    if (mode == COMMON_DA_MODE_FOCUS) {
        bool matched = false;
        for (int32_t req_id : active_ids) {
            for (const auto & c : chunks) {
                if (c.id == req_id) {
                    ranges.push_back({ c.p0, c.p1 });
                    matched = true;
                    break;
                }
            }
        }
        // fall back to full visibility if model emitted unknown chunk IDs
        if (!matched) {
            return llama_memory_seq_mask_set(mem, seq_id, nullptr, 0);
        }
    }

    ranges.push_back({ pos_gen_start, -1 });
    return llama_memory_seq_mask_set(mem, seq_id, ranges.data(), ranges.size());
}

std::string common_da_state::describe_mode() const {
    if (mode == COMMON_DA_MODE_GLOBAL) {
        return "global";
    }
    if (mode == COMMON_DA_MODE_LOCAL) {
        return "local";
    }
    std::ostringstream oss;
    oss << "focus[";
    for (size_t i = 0; i < active_ids.size(); ++i) {
        if (i > 0) {
            oss << ",";
        }
        oss << active_ids[i];
    }
    oss << "]";
    return oss.str();
}
