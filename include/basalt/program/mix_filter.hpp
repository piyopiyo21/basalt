// include/basalt/program/mix_filter.hpp - the answer-span language-mixing filter of Eke Hive (hive/token_mask.h, MIT,
// Copyright (c) 2026 The Eke Hive Authors), ported to Basalt's scan-and-redraw path (the grammar's).
//
// Eke Hive shifts the logits of listed tokens by Δ before every draw. Basalt draws first, so the filter here scans the
// window's picks in order: a pick on a list that the output's state shifts is kept with probability exp(-shift / T)
// (never under greedy), otherwise its row is drawn again with the shift as a bias and the window ends there. Kept or
// redrawn, the token is distributed as the shifted draw (top_k / top_p aside). Lists and class table: Eke Hive's
// tools/build_cjk_mask.py --context (ascending little-endian int32 ids; one class byte per token).
//
// On when BASALT_MIX_DIR names a folder holding fn-cjk-mask.bin and qwen-mix.{ctx,kor,glue,eng}.bin;
// BASALT_MIX_THINK=<think id>,<close id> (default 248068,248069: the Qwen4 vocabulary); BASALT_MIX_PENALTY (default 5);
// BASALT_MIX_PARA (default 3.5, 0 = off): the glue/eng shift at a fresh line after Korean prose of a Korean request (Eke Hive 20e75ea).
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <vector>

#include "basalt/log.hpp"

namespace basalt::program::mix {

constexpr uint8_t kCtxKor = 1, kCtxEnd = 2, kCtxForeign = 3, kCtxHan = 8, kCtxLatin = 16, kCtxOpen = 32, kCtxClose = 64,
                  kCtxLine = 128;
constexpr float kCtxMaxShift = 5.f;
constexpr float kCtxParaShift = 3.5f;   // gentle paragraph-start shift against English drift inside Korean answers
// list bits of a token: 1 unconditional, 2 kor, 4 glue, 8 eng
constexpr uint8_t kListU = 1, kListKor = 2, kListGlue = 4, kListEng = 8;

struct Tables {
    std::vector<uint8_t> cls;    // class byte per token (shorter than the vocabulary: the rest is 0)
    std::vector<uint8_t> lists;  // list bits per token, n_vocab long
    int32_t think_start = -1, think_end = -1;
    float penalty = 5.f, eng_cap = 5.f;
    float upenalty = 5.f;   // the unconditional list's shift (BASALT_MIX_UPENALTY, default: the penalty)
    float para_cap = kCtxParaShift;   // BASALT_MIX_PARA

    // the process's tables, loaded once from the environment; null when the filter is off or the files are unusable
    static std::shared_ptr<const Tables> get(int64_t n_vocab) {
        static std::once_flag once;
        static std::shared_ptr<const Tables> t;
        std::call_once(once, [&] { t = load(n_vocab); });
        return t;
    }

private:
    static bool read_file(const std::string& path, std::vector<uint8_t>& out) {
        FILE* f = std::fopen(path.c_str(), "rb");
        if (f == nullptr) return false;
        std::fseek(f, 0, SEEK_END);
        const long n = std::ftell(f);
        std::fseek(f, 0, SEEK_SET);
        out.resize(n > 0 ? (size_t) n : 0);
        const bool ok = n > 0 && std::fread(out.data(), 1, out.size(), f) == out.size();
        std::fclose(f);
        return ok;
    }
    static bool read_ids(const std::string& path, int64_t n_vocab, uint8_t bit, std::vector<uint8_t>& lists, size_t& count) {
        std::vector<uint8_t> raw;
        if (!read_file(path, raw) || raw.size() % 4 != 0) return false;
        count = raw.size() / 4;
        for (size_t i = 0; i < count; ++i) {
            const int32_t id = (int32_t) ((uint32_t) raw[4 * i] | (uint32_t) raw[4 * i + 1] << 8 |
                                          (uint32_t) raw[4 * i + 2] << 16 | (uint32_t) raw[4 * i + 3] << 24);
            if (id < 0 || id >= n_vocab) return false;
            lists[(size_t) id] |= bit;
        }
        return true;
    }
    static std::shared_ptr<const Tables> load(int64_t n_vocab) {
        const char* dir = std::getenv("BASALT_MIX_DIR");
        if (dir == nullptr || *dir == 0 || n_vocab <= 0) return nullptr;
        auto t = std::make_shared<Tables>();
        const std::string d = std::string(dir) + "/";
        t->lists.assign((size_t) n_vocab, 0);
        size_t nu = 0, nk = 0, ng = 0, ne = 0;
        if (!read_file(d + "qwen-mix.ctx.bin", t->cls) || (int64_t) t->cls.size() > n_vocab ||
            !read_ids(d + "fn-cjk-mask.bin", n_vocab, kListU, t->lists, nu) ||
            !read_ids(d + "qwen-mix.kor.bin", n_vocab, kListKor, t->lists, nk) ||
            !read_ids(d + "qwen-mix.glue.bin", n_vocab, kListGlue, t->lists, ng) ||
            !read_ids(d + "qwen-mix.eng.bin", n_vocab, kListEng, t->lists, ne)) {
            basalt::log::error("basalt mix", "BASALT_MIX_DIR=%s: the lists are missing or do not fit this vocabulary; filter off", dir);
            return nullptr;
        }
        t->think_start = 248068;
        t->think_end = 248069;
        if (const char* e = std::getenv("BASALT_MIX_THINK"); e && *e) std::sscanf(e, "%d,%d", &t->think_start, &t->think_end);
        if (const char* e = std::getenv("BASALT_MIX_PENALTY"); e && *e) {
            const float v = (float) std::atof(e);
            if (v > 0.f && std::isfinite(v)) t->penalty = v;
        }
        t->upenalty = t->penalty;
        if (const char* e = std::getenv("BASALT_MIX_UPENALTY"); e && *e) {
            const float v = (float) std::atof(e);
            if (v >= 0.f && std::isfinite(v)) t->upenalty = v;
        }
        if (const char* e = std::getenv("BASALT_MIX_PARA"); e && *e) {
            const float v = (float) std::atof(e);
            if (v >= 0.f && std::isfinite(v)) t->para_cap = v;
        }
        basalt::log::info("basalt mix", "language-mixing filter on: %zu unconditional, %zu kor, %zu glue, %zu eng tokens, "
                          "class table %zu, shift %g (unconditional %g, paragraph %g), think %d/%d", nu, nk, ng, ne, t->cls.size(), (double) t->penalty, (double) t->upenalty, (double) t->para_cap,
                          t->think_start, t->think_end);
        return t;
    }
};

// One request's filter: Eke Hive's tmask::State over the output, and the scan / redraw of the picks.
class Filter {
public:
    // `prompt` ends where generation starts: a thinking block it leaves open defers the filter until it is closed
    // `foreign`: the request asks for Japanese / Chinese / Han text (the server's judgement): the unconditional list is off
    // `kor_prompt`: the last user message holds Hangul (the paragraph-start shift is on)
    Filter(std::shared_ptr<const Tables> t, const int64_t* prompt, size_t n, uint64_t seed, bool foreign = false, bool kor_prompt = false)
        : t_(std::move(t)), rng_(seed), u_off_(foreign), kor_prompt_(kor_prompt) {
        for (size_t i = n; i-- > 0;) {
            if (prompt[i] == t_->think_end) break;
            if (prompt[i] == t_->think_start) { in_think_ = true; break; }
        }
    }

    // Feeds out[first..rows) in order and returns the first row whose pick the filter redraws, or -1. The state has
    // then advanced over every row before it. `temperature` <= 0 or `greedy`: a shifted pick is always redrawn.
    int scan(const int32_t* out, int rows, int first, float temperature, bool greedy) {
        for (int i = first; i < rows; ++i) {
            const float s = shift_of(out[i]);
            if (s > 0.f) {
                const bool keep = !greedy && temperature > 0.f &&
                                  std::uniform_real_distribution<double>(0.0, 1.0)(rng_) < std::exp(-(double) s / temperature);
                if (!keep) { ++redraws_; return i; }
                ++kept_;
            }
            feed(out[i]);
        }
        return -1;
    }
    // the bias of the next draw: the shifts of the state's lists (n_vocab floats)
    const std::vector<float>& bias() {
        const float u = row(), k = row_kor(), g = row_glue(), e = row_eng();
        bias_.assign(t_->lists.size(), 0.f);
        for (size_t i = 0; i < bias_.size(); ++i) {
            const uint8_t l = t_->lists[i];
            if (l == 0) continue;
            float s = 0.f;
            if (l & kListU) s += u;
            if (l & kListKor) s += k;
            if (l & kListGlue) s += g;
            if (l & kListEng) s += e;
            bias_[i] = -s;
        }
        return bias_;
    }
    void feed(int32_t tok) {
        if (tok >= 0 && (size_t) tok < t_->cls.size()) {
            const uint8_t c = t_->cls[(size_t) tok], e = c & 3;
            const bool is_fence = e == kCtxEnd && (c & kCtxHan);              // toggles a ``` code fence
            const bool is_quote = e == kCtxEnd && (c & 4) && !is_fence;       // ends in a straight double quote
            const bool was_kor = kor_ || para_kor_;
            if (c & kCtxLine) depth_ = 0;
            if ((c & kCtxClose) && depth_ > 0 && --depth_ == 0) {
                kor_ = saved_ & 1; kor_eng_ = saved_ & 2; foreign_ = saved_ & 4; para_eng_ = para_kor_ = false;
            }
            if (c & kCtxOpen) {
                if (depth_ == 0) saved_ = (uint8_t) ((kor_ ? 1 : 0) | (kor_eng_ ? 2 : 0) | (foreign_ ? 4 : 0));
                if (depth_ < 255) ++depth_;
            }
            if (is_fence) {
                in_code_ = !in_code_;
                kor_ = kor_eng_ = para_eng_ = para_kor_ = false;
            } else if (e == kCtxKor) {
                kor_ = true; kor_seen_ = true; foreign_ = false; para_eng_ = para_kor_ = false;
                kor_eng_ = !(c & kCtxLatin);
            } else if (is_quote) {
                kor_eng_ = false;   // English quoted after Korean stays free; single ideographs stay shifted (kor_)
                if (c & kCtxLatin) para_eng_ = false;
            } else {
                if (e == kCtxEnd) {
                    kor_ = kor_eng_ = false;
                    para_eng_ = para_kor_ = (c & kCtxLine) && kor_prompt_ && kor_seen_ && was_kor && !foreign_ && !in_code_ && depth_ == 0;
                } else if (e == kCtxForeign) {
                    kor_ = kor_eng_ = para_eng_ = para_kor_ = false; foreign_ = true;
                } else if ((c & kCtxHan) && !kor_ && !para_kor_) {
                    foreign_ = true;
                }
                if (c & kCtxLatin) { kor_eng_ = false; para_eng_ = false; }
            }
        }
        if (in_think_) {
            if (tok == t_->think_end) { in_think_ = false; kor_ = kor_eng_ = kor_seen_ = para_eng_ = para_kor_ = in_code_ = foreign_ = false; depth_ = 0; }
        } else if (tok == t_->think_start) in_think_ = true;
    }
    int64_t redraws() const { return redraws_; }
    int64_t kept() const { return kept_; }

private:
    float shift_of(int32_t tok) const {
        if (tok < 0 || (size_t) tok >= t_->lists.size()) return 0.f;
        const uint8_t l = t_->lists[(size_t) tok];
        if (l == 0) return 0.f;
        float s = 0.f;
        if (l & kListU) s += row();
        if (l & kListKor) s += row_kor();
        if (l & kListGlue) s += row_glue();
        if (l & kListEng) s += row_eng();
        return s;
    }
    float ctx(float cap) const { return t_->penalty < cap ? t_->penalty : cap; }
    float row() const { return !in_think_ && !foreign_ && !u_off_ ? t_->upenalty : 0.f; }
    float row_kor() const { return !in_think_ && (kor_ || para_kor_) ? ctx(kCtxMaxShift) : 0.f; }
    float row_glue() const {
        if (in_think_) return 0.f;
        if (kor_eng_) return ctx(kCtxMaxShift);
        return para_eng_ && t_->para_cap > 0.f ? ctx(t_->para_cap) : 0.f;
    }
    float row_eng() const {
        if (in_think_ || t_->eng_cap <= 0.f) return 0.f;
        if (kor_eng_) return ctx(t_->eng_cap);
        return para_eng_ && t_->para_cap > 0.f ? ctx(t_->para_cap < t_->eng_cap ? t_->para_cap : t_->eng_cap) : 0.f;
    }

    std::shared_ptr<const Tables> t_;
    std::mt19937_64 rng_;
    std::vector<float> bias_;
    bool u_off_ = false, kor_prompt_ = false;
    bool in_think_ = false, kor_ = false, kor_eng_ = false, foreign_ = false;
    bool kor_seen_ = false, para_eng_ = false, para_kor_ = false, in_code_ = false;
    uint8_t depth_ = 0, saved_ = 0;
    int64_t redraws_ = 0, kept_ = 0;
};

}  // namespace basalt::program::mix
