// Fast C++17 batched 1D K-Disjoint-Intervals DP, greedy/fixed-grid span selectors,
// and exact IEEE-754 32-bit integer bisection compaction for Context Folding.
// Compiled via: g++ -O3 -shared -fPIC -std=c++17 src/_fast_dp.cpp -o src/_fast_dp.so
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace {

inline float neg_inf() {
    return -std::numeric_limits<float>::infinity();
}

inline uint32_t f32_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

inline float canonical_score(float s) {
    if (s != s) return neg_inf();
    if (s == 0.0f) return 0.0f;
    return s;
}

inline uint32_t priority_key(float pr) {
    const uint32_t u = f32_bits(canonical_score(pr));
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

inline float span_kernel_weight(int t, int S, int use_asymmetric) {
    if (S <= 1 || !use_asymmetric) return 1.0f;
    const int r_left = S >> 2;
    if (t <= r_left) {
        if (r_left == 0) return 1.50f;
        return 1.10f + 0.40f * (static_cast<float>(t) / static_cast<float>(r_left));
    }
    const int denom = (S - 1) - r_left;
    return 1.50f - 0.75f * (static_cast<float>(t - r_left) / static_cast<float>(denom));
}

} // namespace

extern "C" {

// Batched per-head span scoring & selection.
// selector_mode: 0 = exact 1D DP, 1 = greedy non-overlapping, 2 = fixed S-aligned grid.
void fast_select_spans_batch(
    const float* e_norms,            // [H, B]
    const float* v_norms,            // [H, B]
    const uint32_t* hit_snap,        // [H, B] or nullptr
    const float* hist_rms,           // [H] or nullptr
    const uint8_t* hist_valid,       // [H] or nullptr
    const uint8_t* prev_edge_active, // [H] or nullptr
    const float* prev_edge_score,    // [H] or nullptr
    int H,
    int B,
    int k_keep,
    int span_len,
    float sal_lambda,
    int use_global_sigma_ref,
    int use_causal_envelope,
    float envelope_decay,
    int use_asymmetric_kernel,
    int use_page_stitch,
    int selector_mode,
    float* out_scores,               // [H, B]
    uint8_t* out_is_sparse,          // [H, B]
    int32_t* out_selected,           // [H, max(1, k_keep)] (-1 padded if greedy deadlocks)
    int32_t* out_n_selected          // [H]
) {
    if (H <= 0 || B <= 0) return;
    if (k_keep < 0) k_keep = 0;
    if (k_keep > B) k_keep = B;
    const int sel_stride = (k_keep > 0) ? k_keep : 1;
    const int S = (span_len < 1) ? 1 : ((span_len > B) ? B : span_len);

    std::vector<float> s_tok(static_cast<size_t>(B));
    std::vector<float> s_env(static_cast<size_t>(B));
    std::vector<float> kw(static_cast<size_t>(S));
    float kw_sum = 0.0f;
    for (int t = 0; t < S; ++t) {
        kw[static_cast<size_t>(t)] = span_kernel_weight(t, S, use_asymmetric_kernel);
        kw_sum += kw[static_cast<size_t>(t)];
    }
    const float inv_kw_sum = 1.0f / kw_sum;
    const int n_win = B - S + 1;
    std::vector<float> U(static_cast<size_t>(std::max(1, n_win)));
    std::vector<int> order(static_cast<size_t>(B));

    // Pre-allocate DP workspace
    const int K_max = (S >= 1) ? (k_keep / S) : 0;
    std::vector<float> dp_prev(static_cast<size_t>(B + 1));
    std::vector<float> dp_cur(static_cast<size_t>(B + 1));
    std::vector<uint8_t> take_table;
    if (S >= 2 && selector_mode == 0 && K_max > 0) {
        take_table.resize(static_cast<size_t>(K_max) * static_cast<size_t>(B + 1));
    }
    std::vector<int> starts;
    starts.reserve(static_cast<size_t>(std::max(1, K_max)));

    for (int h = 0; h < H; ++h) {
        const float* en = e_norms + static_cast<size_t>(h) * B;
        const float* vn = v_norms + static_cast<size_t>(h) * B;
        const uint32_t* hs = hit_snap ? (hit_snap + static_cast<size_t>(h) * B) : nullptr;
        float* o_sc = out_scores + static_cast<size_t>(h) * B;
        uint8_t* o_sp = out_is_sparse + static_cast<size_t>(h) * B;
        int32_t* o_sel = out_selected + static_cast<size_t>(h) * sel_stride;

        for (int i = 0; i < B; ++i) {
            o_sc[i] = 0.0f;
            o_sp[i] = 0u;
        }
        for (int i = 0; i < sel_stride; ++i) o_sel[i] = -1;
        out_n_selected[h] = 0;

        float sum_v2 = 0.0f;
        uint32_t max_hit = 0u;
        for (int i = 0; i < B; ++i) {
            sum_v2 += vn[i] * vn[i];
            if (hs && hs[i] > max_hit) max_hit = hs[i];
        }
        const float page_rms_v = std::sqrt(sum_v2 / static_cast<float>(B) + 1e-12f);
        const float lam = (max_hit > 0u) ? sal_lambda : 0.0f;

        if (use_global_sigma_ref) {
            float sigma_ref = page_rms_v;
            if (hist_rms && hist_valid && hist_valid[h]) {
                const float half_page = 0.5f * page_rms_v;
                sigma_ref = (hist_rms[h] > half_page) ? hist_rms[h] : half_page;
            }
            const float denom = sigma_ref + 1e-6f;
            for (int i = 0; i < B; ++i) {
                const float base = en[i] / denom;
                const uint32_t hc = hs ? std::min<uint32_t>(hs[i], 65535u) : 0u;
                const float bonus = (lam > 0.0f && hc > 0u) ? (lam * std::log(1.0f + static_cast<float>(hc))) : 0.0f;
                const float sc = canonical_score(base + bonus);
                s_tok[static_cast<size_t>(i)] = sc;
                o_sc[i] = sc;
            }
        } else {
            // Negative control: page-local Z-score (vulnerable to dense multi-token needle pages)
            const float denom = page_rms_v + 1e-6f;
            float mean_raw = 0.0f;
            for (int i = 0; i < B; ++i) {
                const float base = en[i] / denom;
                const uint32_t hc = hs ? std::min<uint32_t>(hs[i], 65535u) : 0u;
                const float bonus = (lam > 0.0f && hc > 0u) ? (lam * std::log(1.0f + static_cast<float>(hc))) : 0.0f;
                const float r = base + bonus;
                s_tok[static_cast<size_t>(i)] = r;
                mean_raw += r;
            }
            mean_raw /= static_cast<float>(B);
            float var_raw = 0.0f;
            for (int i = 0; i < B; ++i) {
                const float diff = s_tok[static_cast<size_t>(i)] - mean_raw;
                var_raw += diff * diff;
            }
            const float std_raw = std::sqrt(var_raw / static_cast<float>(B) + 1e-12f);
            const float inv_std = 1.0f / (std_raw + 1e-6f);
            for (int i = 0; i < B; ++i) {
                const float sc = canonical_score((s_tok[static_cast<size_t>(i)] - mean_raw) * inv_std);
                s_tok[static_cast<size_t>(i)] = sc;
                o_sc[i] = sc;
            }
        }

        if (k_keep == 0) continue;

        if (S <= 1) {
            for (int i = 0; i < B; ++i) order[static_cast<size_t>(i)] = i;
            std::sort(order.begin(), order.end(), [&](int a, int b) {
                const uint32_t ka = priority_key(o_sc[a]);
                const uint32_t kb = priority_key(o_sc[b]);
                if (ka != kb) return ka > kb;
                return a < b;
            });
            out_n_selected[h] = k_keep;
            for (int r = 0; r < k_keep; ++r) {
                const int idx = order[static_cast<size_t>(r)];
                o_sp[idx] = 1u;
                o_sel[r] = idx;
            }
            std::sort(o_sel, o_sel + k_keep);
            continue;
        }

        const int K = k_keep / S;
        if (K <= 0 || K * S > B) continue;

        // 1. Causal rightward surprise envelope + optional page-edge stitch
        if (use_causal_envelope) {
            float sum_s = 0.0f;
            for (int i = 0; i < B; ++i) sum_s += s_tok[static_cast<size_t>(i)];
            const float mean_s = sum_s / static_cast<float>(B);

            const bool edge_act = (use_page_stitch && prev_edge_active && prev_edge_active[h]);
            const float edge_sc = (edge_act && prev_edge_score) ? prev_edge_score[h] : 0.0f;
            if (edge_act && edge_sc > mean_s) {
                const float carry = mean_s + envelope_decay * (edge_sc - mean_s);
                s_env[0] = (carry > s_tok[0]) ? carry : s_tok[0];
            } else {
                s_env[0] = s_tok[0];
            }
            for (int i = 1; i < B; ++i) {
                const float excess = s_env[static_cast<size_t>(i - 1)] - mean_s;
                const float carry = (excess > 0.0f) ? (mean_s + envelope_decay * excess) : mean_s;
                s_env[static_cast<size_t>(i)] = (carry > s_tok[static_cast<size_t>(i)]) ? carry : s_tok[static_cast<size_t>(i)];
            }
        } else {
            for (int i = 0; i < B; ++i) s_env[static_cast<size_t>(i)] = s_tok[static_cast<size_t>(i)];
        }

        // 2. Span kernel window scores U[0..B-S]
        for (int w = 0; w < n_win; ++w) {
            float acc = 0.0f;
            for (int t = 0; t < S; ++t) {
                acc += kw[static_cast<size_t>(t)] * s_env[static_cast<size_t>(w + t)];
            }
            U[static_cast<size_t>(w)] = canonical_score(acc * inv_kw_sum);
        }

        starts.clear();
        if (selector_mode == 0) {
            // Exact 1D K-Disjoint-Intervals DP
            std::fill(dp_prev.begin(), dp_prev.end(), 0.0f);
            std::fill(take_table.begin(), take_table.end(), 0u);
            for (int r = 1; r <= K; ++r) {
                const int i_min = r * S;
                const int i_max = B - (K - r) * S;
                for (int i = 0; i < i_min; ++i) dp_cur[static_cast<size_t>(i)] = neg_inf();
                uint8_t* take_r = take_table.data() + static_cast<size_t>(r - 1) * static_cast<size_t>(B + 1);
                for (int i = i_min; i <= i_max; ++i) {
                    const float skip = (i > i_min) ? dp_cur[static_cast<size_t>(i - 1)] : neg_inf();
                    const float cand = dp_prev[static_cast<size_t>(i - S)] + U[static_cast<size_t>(i - S)];
                    if (i == i_min || cand > skip) {
                        dp_cur[static_cast<size_t>(i)] = cand;
                        take_r[i] = 1u;
                    } else {
                        dp_cur[static_cast<size_t>(i)] = skip;
                    }
                }
                for (int i = i_min; i <= i_max; ++i) dp_prev[static_cast<size_t>(i)] = dp_cur[static_cast<size_t>(i)];
            }
            starts.resize(static_cast<size_t>(K));
            int cur_i = B;
            for (int r = K; r >= 1; --r) {
                const int i_min = r * S;
                const uint8_t* take_r = take_table.data() + static_cast<size_t>(r - 1) * static_cast<size_t>(B + 1);
                while (cur_i > i_min && take_r[cur_i] == 0u) --cur_i;
                starts[static_cast<size_t>(r - 1)] = cur_i - S;
                cur_i -= S;
            }
        } else if (selector_mode == 1) {
            // Greedy non-overlapping peak picker (can deadlock on parking-lot inputs!)
            std::vector<int> win_order(static_cast<size_t>(n_win));
            for (int w = 0; w < n_win; ++w) win_order[static_cast<size_t>(w)] = w;
            std::sort(win_order.begin(), win_order.end(), [&](int a, int b) {
                const uint32_t ka = priority_key(U[static_cast<size_t>(a)]);
                const uint32_t kb = priority_key(U[static_cast<size_t>(b)]);
                if (ka != kb) return ka > kb;
                return a < b;
            });
            for (int idx = 0; idx < n_win && static_cast<int>(starts.size()) < K; ++idx) {
                const int w = win_order[static_cast<size_t>(idx)];
                bool overlaps = false;
                for (int sw : starts) {
                    if (std::abs(w - sw) < S) {
                        overlaps = true;
                        break;
                    }
                }
                if (!overlaps) starts.push_back(w);
            }
            std::sort(starts.begin(), starts.end());
        } else {
            // Fixed S-aligned grid blocks: 0, S, 2S, ...
            const int n_blocks = B / S;
            std::vector<int> blk_order(static_cast<size_t>(n_blocks));
            for (int b = 0; b < n_blocks; ++b) blk_order[static_cast<size_t>(b)] = b * S;
            std::sort(blk_order.begin(), blk_order.end(), [&](int a, int b) {
                const uint32_t ka = priority_key(U[static_cast<size_t>(a)]);
                const uint32_t kb = priority_key(U[static_cast<size_t>(b)]);
                if (ka != kb) return ka > kb;
                return a < b;
            });
            const int take_k = std::min(K, n_blocks);
            for (int r = 0; r < take_k; ++r) starts.push_back(blk_order[static_cast<size_t>(r)]);
            std::sort(starts.begin(), starts.end());
        }

        const int n_spans = static_cast<int>(starts.size());
        out_n_selected[h] = n_spans * S;
        for (int r = 0; r < n_spans; ++r) {
            const int w = starts[static_cast<size_t>(r)];
            const float span_score = U[static_cast<size_t>(w)];
            for (int t = 0; t < S; ++t) {
                o_sp[w + t] = 1u;
                o_sel[r * S + t] = w + t;
                o_sc[w + t] = span_score;
            }
        }
    }
}

// Batched exact IEEE-754 32-bit integer bisection compaction (atomic span-group or token-wise).
void fast_compact_spans_batch(
    const float* sp_score,     // [H, N]
    const int32_t* sp_pos,     // [H, N]
    const uint32_t* sp_hit,    // [H, N] or nullptr
    int H,
    int N,
    int compact_keep,
    int F_ref,
    int span_len,
    int atomic_compaction,
    float age_slope,
    float sal_lambda,
    uint8_t* out_keep_mask,    // [H, N]
    int32_t* out_kept_indices  // [H, max(1, compact_keep)]
) {
    if (H <= 0 || N <= 0) return;
    const int S = (atomic_compaction && span_len > 1) ? span_len : 1;
    const int n_groups = N / S;
    const int keep_groups = std::min(n_groups, std::max(0, compact_keep / S));
    const int keep_stride = (compact_keep > 0) ? compact_keep : 1;

    std::vector<uint32_t> keys(static_cast<size_t>(std::max(1, n_groups)));

    for (int h = 0; h < H; ++h) {
        const float* sc = sp_score + static_cast<size_t>(h) * N;
        const int32_t* pos = sp_pos + static_cast<size_t>(h) * N;
        const uint32_t* hit = sp_hit ? (sp_hit + static_cast<size_t>(h) * N) : nullptr;
        uint8_t* km = out_keep_mask + static_cast<size_t>(h) * N;
        int32_t* ki = out_kept_indices + static_cast<size_t>(h) * keep_stride;

        std::memset(km, 0, static_cast<size_t>(N));
        for (int i = 0; i < keep_stride; ++i) ki[i] = -1;
        if (n_groups <= 0 || keep_groups <= 0) continue;

        if (keep_groups >= n_groups) {
            for (int i = 0; i < n_groups * S; ++i) {
                km[i] = 1u;
                ki[i] = i;
            }
            continue;
        }

        for (int g = 0; g < n_groups; ++g) {
            const int base = g * S;
            uint32_t hit_sum = 0u;
            if (hit) {
                for (int t = 0; t < S; ++t) {
                    const uint32_t hv = hit[base + t];
                    hit_sum = (hit_sum > 65535u - hv) ? 65535u : (hit_sum + hv);
                }
            }
            const float age = static_cast<float>(F_ref - pos[base]);
            const float bonus = (hit_sum > 0u && sal_lambda > 0.0f)
                ? (sal_lambda * std::log(1.0f + static_cast<float>(hit_sum)))
                : 0.0f;
            const float pr = sc[base] + bonus - age_slope * age;
            keys[static_cast<size_t>(g)] = priority_key(pr);
        }

        uint32_t lo = 0u, hi = 0xffffffffu;
        while (lo < hi) {
            const uint32_t mid = lo + ((hi - lo) >> 1);
            int cnt = 0;
            for (int g = 0; g < n_groups; ++g) {
                if (keys[static_cast<size_t>(g)] > mid) ++cnt;
            }
            if (cnt >= keep_groups) lo = mid + 1u;
            else hi = mid;
        }
        const uint32_t thresh = lo;
        int gt_cnt = 0;
        for (int g = 0; g < n_groups; ++g) {
            if (keys[static_cast<size_t>(g)] > thresh) ++gt_cnt;
        }
        const int eq_need = keep_groups - gt_cnt;
        int eq_taken = 0;
        int out_pos = 0;
        for (int g = 0; g < n_groups; ++g) {
            const uint32_t k = keys[static_cast<size_t>(g)];
            if (k > thresh || (k == thresh && eq_taken < eq_need)) {
                if (k == thresh) ++eq_taken;
                for (int t = 0; t < S; ++t) {
                    const int idx = g * S + t;
                    km[idx] = 1u;
                    ki[out_pos++] = idx;
                }
            }
        }
    }
}

// Batched 2-State Lagrangian Viterbi Hysteresis Clause Segmentation for Context Folding 2.0.
// Finds variable-length clauses [start, start + len) with total tokens <= k_budget per head,
// penalizing openings (beta_open) and mid-word/alphanumeric interior cuts (cut_penalty[t]).
void fast_viterbi_clauses_batch(
    const float* scores,          // [H, B] normalized token importance scores
    const float* cut_penalty,     // [B] or nullptr (boundary cut penalty at token t)
    int H,
    int B,
    int k_budget,
    float beta_open,
    int max_clause_len,
    uint8_t* out_mask,            // [H, B] 1 if selected in a clause, 0 otherwise
    int32_t* out_run_starts,      // [H, B]
    int32_t* out_run_lens,        // [H, B]
    float* out_run_prios,         // [H, B]
    int32_t* out_n_runs           // [H]
) {
    if (H <= 0 || B <= 0) return;
    if (k_budget < 0) k_budget = 0;
    if (k_budget > B) k_budget = B;
    if (max_clause_len < 1) max_clause_len = B;

    std::vector<double> dp0(static_cast<size_t>(B));
    std::vector<double> dp1(static_cast<size_t>(B));
    std::vector<uint8_t> bt0(static_cast<size_t>(B));
    std::vector<uint8_t> bt1(static_cast<size_t>(B));
    std::vector<uint8_t> trial_mask(static_cast<size_t>(B));
    std::vector<float> seg_buf(static_cast<size_t>(B));

    for (int h = 0; h < H; ++h) {
        const float* sc = scores + static_cast<size_t>(h) * B;
        uint8_t* o_mask = out_mask + static_cast<size_t>(h) * B;
        int32_t* o_st = out_run_starts + static_cast<size_t>(h) * B;
        int32_t* o_ln = out_run_lens + static_cast<size_t>(h) * B;
        float* o_pr = out_run_prios + static_cast<size_t>(h) * B;

        std::memset(o_mask, 0, static_cast<size_t>(B));
        for (int i = 0; i < B; ++i) {
            o_st[i] = -1;
            o_ln[i] = 0;
            o_pr[i] = 0.0f;
        }
        out_n_runs[h] = 0;
        if (k_budget == 0) continue;

        float s_min = canonical_score(sc[0]);
        float s_max = s_min;
        for (int t = 1; t < B; ++t) {
            const float v = canonical_score(sc[t]);
            if (v < s_min) s_min = v;
            if (v > s_max) s_max = v;
        }
        if (!std::isfinite(s_min)) s_min = -10.0f;
        if (!std::isfinite(s_max)) s_max = 10.0f;

        auto solve_tau = [&](double tau) -> int {
            dp0[0] = 0.0;
            dp1[0] = static_cast<double>(canonical_score(sc[0])) - tau - static_cast<double>(beta_open);
            bt0[0] = 0u;
            bt1[0] = 0u;
            for (int t = 1; t < B; ++t) {
                const double cp = cut_penalty ? static_cast<double>(cut_penalty[t]) : 0.0;
                const double sv = static_cast<double>(canonical_score(sc[t])) - tau;
                const double c00 = dp0[static_cast<size_t>(t - 1)];
                const double c10 = dp1[static_cast<size_t>(t - 1)] - cp;
                if (c00 >= c10) {
                    dp0[static_cast<size_t>(t)] = c00;
                    bt0[static_cast<size_t>(t)] = 0u;
                } else {
                    dp0[static_cast<size_t>(t)] = c10;
                    bt0[static_cast<size_t>(t)] = 1u;
                }
                const double c01 = dp0[static_cast<size_t>(t - 1)] - static_cast<double>(beta_open) - cp + sv;
                const double c11 = dp1[static_cast<size_t>(t - 1)] + sv;
                if (c11 >= c01) {
                    dp1[static_cast<size_t>(t)] = c11;
                    bt1[static_cast<size_t>(t)] = 1u;
                } else {
                    dp1[static_cast<size_t>(t)] = c01;
                    bt1[static_cast<size_t>(t)] = 0u;
                }
            }
            uint8_t st = (dp1[static_cast<size_t>(B - 1)] > dp0[static_cast<size_t>(B - 1)]) ? 1u : 0u;
            int cnt = 0;
            for (int t = B - 1; t >= 0; --t) {
                trial_mask[static_cast<size_t>(t)] = st;
                cnt += static_cast<int>(st);
                st = (st == 1u) ? bt1[static_cast<size_t>(t)] : bt0[static_cast<size_t>(t)];
            }
            return cnt;
        };

        double lo = static_cast<double>(s_min) - static_cast<double>(beta_open) - 8.0;
        double hi = static_cast<double>(s_max) + 8.0;
        bool found_valid = false;
        for (int it = 0; it < 32; ++it) {
            const double mid = 0.5 * (lo + hi);
            const int cnt = solve_tau(mid);
            if (cnt <= k_budget) {
                std::memcpy(o_mask, trial_mask.data(), static_cast<size_t>(B));
                found_valid = true;
                hi = mid;
            } else {
                lo = mid;
            }
        }
        if (!found_valid) {
            // Fallback: pick top k_budget individual tokens if bisection stayed > k_budget on flat tie
            std::vector<int> ord(static_cast<size_t>(B));
            for (int t = 0; t < B; ++t) ord[static_cast<size_t>(t)] = t;
            std::sort(ord.begin(), ord.end(), [&](int a, int b) {
                const uint32_t ka = priority_key(sc[a]);
                const uint32_t kb = priority_key(sc[b]);
                if (ka != kb) return ka > kb;
                return a < b;
            });
            for (int r = 0; r < k_budget; ++r) o_mask[ord[static_cast<size_t>(r)]] = 1u;
        }

        // Extract contiguous runs, splitting oversized runs > max_clause_len at lowest cut_penalty point
        int n_runs = 0;
        int t = 0;
        while (t < B) {
            if (!o_mask[t]) {
                ++t;
                continue;
            }
            int s = t;
            while (t < B && o_mask[t]) ++t;
            int cur = s;
            while (cur < t) {
                int end = t;
                if (end - cur > max_clause_len) {
                    int target_end = cur + max_clause_len;
                    int best_cut = target_end;
                    if (cut_penalty) {
                        float best_cp = cut_penalty[target_end];
                        const int search_lo = std::max(cur + (max_clause_len / 2), target_end - 8);
                        const int search_hi = std::min(t - 1, target_end + 4);
                        for (int c = search_lo; c <= search_hi; ++c) {
                            if (cut_penalty[c] < best_cp) {
                                best_cp = cut_penalty[c];
                                best_cut = c;
                            }
                        }
                    }
                    end = best_cut;
                }
                const int len = end - cur;
                double sum = 0.0;
                for (int i = 0; i < len; ++i) {
                    const float v = canonical_score(sc[cur + i]);
                    seg_buf[static_cast<size_t>(i)] = v;
                    sum += static_cast<double>(v);
                }
                std::sort(seg_buf.begin(), seg_buf.begin() + len);
                const int p80_idx = std::min(len - 1, static_cast<int>(0.80 * static_cast<double>(len - 1) + 0.5));
                const float mean_v = static_cast<float>(sum / static_cast<double>(len));
                const float prio = 0.5f * mean_v + 0.5f * seg_buf[static_cast<size_t>(p80_idx)];
                o_st[n_runs] = cur;
                o_ln[n_runs] = len;
                o_pr[n_runs] = canonical_score(prio);
                ++n_runs;
                cur = end;
            }
        }
        out_n_runs[h] = n_runs;
    }
}

} // extern "C"
