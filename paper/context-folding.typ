// Context Folding Compresses KV Caches (Typst 0.15.1)
// Double-blind anonymous toggle: set to `true` for conference submission.
#let ANONYMOUS = false

#let pc = json("../data/phase_c_results.json")
#let ev = json("../data/locked_evidence.json")

#let paper_title = "Context Folding Compresses KV Caches"

// Editorial modern-arXiv palette (restrained navy/slate; scientific series colors live in Figs. 1-5)
#let ink = rgb("#17283C")
#let muted = rgb("#475569")
#let accent = rgb("#006595")
#let hairline = rgb("#C5D0DC")
#let soft_bg = rgb("#F6F9FB")
#let table_outer = 0.70pt + ink
#let table_header = 0.40pt + muted
#let table_group = 0.30pt + hairline
#let table_highlight = rgb("#EEF6FA")

#set document(
  title: paper_title,
  author: if ANONYMOUS { "Anonymous Authors" } else { "Jake Harris" },
)

#set page(
  paper: "us-letter",
  margin: (x: 1.00in, top: 0.78in, bottom: 0.82in),
  header-ascent: 11pt,
  header: context {
    if counter(page).get().first() > 1 {
      set text(font: "New Computer Modern", size: 8.0pt, fill: muted)
      block(
        width: 100%,
        inset: (bottom: 4pt),
        stroke: (bottom: 0.35pt + hairline),
      )[
        #smallcaps(text(tracking: 0.03em)[#paper_title]) #h(1fr) #counter(page).display("1")
      ]
    }
  },
)

#set text(
  font: "New Computer Modern",
  size: 9.6pt,
  fill: luma(18),
  lang: "en",
)

// Optical x-height match for inline code while staying >= 7.6pt everywhere
#show raw.where(block: false): set text(font: "DejaVu Sans Mono", size: 7.9pt, fill: luma(35))
#show heading: it => {
  show raw: set text(font: "DejaVu Sans Mono", size: 8.8pt, weight: "bold", fill: ink)
  it
}
#show table: it => {
  show raw: set text(font: "DejaVu Sans Mono", size: 7.6pt)
  it
}
#show math.equation: set text(font: "New Computer Modern Math")
#set math.equation(numbering: "(1)", supplement: [Eq.])
#show math.equation.where(block: true): set block(above: 0.58em, below: 0.58em)

#set par(
  justify: true,
  leading: 0.485em,
  spacing: 0.51em,
  first-line-indent: (amount: 1.15em, all: false),
)

#set list(
  indent: 0.45em,
  body-indent: 0.45em,
  spacing: 0.34em,
  marker: text(fill: accent)[#sym.bullet],
)

#set heading(numbering: "1.1")
#show heading.where(level: 1): it => {
  set text(size: 11.3pt, weight: "bold", fill: ink)
  block(above: 9.5pt, below: 5.5pt, breakable: false, sticky: true, it)
}
#show heading.where(level: 2): it => {
  set text(size: 10.0pt, weight: "bold", fill: ink)
  block(above: 7.4pt, below: 4.5pt, breakable: false, sticky: true, it)
}

#set figure(gap: 0.44em)
#show figure: set block(breakable: false, above: 0.52em, below: 0.52em)
#show figure.where(kind: table): set figure.caption(position: top)
#show figure.caption: it => {
  set text(size: 8.3pt, fill: luma(32))
  show raw: set text(font: "DejaVu Sans Mono", size: 7.6pt)
  set par(leading: 0.46em, justify: true, first-line-indent: 0pt)
  align(left)[
    #text(weight: "bold", fill: ink)[#it.supplement #context it.counter.display(it.numbering).] #it.body
  ]
}

#show bibliography: set text(size: 8.45pt)
#show bibliography: set par(leading: 0.57em, justify: false, first-line-indent: 0pt)
#show bibliography: set grid(row-gutter: 3.0pt)

// Exact zero-padded fixed-decimal formatters (prevents dropped trailing zeros in Table 2)
#let fmt_fixed(v, digits, signed: false) = {
  let scale = calc.pow(10, digits)
  let n = int(calc.round(calc.abs(v) * scale))
  let whole = str(calc.quo(n, scale))
  let frac_raw = str(calc.rem(n, scale))
  let pad = "0" * calc.max(0, digits - frac_raw.len())
  let sign = if v < -1e-9 { sym.minus } else if signed { "+" } else { "" }
  sign + whole + "." + pad + frac_raw
}
#let fmt_pp(v) = if v == none { "[PHASE_C]" } else { fmt_fixed(v, 2, signed: true) + " pp" }
#let fmt_ci(lo, hi) = if lo == none or hi == none { "[PHASE_C]" } else {
  "[" + fmt_fixed(lo, 2, signed: true) + ", " + fmt_fixed(hi, 2, signed: true) + "]"
}
#let fmt_p(v, digits: 4) = if v == none { "[PHASE_C]" } else {
  let thr = calc.pow(10, -digits)
  if v < thr { "<" + fmt_fixed(thr, digits) } else { fmt_fixed(v, digits) }
}

// Formal claim left-accent callout (Proposition 1, Theorem B.1)
#let claim_box(body) = block(
  width: 100%,
  breakable: false,
  above: 0.62em,
  below: 0.62em,
  fill: soft_bg,
  inset: (left: 8.0pt, right: 6.5pt, top: 4.5pt, bottom: 4.5pt),
  stroke: (left: 0.95pt + accent),
  {
    set par(first-line-indent: 0pt)
    body
  },
)

// Data-driven bold helper for Table 1 (bolds best compressed-budget entry per column; never bolds em-dash)
#let t1_cell(val, best) = if val != "—" and val == best { strong(val) } else { val }
#let t1_row(r, bests, is_full: false) = {
  let wrap = s => if is_full { text(fill: luma(75), style: "italic")[#s] } else { s }
  (
    wrap(r.method),
    wrap(if is_full { r.needle } else { t1_cell(r.needle, bests.at(0)) }),
    wrap(if is_full { r.overflow } else { t1_cell(r.overflow, bests.at(1)) }),
    wrap(if is_full { r.fwe } else { t1_cell(r.fwe, bests.at(2)) }),
    wrap(if is_full { r.qa_cont } else { t1_cell(r.qa_cont, bests.at(3)) }),
    wrap(if is_full { r.m4c } else { t1_cell(r.m4c, bests.at(4)) }),
    wrap(if is_full { r.ppl } else { t1_cell(r.ppl, bests.at(5)) }),
    wrap(if is_full { r.at("ruler6", default: "—") } else { t1_cell(r.at("ruler6", default: "—"), bests.at(6)) }),
  )
}

// Bind locked H1-H6 handles for JSON-driven abstract citations
#let h1 = pc.hypotheses.at(0)
#let h2 = pc.hypotheses.at(1)
#let h3 = pc.hypotheses.at(2)
#let h4 = pc.hypotheses.at(3)
#let h5 = pc.hypotheses.at(4)
#let h6 = pc.hypotheses.at(5)

// ===== Title Block & Masthead (Standard NeurIPS / arXiv Preprint) =====
#line(length: 100%, stroke: 1.2pt + luma(35))
#v(8pt)
#align(center)[
  #set par(justify: false, spacing: 0pt, first-line-indent: 0pt)
  #text(size: 17.0pt, weight: "bold", fill: luma(15), hyphenate: false)[#paper_title]
]
#v(8pt)
#line(length: 100%, stroke: 0.45pt + luma(35))
#v(8pt)
#align(center)[
  #set par(justify: false, spacing: 0pt, first-line-indent: 0pt)
  #text(size: 10.6pt, weight: "bold", fill: luma(18))[
    #if ANONYMOUS [Anonymous Authors] else [Jake Harris]
  ]
  #v(3pt)
  #text(size: 9.0pt, fill: muted)[
    #if ANONYMOUS [
      Double-Blind Submission
    ] else [
      JJH Digital
    ]
  ]
]

#v(10pt)

// ===== Abstract =====
#align(center)[#text(size: 10.0pt, weight: "bold", fill: luma(18))[Abstract]]
#v(4pt)
#pad(x: 0.18in)[
  #set text(size: 9.0pt, fill: luma(22))
  #set par(leading: 0.52em, spacing: 5.5pt, justify: true, first-line-indent: 0pt)
  #assert.eq(pc.phase_promotion_gate.decision, "KEEP_COUNT_REALLOC")
  *Context Folding* compresses GPU-resident key-value (KV) caches by *6.7#sym.times;--8.0#sym.times;* before the first question arrives, with frozen weights and every active persistent buffer counted under one per-session byte cap. Rather than averaging rotary keys, each group of similar tokens keeps one real token and an integer count, weighted by one document-calibrated scalar per KV head. This scalar captures 88.8% of a four-band phase model’s trace output-L2 gain at roughly half the runtime while freeing metadata bytes for \~7% more representatives, and zero-byte reciprocal-pair protection cuts Layer~0 output error by 26.35% in trajectory audits.

  Testing the query-blind memory-quality Pareto frontier at fixed byte caps, folding never trailed in five baseline point estimates and won two decisively. On sequestered benchmarks in a minimal Python reference harness (64 items per task), folding on Qwen2.5-3B at 16K beat four-bit eviction (H2O-Q4) by #box[#fmt_pp(h5.diff_pp)] on M4C without replay on either side and beat replay-free KeyDiff by #box[#fmt_pp(h6.diff_pp)] on RULER-6 with bounded verbatim replay from a 3 B/token log (Holm-adjusted #box[$p = 0.00006$] each). Without retuning, it kept 96.8% of Full-KV M4C on full-MHA SmolLM2-1.7B at 4K. Folded snapshots restored in #box[18--26 ms], matched fresh compressed outputs bit for bit in 32/32 tests, and cut amortized time to first token 1.98#sym.times;--2.46#sym.times; over fresh compressed prefill at eight questions.

  In a separate C++/CUDA multi-head latent attention (MLA) engine on four nodes, a related folded representation raised the 16-session cap 6.4#sym.times; (262,144 vs. 40,960 tokens), boosted four-way decode-window throughput 20--39%, and passed 30/30 short-suite retrieval checks. Our error bound scales with post-quantization value and mass errors rather than ratio directly, so redundant contexts can fold tighter when survivors track cluster means and masses. Theory and both systems outline a retraining-free path to 6#sym.times;--8#sym.times; more context per KV byte.
]
#v(7pt)
// ===== 1. Introduction =====
= Introduction
Which name appears most often in a collection of letters? Who signed the first one? The first answer depends on repetitions scattered throughout the collection. The second may turn on a single line. A server that prepares the letters once for many readers must decide what to keep before it sees either question. Letting the compressor see the question can reverse method rankings at the same budget @luo2026visibility @li2025scbench. We withhold it until document prefill ends and charge every active persistent buffer to one per-session byte cap.

How should we spend those bytes? Eviction @zhang2023h2o @xiao2024streamingllm @li2024snapkv @park2025keydiff can lose both a signature and the evidence that a name recurs. Four-bit storage (H2O-Q4) fits more tokens @zhang2024moretokens but leaves no count of those evicted. Two-bit quantization @liu2024kivi saves even more space, but accuracy costs depend on the layer: in our three-bit MSE-only TurboQuant test @zandieh2025turboquant, keeping Layer~0 in BF16 improved retrieval (Appendix D). Averaging rotary-encoded keys @wang2024kvmerger @wan2025d2o can distort their phases.

*Context Folding* lets repetitions influence attention long after the individual vectors leave the cache. A displaced token transfers its count to a similar token that stays. The survivor keeps its own key and value, stored in BF16 in Layer~0 and four bits in later layers. For details like the signature, we can also reserve three bytes per token to record the original token IDs. Once the question arrives, the model can reread short passages from that log. Here folding refers to cache compression, distinct from branching an agent’s trajectory @sun2026contextfolding.

*How much is a repetition worth?* For $n$ equal logits, adding $log n$ to the exact common logit gives the group’s log-mass. Real keys disagree. We fit one scalar per KV head on the document and freeze it before the first question. A better estimate of attention mass need not improve the output. Values matter too, and the two errors can cancel (@eq-decomp). On a fixed four-document trace, calibration raised unweighted mean absolute log-mass error yet recovered 88.8% of a four-band phase model’s output-L2 improvement over plain $log n$. The count model stores no phase metadata, so the same budget holds about 7% more representatives in the four-bit layers.

*Which tokens should stay?* Two nearly identical tokens each look expendable as long as the other survives. A compressor that ranks them simultaneously can discard both. On four validation documents, prioritizing one member of each reciprocal nearest-neighbor pair cut relative output L2 error in Layer~0 by 26.35% with no extra retained bytes. We make three contributions.
#v(2.5pt)
- *A folded cache built on an exact error decomposition* (Section 3). Squared output error splits exactly into value, mass, and cross terms (@eq-decomp), which shows why mass accuracy alone is the wrong target and motivates one calibrated scalar per head plus three same-cap extensions. Proposition 1 characterizes when replay can admit re-encoded tokens into a full store while conserving total multiplicity (@eq-replay).
- *Sequestered benchmarks at 6.7#sym.times;--8.0#sym.times; compression* (Sections 4--5.2). On Qwen2.5-3B at 16K, folding led H2O-Q4 by #box[#fmt_pp(h5.diff_pp)] on M4C without replay (H5) and led replay-free KeyDiff by #box[#fmt_pp(h6.diff_pp)] on RULER-6 with bounded replay (H6; #box[$p_"holm" = 0.00006$] each). Without per-model retuning, it retained 96.8% of Full-KV M4C on full-MHA SmolLM2-1.7B at 4K, and our Qwen 16K gate kept the faster count model as default (H4; equal-replay comparisons H1--H3 appear in Section 5.1).
- *Evidence for a retraining-free path to 6#sym.times;--8#sym.times; KV compression in serving engines* (Sections #box[5.3--5.4]). In the Python reference harness, folded snapshots restored in #box[18--26 ms], matched fresh compressed execution bit for bit in 32/32 tests, and cut amortized time to first token 1.98#sym.times;--2.46#sym.times; across eight questions per document. In a separate C++/CUDA multi-head latent attention (MLA) engine on four DGX Sparks, a related folded representation raised the 16-session cap 6.4#sym.times; (262,144 vs. 40,960 tokens), lifted four-way decode-window throughput #box[20--39%], and passed 30/30 short-suite retrieval checks (with trade-offs).

// ===== 2. Related Work & Query-Blind Protocol =====
= Related Work and Query-Blind Protocol

*Merging and multiplicity.* Token Merging @bolya2023tome introduced proportional attention, a $log n$ bias that lets one merged token stand for $n$. In KV caches, D2O @wan2025d2o recalls evicted tokens into similar survivors, KVMerger @wang2024kvmerger merges with Gaussian kernels, GRKV @peng2026grkv fits merges by ridge regression, MomentKV @li2026momentkv corrects evicted attention output from moments, and RefineKV @lian2026refinekv expands clusters under an attention-error bound. Others carry the cache across chunks @nadali2026kvfold, fold biases into keys @kanwat2026foldingbiases, share a quantized pool across agents @patel2026polykv, or model frequency and cumulant structure @zhou2025elitekv @cordoba2026freqdepthkv @tian2026cobs @ye2026rope. Three systems sit closest (Appendix D, @tab-relwork). *KeepKV* @tian2025keepkv tracks integer counts for proportional attention but reloads from a complete external KV cache. *SelKV* @bouyahiaoui2026selkv blends evicted values through soft cosine gates and adds a prefill attention-ratio bias, without raw-token replay or four-bit orthogonal packing. *Attention Matching* @zweiger2026attentionmatching keeps original keys and fits biases and values to reference queries in multi-pass closed-form steps. We build on multiplicity compensation and add a single per-session byte budget combining document-calibrated counts, real-token BF16/Q4 representatives, Layer 0 pair and value protection, and transactional raw-ID replay.

*Query-blind eviction and visibility audits.* StreamingLLM @xiao2024streamingllm, H2O @zhang2023h2o, SnapKV @li2024snapkv, PyramidKV @cai2024pyramidkv, Ada-KV @feng2025adakv, and DuoAttention @xiao2025duoattention select tokens by position, attention, or static head roles, while KeyDiff @park2025keydiff evicts by anchor cosine similarity with no query. Block-retrieval systems @tang2024quest @xiao2024infllm @liu2024retrievalattention keep full or offloaded caches, and query-agnostic pruners score by reconstructing the context @kim2025kvzip or only its first chunk @lin2026echopress. Matched-ratio visibility audits @luo2026visibility @li2025scbench showed how much a hidden query matters. We extend their accounting: every active per-session buffer sits inside one byte ledger, with shared router tables and transient scratch reported separately.

*Quantization.* KIVI @liu2024kivi quantizes to two bits; QuIP\# @tseng2024quipsharp, TurboQuant @zandieh2025turboquant, RotateKV @su2025rotatekv, Kitty @xia2025kitty, and XQuant @yang2025xquant rotate, adapt precision, or compress across layers. Token-versus-bit trade-offs @zhang2024moretokens motivate H2O-Q4, and KV rematerialization @tomar2025xquant stores quantized hidden states rather than a 3 B/token raw-ID log. SealKV @yang2026sealkv combines sealed-block trellis-coded quantization, per-channel offset subtraction, and fused dequantization-attention kernels to shrink KV memory 6.6#sym.times; at two bits without calibration; storing every token still costs space linear in sequence length, so this per-token saving could combine with folding’s reduction in token count.

// ===== 3. Method =====
= Context Folding

Context Folding lets one real token stand for many: each group of similar tokens keeps one member, with its own key and value, plus a count of the tokens it represents. The rest of this section makes that sentence exact.

Folding divides a fixed byte budget across three per-layer regions (@fig-arch): initial attention sinks ($n_"sink" = 48$), an uncompressed local window ($W = 128$ at 4K; $W = 256$ at 16K), and a unified slot store of capacity $M_"slot"^(ell)$ holding older context in folded form. We solve $M_"slot"^(ell)$ analytically so all active persistent buffers fit inside $B_"target"$ (Appendix E): sinks, window, Layer 0 BF16 slots (1,024 B KV/slot at $d_h = 128, n_"kv" = 2$), four-bit rotated slots in Layers 1 to $L - 1$ (264 B KV/slot), slot metadata, fixed per-layer statistics, and the shared 24-bit token log.

== The Folded Store: Real-Token Representatives with Counts

Folding runs when tokens leave the window and candidates exceed $M_"slot"^(ell)$. Each candidate forms a post-RoPE feature vector $U_i$ from query-weighted coherent keys, incoherent radial amplitudes, and normalized values, with FP64 removal price $"price"_i = (rho_i + mu_rho) n_i min_(j != i) norm(U_i - U_j)_2^2$ (utility $rho_i$ and schedule in Appendix C). Displaced lowest-price candidates map to their nearest survivors $j^*$, which absorb their integer counts: $n_(j^*) <- n_(j^*) + sum_d n_d$. Survivors are never averaged: every stored key and value comes from one actual token.

In Layers 1 to $L - 1$, layer-seeded orthonormal transforms $R_K (x) = (x dot.o r_(ell,K)) W_H$ and $R_V (v) = (v dot.o r_(ell,V)) W_H$ (normalized Sylvester Hadamard $W_H$, Rademacher signs, power-of-two $d_h$) preserve inner products and value linearity before BF16/Q4 rounding. We pack rotated keys and values with 16-level Gaussian Lloyd-Max centroids @max1960quantizing @lloyd1982least and FP16 RMS scales (3.88#sym.times; raw reduction at $d_h = 128$; 1.43% outer-bin saturation). Sinks, slots, and window share one rotated basis, so readout is one rotated GEMM and one inverse $R_V^(-1)$. Layer 0 stays BF16 because its Qwen2.5 keys carry large projection-bias outliers ($norm(k)_2$ p99 = 196.7 vs. 29.9 in Layers 1--35).

#figure(
  placement: top,
  image("figs/fig1_architecture.svg", width: 100%),
  caption: [
    *Context Folding lifecycle, byte ledger, and replay planning.* *(a)* Compression and the $beta_h$ freeze precede any query; replay runs at query time; the dashed loop is optional prefix reuse. *(b)* Byte-scaled Qwen2.5-3B 4K ledger at the 15% cap (`22,634,496 B`). CF-Count-Realloc (24 B meta) reinvests phase bytes in 7.1% more standard-layer leaders (1,547 vs. 1,445). CF-Witness+Val trades 8 Layer 0 slots (425 #sym.arrow.r 417) for 231 Layer 0 residuals at 18 B/head and ends 68 B below Realloc. *(c)* All-split stress case (@eq-replay): with $M_0 = 416$ slots, the planner accepts $S_"acc" = 208$ of $S_"req" = 256$ splits and rejects 48 before any edit.
  ],
) <fig-arch>

== Reading a Folded Slot: Exact Output Error and Count-Only Readout

How much attention should a representative receive, and how much does it matter when the estimate is off? Fix a held-out query $q$ before replay and partition the attended set into clusters $brace.l C_i brace.r$, with sinks and local-window tokens as singletons. With exact logits $z_j = chevron.l q / sqrt(d_h), k_j chevron.r$, cluster $i$ has log-mass $L_i = log sum_(j in C_i) e^(z_j)$ and conditional mean $macron(v)_i = sum_(j in C_i) e^(z_j - L_i) v_j$, so full attention returns $o = sum_i P_i macron(v)_i$ with cluster probabilities $P = "softmax"(L)$.

The folded cache returns $hat(o) = sum_i Q_i hat(v)_i$ from stored values $hat(v)_i$ and $Q = "softmax"(hat(L))$, where $hat(L)_i = hat(z)_i + b_i$ biases a reconstructed leader logit. Replacing only the values gives the value error $A = sum_i P_i (macron(v)_i - hat(v)_i)$; then replacing $P$ with $Q$ adds the mass error $B = sum_i (P_i - Q_i) hat(v)_i$. Because $o - hat(o) = A + B$, absolute squared error decomposes exactly, with a triangle/total-variation bound (proof in Appendix B; Section 5.2 normalizes by $norm(o)_2$):
$
  norm(o - hat(o))_2^2 = underbrace(norm(A)_2^2, E_V^2) + underbrace(norm(B)_2^2, E_M^2) + underbrace(2 A^top B, E_X),
  quad
  norm(o - hat(o))_2 <= sum_i P_i norm(macron(v)_i - hat(v)_i)_2 + "diam"(brace.l hat(v)_i brace.r) thin "TV"(P, Q).
$ <eq-decomp>
@eq-decomp yields three design lessons: a uniform shift in $hat(L)_i - L_i$ leaves $Q$ unchanged; exact mass ($P = Q$) still leaves error $A$ when stored values miss the conditional means; and lower unweighted mass error need not lower $norm(o - hat(o))_2$ when $E_V$ or negative cross-cancellation $E_X$ dominates. Mass accuracy alone is therefore the wrong target.

*Count-only readout.* Plain $log n_i$ treats each member as a copy of its leader. The exact increment is $L_i - hat(z)_i = Delta_i^* + (z_i - hat(z)_i)$, where $Delta_i^* = log sum_(j in C_i) exp(z_j - z_i) >= 0$ satisfies $|Delta_i^* - log n_i| <= max_(j in C_i) |z_j - z_i|$ and quantization can make $(z_i - hat(z)_i)$ negative. Because count supplies the leading term, count-only readout sets $b_i = Delta_i$, weighting the leader by 1 and each of its other $m_i = n_i - 1$ members by $e^(beta_h)$ via one scalar $beta_h in [-1.5, 1.0]$ per KV head. Singletons keep $Delta_i = 0$, and $beta_h = 0$ recovers $Delta_i = log n_i$:
$
  Delta_i = "softplus"(log(n_i - 1) + beta_h),
  wide
  L_"pred" (q; beta_h) = log(sum_(s in cal(S)_"clean") e^(hat(z)_s) + e^(beta_h) sum_(s in cal(S)_"clean") m_s e^(hat(z)_s)).
$ <eq-count>
Calibration needs no question. During prefill, each head collects newly formed clean clusters $cal(S)_"clean"$ (singleton leaders absorbing only singletons). When $|cal(S)_"clean"| >= 8$, four damped 1D Gauss-Newton steps fit $L_"pred" (q; beta_h)$ to the pooled multiset log-sum-exp target over the chunk’s last $min(32, q_"len")$ document queries (damping, clamping, and EMA weights in Appendix C); otherwise the update is skipped. At document end, $beta_h$ freezes.

*Metadata reallocation (CF-Count-Realloc).* @eq-count needs no per-slot phase summaries, so the default drops `slot_r2_band` and `slot_pos_spread`. On Qwen2.5-3B this cuts metadata from 44 to 24 B/slot across 2 KV heads and fixed stats from 1,560 to 1,040 B/layer, buying \~7% more standard-layer representatives (1,547 vs. 1,445 at 4K; 6,181 vs. 5,778 at 16K). Section 5.1 compares it with fixed-layout CF-Count (44 B meta).

== Same-Cap Extensions: Where Should the Next Byte Go?

Count-only readout leaves two error mechanisms in place (Audit A, Section 5.2): simultaneous top-$k$ eviction can delete _both_ members of a near-duplicate pair, and leader values alone leave a large Layer 0 value term $E_V = norm(A)_2$. Three same-cap extensions test pair protection, value residuals, and a finer mass model:
$
  hat(v)_i (q) = v_i + bold(1)[Q_i < 0.05] thin r_i,
  wide
  Delta_i^"phase" = "softplus"(psi_"eff" (psi_k, m_i) + log m_i + beta_h - g_i chevron.l tilde(q)_"inc", hat(k)_i chevron.r).
$ <eq-ext>
#v(2pt)
- *CF-Witness* (0 B extra retained storage) protects near-duplicates. At Layer 0 it reuses the `nn_idx` nearest-neighbor index from pricing. Before top-$k$ victim selection (Appendix C), it keeps pins first, then the heavier member of each reciprocal nearest-neighbor pair by $(rho_i + mu_rho) n_i$ as capacity allows. In Audit A, CF-Witness preserved at least one member of every such pair (0 reciprocal pair deletions).
- *CF-Witness+Val* (18 B/head Layer 0 residual bank) adds value detail to CF-Witness. Layer 0 stores $J$ residuals $r_i$ of absorbed-minus-leader values as 1-bit signs in a randomized Hadamard basis plus an FP16 scale (16 B + 2 B = 18 B/head, 36 B/entry on Qwen2.5-3B). At 4K, trimming 8 Layer 0 slots (425 #sym.arrow.r 417) frees 8,384 B for $J = 231$ entries (8,316 B, 68 B below Realloc); 16K uses $J = 926$ (Appendix E). At readout (@eq-ext, left), $bold(1)[Q_i < 0.05]$ applies $r_i$ only to diffuse clusters and keeps leader values on sharp peaks.
- *CF-Phase* (optional four-band phase readout, 44 B meta/slot on Qwen2.5-3B) models mass more finely. It retains four-band absorbed key energies $r_(i,b)^2$ and positional radii $s_i$ and builds its bias (@eq-ext, right) from a participation-ratio circular-Bessel cumulant $Psi_"raw"$, a decoherence gate $g_i$, a capped proxy $psi_k$, and a Fenton-Wilkinson surrogate $psi_"eff" (psi_k, m_i)$, with a 2D-GN fit on $(kappa_h, beta_h)$; singletons ($m_i = 0$) keep $Delta_i^"phase" = 0$. Appendix B.2--B.3 defines each term and proves the global bound $0 <= Psi_"ind" - Psi_"raw" <= (S_6 - S_4^2 slash S_2) slash 576$ via @dlmf2025nist. It becomes the default _only_ if it clears the five-condition H4 gate (Section 4).

== Transactional Bounded Replay

Folding is lossy, so we keep a way back. A model-wide 24-bit unsigned token ring log (3 B/tok + 16 B: 12,304 B at 4K; 49,168 B at 16K) records the document. When a question arrives, the Complete-Support Router (CSR; Appendix C) matches canonicalized query n-grams in $[n_"sink", "local"_"start")$ and selects spans up to a target cap $R_"max"$ (256 at 4K; 384 at 16K). Replay re-encodes each selected span with a 64-token causal left warm-up attending _only_ to initial sinks, warm-up, and target span at original absolute RoPE positions.

The re-encoded tokens must enter a full store while conserving total count. Per layer and head, a resident singleton ($n = 1$) is pinned; a hit on $n > 1$ _splits_ a unit into a victim slot and protects its source; and an absent token _inserts_ into one, debiting a non-victim $n >= 2$ donor. Let $M$ be occupied slots, $P$ pins after staging singletons, $A$ and $S$ accepted insertions and splits, $U$ distinct unpinned split sources, and $K = A + S$ victims.

#claim_box[
  *Proposition 1 (Replay Feasibility and Donor Surplus).* Assume integer counts $n_i >= 1$, deduplicated requests, valid split reservations, and finite eligible distances. Victim selection is feasible if and only if
  $
    K <= M - P - U,
    wide
    K <= M - 1.
  $ <eq-replay>
  Under these conditions, folding all $K$ victims into $M - K$ non-victim survivors preserves $N = sum_i n_i >= M$ and automatically yields removable donor surplus $N - (M - K) = N - M + K >= K$.
]

*Proof sketch (full proof in Appendix B.4).* Every accepted insertion or split requires one unprotected victim while at least one survivor must remain to absorb folded victim mass, yielding @eq-replay. Reserving $S$ units for protected $n >= 2$ split sources leaves at least $K - S = A$ removable units across non-victim $n >= 2$ survivors.

The planner enforces @eq-replay before touching state: it truncates lowest-priority spans until it holds (stress case in @fig-arch, Panel c), uses an FP64 donor shortlist with exhaustive non-victim $n >= 2$ fallback, rolls back staged pins on per-head abort, and asserts $sum_i n_i = N_"folded"$ and $n_i >= 1$ post-commit. Without full token lineage (only a modulo-65,536 `int16` position tag), the guarantee is _checked conservation of per-head integer multiplicity under approximate cross-cluster redistribution_, verified across 49,206 exhaustive unit cases and 876,918 swaps in three count-only Audit C arms (1.45M across all five, Appendix A) with 0 aborts and 2,366 exhaustive fallbacks.

*From first token to answer.* A document streams through the model once. As its tokens leave the local window, each layer folds the ones it can best spare into their nearest neighbors, which keep their own keys and values and absorb the displaced counts. Each head meanwhile learns, from the document alone, what a count is worth, and fixes that number when the last token lands. Only then does a question arrive. A router finds its words in a three-byte-per-token log, the model rereads those few spans, and a planner lets them back in only if every count still balances. One byte cap holds every active persistent buffer, and not a single weight changes.

// ===== 4. Confirmatory Experimental Design & Statistical Protocol =====
= Confirmatory Design and Statistical Protocol

Development splits shaped the design (Appendix A), so every headline quality claim rests on a sequestered split, `confirm_v08` (seed 20261212, 0 prior compressed-model evaluations; digests in Appendix G).

*Reference harness.* All Qwen and SmolLM2 results come from one unoptimized Python harness, built only to compare methods on identical items under one retained-byte ledger; it is not a serving engine.

*Models, byte caps, and evaluated tier.* Context lengths stay within native limits: Qwen2.5-3B-Instruct @qwen2024qwen25 (32,768 max positions) runs at 4K (15% cap) and 16K (12.5% cap), while full-MHA SmolLM2-1.7B-Instruct @allal2025smollm2 (8,192 native limit) runs at 4K (15% cap). The split has a dedicated source registry with 0 title overlap and 0 24-word shingle overlap against all prior splits (composition and solvability pilot in Appendix G). The frozen manifest specifies a default of 128 items per task and contains verified item sets at both 64 and 128; we evaluated the 64-item tier throughout and report inference exclusively for that tier. Every compressed arm passes the same retained-session byte invariant (`live == unique == expected <= ledger <= target`), with shared process-level CSR tables (0.868 MiB on Qwen2.5-3B), optional snapshots, and transient scratch reported separately.

*Tasks and metrics.* Our primary composite weights four generative tasks equally:
$"M4C" = 1/4 ("Needle"_"EM" + "Overflow"_"EM" + "FWE"_"F1" + "QA"_"containment")$,
combining single-needle retrieval (Needle), multi-key majority plus individual-fact retrieval (Overflow), frequent-word aggregation (FWE), and multi-document QA. Six-task adapted RULER (RULER-6, the unweighted mean of single-key NIAH, multi-key NIAH, variable tracking, common-word extraction, frequent-word extraction, and RULER QA @hsieh2024ruler) is the primary endpoint for H6 and secondary elsewhere, with leave-one-task-out sensitivities and paired document-level NLL (causal, zero replay).

*One guiding hypothesis, six prespecified tests.* Eviction keeps a token or loses it outright; folding lets a displaced token leave its count behind. Our guiding hypothesis is that folding therefore advances the query-blind memory-quality Pareto frontier: higher quality under the same byte cap. At one cap per cell, our hash-frozen family (@tab-holm) comprises five baseline comparisons and one promotion gate (H4):
- *H1 / H2 / H3* (M4C, equal replay allowances): CF-Count-Realloc vs. H2O-Q4+Replay on Qwen 16K (12.5%), Qwen 4K (15%), and SmolLM2 4K (15%). These ask whether folding leads when both replay.
- *H4* (M4C, Qwen 16K): CF-Phase vs. CF-Count-Realloc. CF-Phase replaces CF-Count-Realloc _only_ if all five fail-closed checks hold: $p_"holm" < 0.05$, $Delta"M4C" >= +2.0$ pp, $Delta"QA"_"cont" >= -2.0$ pp, paired $Delta"NLL" <= +0.05$ nats, and matched-GPU summed `wall_sec` ratio $<= 2.0$#sym.times; (missing NLL or latency fails closed).
- *H5* (M4C, Qwen 16K, no replay): CF-Count-Realloc (no replay) vs. H2O-Q4 (no replay), isolating what the representation itself retains. Disabling replay also removes the 3 B/tok log and rebudgets its bytes into extra slots (Appendix E), so H1 and H5 are separate system comparisons, not a pure replay-toggle ablation.
- *H6* (RULER-6, Qwen 16K, 12.5%): CF-Count-Realloc (with replay) vs. replay-free KeyDiff, the prespecified strongest eligible contemporary comparator from development screens (TurboQuant and Attention Matching appear in development and sensitivity audits only).

*Statistical procedure.* We report pointwise 95% paired stratified bootstrap intervals (100,000 resamples, seed 20261212) and two-sided paired Monte Carlo sign-flip $p$-values (100,000 draws) on exact item-fingerprint pairs, applying Holm-Bonferroni step-down across H1--H6 at familywise $alpha = 0.05$ (binary subtask checks use exact two-sided McNemar tests). CF-Witness and CF-Witness+Val run on identical items as descriptive, unadjusted secondary contrasts outside the prespecified hypothesis family, with zero winner substitution.

// ===== 5. Results =====
= Results

== Confirmatory Quality on Sequestered Benchmarks

On the sequestered `confirm_v08` split, folding never trailed in point estimate across all five prespecified baseline comparisons and won H5 and H6 by wide Holm-confirmed margins (@fig-forest, @tab-confirm, @tab-holm; $N = 64$/task; Qwen on NVIDIA GB10 with solo matched H4 timing, SmolLM2 on RTX 3060).

*Confirmed wins (H5, H6).* Without replay on either arm, folding preserves far more than four-bit eviction at the same byte cap. On Qwen 16K, replay-free CF-Count-Realloc exceeds H2O-Q4 by #box[#fmt_pp(h5.diff_pp)] M4C ([+12.10, +23.66], $p_"holm" = 0.00006$; H5), led by Needle (0.016 #sym.arrow.r 0.359) and FWE (0.645 #sym.arrow.r 0.844). With replay enabled, it exceeds replay-free KeyDiff by #box[#fmt_pp(h6.diff_pp)] RULER-6 ([+9.75, +16.75], $p_"holm" = 0.00006$; H6). Because KeyDiff does not replay, H6 credits representation and replay together; against H2O-Q4+Replay, RULER-6 is 0.503 vs. 0.490 (#box[+1.3 pp], descriptive and outside H1--H6, with different replay spans on 323/384 pairs).

*Equal replay (H1--H3).* With both methods replaying under equal allowances (selected positions differ on 5/256 H1, 2/256 H2, and 6/256 H3 pairs), CF-Count-Realloc leads H2O-Q4+Replay by #box[#fmt_pp(h1.diff_pp)] at Qwen 16K ([+0.86, +11.35], $p_"raw" = 0.0276$) and #box[#fmt_pp(h2.diff_pp)] at Qwen 4K ([+0.57, +9.73], $p_"raw" = 0.0360$). Neither margin survives Holm correction ($p_"holm" = 0.1102$), and both are FWE-driven (leave-FWE-out #box[+1.56 pp] at 16K, #box[#sym.minus;1.56 pp] at 4K; Overflow favors H2O-Q4+Replay). Read with H5: replay rescues local facts; counts keep document-wide frequencies it cannot reread (FWE 0.795 vs. 0.598; 0.777 vs. 0.523). On SmolLM2 4K (H3), both round to 0.572 M4C: #box[#fmt_pp(h3.diff_pp)] ([#sym.minus;5.08, +5.14], $p_"holm" = 0.9892$), with no SmolLM2 RULER-6 cell. Zero-replay PPL favors CF-Count-Realloc on SmolLM2 (7.77 vs. 7.99) and H2O-Q4 on Qwen 16K (7.92--7.93 vs. 7.97--7.99 across CF arms).

*How close to Full KV?* At 6.7#sym.times;--8.0#sym.times; compression, replay-enabled CF-Count-Realloc keeps 81.5%, 88.2%, and 96.8% of Full-KV M4C (Qwen 16K, Qwen 4K, SmolLM2 4K), with zero-replay perplexity within 2% of Full KV in every cell. At 4K it ties Full KV on QA in both models and on Needle for Qwen. On Qwen 16K Needle it scores 0.969 vs. 0.922 (62 vs. 59 of 64, exact McNemar $p = 0.25$; SmolLM2 4K: 0.969 vs. 1.000), a descriptive observation motivating larger targeted-replay tests.

*The H4 gate keeps the simpler model.* CF-Phase reaches 0.728 M4C (#box[#fmt_pp(h4.diff_pp)] over CF-Count-Realloc, [#sym.minus;0.03, +8.18], $p_"raw" = 0.0576$), clearing effect-size, QA (#box[+6.25 pp]), and NLL (+0.0028 nats) checks while failing _both_ Holm superiority ($p_"holm" = 0.1153$) and latency (2.02#sym.times; summed `wall_sec` over 256 solo GB10 pairs vs. 2.0#sym.times;; median generation TTFT 86.39 vs. 41.99 s = 2.06#sym.times;), returning `KEEP_COUNT_REALLOC`. In the same cell, fixed-layout CF-Count (44 B meta) scores 0.700 M4C vs. Realloc’s 0.687, so reallocation alone does not prove a gain.

#figure(
  placement: top,
  image("figs/fig2_confirmatory_forest.svg", width: 100%),
  caption: [
    *Confirmatory paired forest plot on untouched `confirm_v08`* (100,000 stratified paired bootstrap resamples, seed 20261212). Filled circles mark Holm-confirmed hypotheses (H5, H6); hollow circles mark primary contrasts that do not clear Holm correction (H1--H4); hollow squares with dashed whiskers mark descriptive, unadjusted secondary contrasts outside the prespecified family. CF-CR is CF-Count-Realloc, +R is with replay, and NR is no replay. Positive values favor the first-listed arm.
  ],
) <fig-forest>

#figure(
  placement: top,
  kind: table,
  caption: [
    *Confirmatory benchmark scores on `confirm_v08`* ($N = 64$/task) across Qwen2.5-3B (16K at 12.5% cap; 4K at 15% cap) and SmolLM2-1.7B (4K at 15% cap; 8 additional 4K rows omitted, including SmolLM2 CF-Witness+Val at 7.76 PPL). M4C is primary; R6 is the 6-task adapted RULER macro; PPL is $exp("mean NLL")$ (causal, zero replay). Full KV rows are uncapped references; bold marks the best shown compressed-budget entry per column in each block; shading marks the default.
  ],
)[
  #set text(size: 7.6pt)
  #set par(justify: false)
  #let b16 = ("0.969", "0.594", "0.846", "0.578", "0.728", "7.92", "0.531")
  #let b4q = ("0.953", "0.672", "0.777", "0.797", "0.788", "7.37", "—")
  #let b4s = ("0.969", "0.516", "0.336", "0.578", "0.572", "7.77", "—")
  #let q16 = pc.table1_cells.qwen_16k
  #let q4 = pc.table1_cells.qwen_4k
  #let s4 = pc.table1_cells.smollm2_4k
  #table(
    columns: (1.58fr, auto, auto, auto, auto, auto, auto, auto),
    inset: (x: 3.4pt, y: 1.75pt),
    align: (left, right, right, right, right, right, right, right),
    stroke: none,
    fill: (x, y) => if y in (8, 15, 20) { table_highlight } else { none },
    table.hline(stroke: table_outer),
    table.header([*Cell / Method*], [*Needle* #sym.arrow.t], [*Ovf.* #sym.arrow.t], [*FWE* #sym.arrow.t], [*QA-C* #sym.arrow.t], [*M4C* #sym.arrow.t], [*PPL* #sym.arrow.b], [*R6* #sym.arrow.t]),
    table.hline(stroke: table_header),
    table.cell(colspan: 8, align: left, inset: (x: 3.4pt, top: 3.2pt, bottom: 1.8pt))[#text(fill: ink, style: "italic")[Qwen2.5-3B-Instruct · 16K (12.5% cap = 75.50 MB, `confirm_v08`)]],
    ..q16.enumerate().map(((i, r)) => t1_row(r, b16, is_full: i == 0)).flatten(),
    table.hline(stroke: table_group),
    table.cell(colspan: 8, align: left, inset: (x: 3.4pt, top: 3.2pt, bottom: 1.8pt))[#text(fill: ink, style: "italic")[Qwen2.5-3B-Instruct · 4K (15.0% cap = 22.63 MB, `confirm_v08`)]],
    ..q4.enumerate().map(((i, r)) => t1_row(r, b4q, is_full: i == 0)).flatten(),
    table.hline(stroke: table_group),
    table.cell(colspan: 8, align: left, inset: (x: 3.4pt, top: 3.2pt, bottom: 1.8pt))[#text(fill: ink, style: "italic")[SmolLM2-1.7B-Instruct · 4K (15.0% cap, full MHA, `confirm_v08`)]],
    ..s4.enumerate().map(((i, r)) => t1_row(r, b4s, is_full: i == 0)).flatten(),
    table.hline(stroke: table_outer),
  )
] <tab-confirm>

#figure(
  placement: top,
  kind: table,
  caption: [
    *Prespecified H1--H6 Holm-Bonferroni hypothesis ledger* ($N = 64$/task, familywise $alpha = 0.05$; pointwise 95% bootstrap CIs, two-sided Monte Carlo sign-flip $p$-values) and the H4 promotion decision (`KEEP_COUNT_REALLOC`).
  ],
)[
  #set text(size: 7.55pt)
  #set par(justify: false)
  #let gate_lbl(id) = if id in ("H5", "H6") { strong[Confirmed] } else if id == "H4" { [Fail ($p$ & 2.02#sym.times;)] } else if id == "H3" { [Inconclusive] } else { [Not sig. (FWE)] }
  #table(
    columns: (auto, 1fr, auto, auto, auto, auto, auto, auto),
    inset: (x, y) => if x == 7 { (left: 4.5pt, right: 1.5pt, y: 1.8pt) } else { (x: 1.5pt, y: 1.8pt) },
    align: (left, left, left, right, right, right, right, left),
    stroke: none,
    fill: (x, y) => if y in (5, 6) { table_highlight } else { none },
    table.hline(stroke: table_outer),
    table.header([*ID*], [*Prespecified Contrast*], [*Cell (Metric)*], [*$Delta$*], [*95% CI (pp)*], [*$p_"raw"$*], [*$p_"holm"$*], [*Holm Gate*]),
    table.hline(stroke: table_header),
    ..pc.hypotheses.map(h => (
      strong(h.id),
      h.label.split(": ").at(1, default: h.label),
      h.cell.replace("Qwen ", "Q").replace("SmolLM2 ", "S") + " (" + h.endpoint + ")",
      fmt_pp(h.diff_pp_raw),
      fmt_ci(h.ci_low_pp_raw, h.ci_high_pp_raw),
      fmt_p(h.p_raw),
      fmt_p(h.p_holm),
      gate_lbl(h.id),
    )).flatten(),
    table.hline(stroke: table_outer),
  )
] <tab-holm>

== What One Scalar Recovers, and Where Error Remains (Audit A)

Tighter attention-mass estimation need not buy better outputs. Two 4K CUDA audits on Qwen2.5-3B measure pre-replay layer-level error on four validation documents, 10 layers `[0, 1, 4, 8, 12, 17, 22, 28, 32, 35]`, and causal held-out queries $q_"pos" >= N_"doc"$, with 0 partition mismatches (@fig-mech; Appendix A).

*The common-trace readout paradox (@fig-mech, Panel a).* We freeze one no-replay cluster trace and evaluate three readouts on it: plain $log n$, independently 1D-GN fitted CF-Count, and 2D-GN CF-Phase. Identical clusters separate logit accuracy from output accuracy:
- Plain $log n$: 1.1597 mean absolute log-mass error (p99 7.9039), 0.1980 attention TV, 0.2840 relative output L2.
- CF-Count slightly _worsens_ unweighted log-mass error (1.2059 mean, 7.9754 p99), yet cuts TV to 0.1667 and relative output L2 to 0.2360, *88.8%* of the total reduction from plain $log n$ (0.2840) to CF-Phase (0.2299).
- CF-Phase cuts p99 mass error by 31.1% (5.4937 vs. 7.9754) and attention-weighted mass error by 35.1% (1.8277 vs. 2.8141) over CF-Count, yet adds only 0.0061 output-L2 reduction (0.2360 #sym.arrow.r 0.2299, 4/4 documents). @eq-decomp permits this whenever value error and cross-term cancellation govern the remaining gap, though their individual shares on this common trace were not isolated.
- Merge geometry is a separate bottleneck: simultaneous top-$k$ eviction makes squared feature distance jump on 72.98% of all 202,432 production `(displaced -> survivor)` merges (more than doubling on 41.46%).

*The Layer 0 cascade on actual trajectories (@fig-mech, Panel b).* We then run CF-Count-Realloc, CF-Witness, and CF-Witness+Val end-to-end on compressed BF16 CUDA trajectories, reporting means of per-query relative quantities. (CF-Count-Realloc has 10-layer relative output L2 = 0.2236 on its actual reallocated trajectory, distinct from the fixed-trace 0.2360 above.)
- *Layer 0 survivor certificates and gated residuals.* CF-Witness (0 B extra) removes all Layer 0 reciprocal pair deletions (9,027 #sym.arrow.r 0). Layer 0 distance jumps fall from 95.06% to 1.24%, Layer 0 output L2 falls 26.35% (0.7059 #sym.arrow.r 0.5199), relative $E_V$ falls 52.64% (0.6498 #sym.arrow.r 0.3078), and relative $E_M$ falls 46.10% #box[(0.7545 #sym.arrow.r 0.4067)]. Adding 18 B/head gated residuals (CF-Witness+Val, 22,632,196 B) lowers Layer 0 relative $E_V$ to 0.2365 (63.61% below Realloc) and Layer 0 output L2 to 0.4831 (31.56% below Realloc).
- *Cross-term cancellation and propagation.* Define the normalized squared cross-term $E_X^"rel" = 2 A^top B / norm(o)_2^2$. In CF-Count-Realloc, large negative $E_X^"rel"$ (#sym.minus;0.1817 across 10 layers; #sym.minus;0.9300 at Layer 0) masked severe Layer 0 $E_V$ and $E_M$. CF-Witness and CF-Witness+Val shrink the 10-layer value to #sym.minus;0.0562 and #sym.minus;0.1005 and lower 10-layer output L2 by 10.01% (0.2236 #sym.arrow.r 0.2012) and 11.79% (0.1973) on 4/4 documents. With only Layer 0 modified, output L2 across the 9 untouched sampled layers falls 2.47% (0.1700 #sym.arrow.r 0.1658) and 2.67% (0.1655).
- *Downstream benchmarks (descriptive, unadjusted).* On `confirm_v08`, CF-Witness reaches 0.704 M4C at 16K (FWE 0.846; #box[+1.67 pp] vs. Realloc, $p = 0.416$; @fig-forest), and CF-Witness+Val reaches 0.531 on 16K RULER-6 (#box[+2.81 pp] vs. Realloc, [#sym.minus;0.13, +5.76], $p = 0.064$; #box[+4.09 pp] vs. H2O-Q4+Replay, $p = 0.020$) but trails Realloc by #box[3.55 pp] on 4K M4C ($p = 0.028$). Exploratory 4K `val` ($N = 8$) and TurboQuant Layer 0 sensitivity results appear in Appendices A and D.

#figure(
  placement: top,
  image("figs/fig3_mechanism_cascade.svg", width: 100%),
  caption: [
    *Trajectory Audit A on Qwen2.5-3B* (4 `val` docs, 10 layers). *(a)* Common-trace readout paradox: calibrated Count worsens mean log-mass error (1.16 #sym.arrow.r 1.21) yet recovers 88.8% of the relative output-L2 gain to 4-band Phase. *(b)* 10-layer means after Layer 0 changes, keeping unsquared relative L2 norms (`Out L2`, $norm(A)_2 / norm(o)_2$, $norm(B)_2 / norm(o)_2$; left) separate from the signed squared-error cross-term $E_X^"rel" = 2 A^top B / norm(o)_2^2$ (right; @eq-decomp holds per query to $<= 6.24 times 10^(-6)$, not on cross-layer means); white circles show all 4 documents.
  ],
) <fig-mech>

The decomposition earns its keep: it shows how a cheaper mass model can lose so little at the output and locates the next lever in Layer 0 survivor choice, where zero-byte certificates cut output error by 26.35%. These 4K audits do not establish causality for H4 at 16K. What does a folded cache take to build, hold, and reuse?

== Reference-Harness Measurements: Retained Memory and Bit-Exact Reuse

In Audit D at 4K, Full KV retains 6.69#sym.times; the state of a CF-Count-Realloc session (144.43 vs. 21.581 MiB; 6.67#sym.times; / 8.00#sym.times; against exact 4K/16K prefixes), a saving that multiplies across sessions. @fig-mem (Panel a) and Appendix E separate four non-additive memory tiers: retained state (Tier 1), active state plus an optional snapshot (Tier 2: 43.163 MiB, \~30% of 4K BF16 KV), compaction scratch (Tier 3), and peak VRAM (Tier 4).

#figure(
  placement: top,
  image("figs/fig4_memory_reuse.svg", width: 100%),
  caption: [
    *Four-tier memory accounting and matched prefix reuse on RTX 3060* (Qwen2.5-3B 4K, 15% cap). *(a)* Non-additive memory tiers (Audit D pre-trim Realloc 21.581 MiB; CF-Phase scratch 29.2 MiB) and Tier-4 VRAM on an unbroken 0--6.5 GiB scale (\~96% BF16 weights). *(b)* Audit D prefix reuse ($K = 1, 2, 4, 8$, identical questions): at $K = 8$, 1.98#sym.times;--2.46#sym.times; amortized TTFT speedup vs. fresh compressed prefill with 32/32 bit-exact outputs; Full KV (1.60 s) remains faster at 4K.
  ],
) <fig-mem>

*Prefix reuse (Audit D).* Snapshots amortize a folded cache’s build cost across questions. On identical questions `Q0..Q7` (@fig-mem, Panel b; 2 docs, RTX 3060), restoring a 21.58 MiB snapshot takes 18.2--25.8 ms, adds $<= 0.7$ MiB peak VRAM (0.0 to #sym.minus;2.1 MiB at #box[$K = 8$]), and reproduces 32/32 bit-exact CUDA final-prefill logits and tokens vs. fresh compressed execution. At #box[$K = 8$] it yields 1.98#sym.times; (CF-Count-Realloc: 9.22 #sym.arrow.r 4.65 s) to 2.46#sym.times; (CF-Phase: 13.37 #sym.arrow.r 5.44 s) amortized TTFT speedup (1.60#sym.times;--1.80#sym.times; wall) over fresh compressed prefill.

*Harness cost.* The harness runs unoptimized eager PyTorch, so Audit D measures retained bytes and snapshot amortization, not serving speed: 4K single-question TTFT on RTX 3060 is 4.42#sym.times; (CF-Count-Realloc: 8.62 vs. 1.95 s) to 6.71#sym.times; (CF-Phase: 13.09 s) that of FlashAttention Full KV, Realloc snapshotting slows TTFT at #box[$K = 1$] (0.96#sym.times;), and batch-1 peak VRAM stays near Full KV because BF16 weights dominate (@tab-audit-d). Isolated CUDA kernels on GB10 (`sm_121a`; Appendix F, @tab-kernels) take a median 2.43 ms for 6-layer #box[`4352->4096`] compaction and 1.02 ms/layer for 4-step calibration on `nonzero_clean` (3.61#sym.times; and 14.06#sym.times; over initial baselines), suggesting substantial kernel-level headroom over eager Python orchestration.

== Serving Evidence: A Separate C++/CUDA MLA Engine on Four DGX Sparks

On four NVIDIA DGX Sparks (GB10, RoCEv2, TP=4) serving #box[ERNIE-5.5-Flash-Preview], `CF-ERNIE-Unified`, a folded C++/CUDA MLA build in #if ANONYMOUS [a multi-node CUDA engine] else [our fork of KindlingAI’s `gr8` CUDA inference engine], supports a 6.4#sym.times; deeper configured 16-session cap than stock BF16, and `ea91082` lifts four-way (C=4) decode-window throughput 20--39%. We compare `ea91082` (128K striped archive; Appendix F) and `dd0a1f7` (32K archive), both Context-Folding-only, with no unrelated engine speedups.

*Contract boundary.* The engine’s contract differs from the reference harness (Appendix F): online calibration is disabled (`v2_calib=0`), positions are 32-bit absolute, routing matches raw token IDs, and compressed MLA+FP8-indexer rows are restored from a pinned host recovery archive. The study tests deployability of a related folded representation; it does not validate the harness’s $beta_h$ calibration or raw-ID re-encoding.

#figure(
  placement: top,
  image("figs/fig5_ernie_deployment.svg", width: 100%),
  caption: [
    *Four-Spark TP=4 pure-CF `CF-ERNIE-Unified` (`ea91082`) vs. Stock BF16.* *(a)* Measured post-wave rank-0 `MemAvailable` vs. configured per-session context cap for the waves in @tab-ernie: at `S=16`, `ea91082` holds a 6.4#sym.times; deeper configured cap than BF16 (262,144 vs. 40,960 tokens) with more memory free (21.39 vs. 16.77 GiB at 15K C=16). *(b)* Decode-Window and End-to-End throughput (tok/s) with paired CF vs. BF16 needle counts above: C=4 decode-window throughput rises 20--39%; E2E trails by 4--6% at 15K--32K and is unranked at 64K (unequal completion lengths, one wave per arm).
  ],
) <fig-ernie>

*Capacity (@fig-ernie, Panel a).* Collapsed folded CUDA Graphs (`key_collapsed=true`) and slot-batch FP8 indexing let `ea91082` serve `S=16, CAP=262,144` against BF16’s `S=16, 40,960` and still leave more memory free: 21.39 vs. 16.77 GiB post-wave rank-0 `MemAvailable` at 15K C=16 (`dd0a1f7`: 19.95 GiB). BF16’s higher Free RAM at 32K/64K (@tab-ernie) reflects its `S4/64K` config; `ea91082` holds `S16/262K`, 4#sym.times; the session slots at 4#sym.times; the cap.

*Throughput and retrieval.* Against BF16, `ea91082` lifts C=4 decode-window throughput 39.0% at 15K (74.68 vs. 53.72 tok/s), 19.9% at 32K, and 22.7% at 64K; sum-stream throughput rises 18--36% at C=4 and 10.6% at 15K C=16 (15K C=4: 123.75 vs. 104.64 tok/s; other cells in @tab-ernie). On the short suite (25 needle checks across 8K/16K/32K MT, 16K ST, and 15K C=1, 4, 16 plus 5 fields in one response), `ea91082` scores 30/30. At 32K C=4 it scores 3/4 vs. BF16’s 2/4.

*Measured trade-offs.* At 15K (C=4, 16) and 32K (C=4), with a 128-token completion cap, median TTFT runs #box[12--15%] above BF16 and E2E trails by 4--6% (16.30 vs. 14.12 s, 25.55 vs. 27.23 tok/s at 15K C=4). Decode-window throughput trails by 3.3% at 15K C=16. At 64K C=4, `ea91082` and BF16 each return 1/4 visible hits, and unequal completion lengths (512 vs. 460 tokens) preclude an E2E ranking. With one wave per arm and bundled build changes, these are system observations, not an isolated archive effect; kernel microbenchmarks (Appendix F) show headroom over initial baselines but do not settle end-to-end latency.

#figure(
  placement: none,
  kind: table,
  caption: [
    *Four-Spark TP=4 live multi-session measurements* (one wave/arm on its own boot; 0 TP=4 rank divergences; no unrelated speedups) for Stock BF16 vs. pure-CF `dd0a1f7` and `ea91082`. *Decode-Window* (`agg_decode_window`) and *End-to-End* (`total_comp / wave_wall`) tok/s appear beside *Sum-Stream* (`S4` allocates 4#sym.times; fewer sessions than `S16`). Bold marks top throughput/needle entries among `Needles > 0` (64K E2E unranked: unequal completion lengths) and highest 15K C=16 matched-session (`S16`) Free RAM (`32K/64K` BF16 runs `S4`); nominal 32K/64K cells average \~29.3K / \~58.4K prompt tokens.
  ],
)[
  #set text(size: 7.55pt)
  #set par(justify: false)
  #table(
    columns: (auto, 1.18fr, auto, auto, auto, auto, auto, auto, auto),
    inset: (x: 3.0pt, y: 1.85pt),
    align: (left, left, left, right, right, right, right, right, right),
    stroke: none,
    fill: (x, y) => if y in (4, 7, 10) { table_highlight } else { none },
    table.hline(stroke: table_outer),
    table.header(
      table.cell(rowspan: 2, align: bottom)[*Cell*],
      table.cell(rowspan: 2, align: bottom)[*Arm*],
      table.cell(rowspan: 2, align: bottom)[*Config*],
      table.cell(colspan: 3, align: center)[*Throughput (tok/s)*],
      table.cell(rowspan: 2, align: bottom)[*TTFT p50*],
      table.cell(rowspan: 2, align: bottom)[*Needles*],
      table.cell(rowspan: 2, align: bottom)[*Free RAM*],
      table.hline(start: 3, end: 6, stroke: 0.35pt + muted),
      [*Dec-Win*], [*E2E*], [*Sum-Str.*],
    ),
    table.hline(stroke: table_header),
    table.cell(rowspan: 3, align: horizon)[*15K*\ C=16],
      [Stock BF16], [S16/40K], [*49.55*], [*27.61*], [169.06], [57.81 s], [*16/16*], [16.77 G],
      [CF-32K (`dd0a1f7`)], [S16/262K], [44.29], [24.91], [178.02], [66.05 s], [*16/16*], [19.95 G],
      [CF-128K (`ea91082`)], [S16/262K], [47.90], [26.50], [*187.00*], [64.70 s], [*16/16*], [*21.39 G*],
    table.hline(stroke: table_group),
    table.cell(rowspan: 3, align: horizon)[*32K*\ C=4],
      [Stock BF16], [S4/64K], [47.98], [*14.76*], [92.48], [27.97 s], [2/4], [29.39 G],
      [CF-32K (`dd0a1f7`)], [S16/262K], [46.38], [13.57], [100.80], [32.42 s], [*3/4*], [19.18 G],
      [CF-128K (`ea91082`)], [S16/262K], [*57.51*], [14.02], [*119.42*], [31.70 s], [*3/4*], [21.24 G],
    table.hline(stroke: table_group),
    table.cell(rowspan: 3, align: horizon)[*64K*\ C=4],
      [Stock BF16], [S4/64K], [31.34], [6.93], [68.45], [58.35 s], [*1/4*], [28.54 G],
      [CF-32K (`dd0a1f7`)], [S16/262K], [36.12], [5.56], [81.19], [67.67 s], [0/4], [19.02 G],
      [CF-128K (`ea91082`)], [S16/262K], [*38.44*], [7.35], [*92.77*], [63.06 s], [*1/4*], [21.11 G],
    table.hline(stroke: table_outer),
  )
] <tab-ernie>

// ===== 6. Limitations =====
= Limitations
*Statistical scope.* We tested two model families at 64 items per task in three cells at one byte cap each, with confirmatory RULER-6 only on Qwen 16K and H6 pairing replay-enabled folding against replay-free KeyDiff. Under equal replay allowances, FWE drives both Qwen gains, and neither clears Holm correction; the SmolLM2 interval spans gains and losses ([#sym.minus;5.08, +5.14] pp), and Audit A covers four validation documents.

*Algorithmic scope.* With fixed chunk size and budget fractions (15% and 12.5%), dense compaction costs $O(M^2)$ per call and scales cubically with prefix length (Appendix C). The `int16` tags alias at age 65,536 (spread and exposure caps of 32,766--32,767). Replay preserves total counts but omits exact group histories. Lexical matching can miss paraphrases. Unconditional extra hops hurt QA (Appendix A).

*Systems scope.* The reference harness measures retained bytes and amortization, not serving speed. The MLA engine used archived rows with calibration off and one wave per arm, trailed BF16 by 4--6% in E2E throughput at 15K--32K, and scored 1/4 on 64K retrieval, as did BF16. We have yet to fuse calibrated folding, raw-ID replay, and prefix snapshots; the engine needs repeated runs across boots and retrieval tests through 262K.

// ===== 7. Conclusion =====
= Conclusion
A cache can keep evidence of repetition long after the individual vectors are gone. On Qwen2.5-3B at 16K at a 12.5% Full-KV byte cap, folding delivered two decisive wins: without replay on either side, it led four-bit eviction by #box[#fmt_pp(h5.diff_pp)] on M4C (H5); with bounded replay, it led replay-free KeyDiff by #box[#fmt_pp(h6.diff_pp)] on RULER-6 (H6; #box[$p_"holm" = 0.00006$] each). Without retuning, SmolLM2-1.7B kept 96.8% of Full-KV M4C at 4K. In a separate four-Spark MLA engine, a related folded representation held a 6.4#sym.times; deeper configured 16-session cap, lifted four-way decode-window throughput 20--39% at 15K, 32K, and 64K, and passed 30/30 short-suite retrieval checks.

The error decomposition tells us whether to refine the attention weights or change which tokens survive. On four validation documents, one scalar per head captured 88.8% of the four-band model’s reduction in relative output L2 error over plain counts on a fixed trace, and prioritizing one token of each reciprocal nearest-neighbor pair cut Layer~0 output error by 26.35% with no extra retained bytes; the Qwen 16K H4 gate kept the simpler, faster count model as default. The replay planner separates what to recover from how to commit it safely, so retrieval policies stronger than our lexical router can reuse the same checked transaction.

Quality, snapshot reuse, and multi-node MLA capacity were measured separately; fusing calibrated folding, raw-ID replay, and snapshots into one engine offers a direct, retraining-free path to 6#sym.times;--8#sym.times; more context per KV byte. Because @eq-decomp bounds output error through post-quantization value and mass accuracy rather than compression ratio directly, redundant contexts can fold tighter when survivors track cluster means and masses.

Return to the collection of letters. One reader wants the name that appears most often. Another asks, “Who signed the first one?” Both can start from the same compact copy. The first letter might end with “Yours,~Ada.” A search for the words in the question could miss the answer entirely. How large a collection can we share on the same hardware and still find that line for readers who ask in their own words?

// ===== References (full-width heading + balanced 2-column distribution across pp. 10-11) =====
#pagebreak()
#set heading(numbering: none)
= References
#v(0.2em)
#columns(2, gutter: 15pt)[
  #bibliography("references.bib", style: "association-for-computing-machinery", title: none)
]

// =========================================================================
// APPENDICES A-G (Spacious, balanced 16-page pagination: breaks before A, B, B.4, D, F)
// =========================================================================
#pagebreak()
#set par(leading: 0.53em, spacing: 0.72em, first-line-indent: 0pt)
#show math.equation.where(block: true): set block(above: 0.68em, below: 0.68em)
#show figure.where(kind: table): set figure(gap: 0.55em)
#show figure: set block(breakable: false, above: 0.90em, below: 0.90em)
= Appendix A: Development Archive

*Exploratory evidence.* We used earlier development splits (`val` and historical paired holdouts) to design CF-Count-Realloc, CF-Witness, CF-Witness+Val, and the transactional replay planner before freezing `confirm_v08`. The development results and supplementary diagnostics below lie outside the confirmatory tests H1--H6.

*Historical 4K and 16K Qwen2.5-3B development holdouts.* On the reused 4K holdout ($N = 24$/task, 15.0% cap, SHA-256 `e0b61994d9b9351537507ffbe851b44cb567ee4f654fc3418d51c4ca09ed8979`), earlier CF-Phase scored 0.780 Macro4 (1.000 Needle, 0.792 Overflow, 0.828 FWE, 0.500 QA Cont., 11.81 PPL) against 0.871 Full KV, 0.441 H2O-Q4 (+33.9 pp unadjusted), and 0.691 H2O-Q4+Replay (+8.9 pp, unadjusted $p = 0.0346$, 95% CI [+1.3, +16.8] pp). FWE accounted for 76.5% of that lead, leaving +2.78 pp excluding FWE; without replay, CF scored 0.580 (+13.9 pp vs. H2O-Q4), and plain $log n$ scored 0.738. On the reused 16K holdout ($N = 12$ gen / $N = 6$ PPL, 12.5% cap, SHA-256 `1f9fc3f8090aa8640c850a24486b8163da41cbeefbf06aaf0e07cee7c39b9f41`, replay uncontrolled), CF-Phase scored 0.624 vs. 0.403 H2O-Q4, exposing a QA containment drop (3/12 = 0.250 vs. 10/12 = 0.833 Full KV) while H2O-Q4 held lower PPL (12.44 vs. 12.65) and higher Overflow (9/12 vs. 6/12).

*Exploratory same-GPU L4 16K 6-arm matched-replay factorial (`val`, $N = 8$).* On NVIDIA L4, all arms with replay reread the same 8,164 tokens (12.5% cap = `75,497,472 B`). Recomputed paired M4C contrasts (100,000 bootstrap resamples, exact sign-flip) gave +9.17 pp for CF (no replay) vs. H2O-Q4 (CI [#sym.minus;4.17, +22.50], $p = 0.336$), +2.92 pp for CF-Phase vs. H2O-Q4+Replay (CI [#sym.minus;11.67, +18.13], $p = 0.863$; Overflow +50.0 pp, FWE #sym.minus;13.3 pp, QA-Cont #sym.minus;25.0 pp, leaving #sym.minus;12.78 pp excluding Overflow), and +7.81 pp for CF-Phase vs. fixed CF-Count (CI [#sym.minus;1.56, +18.75], $p = 0.250$). Macro4-F1 estimates were +17.45 pp without replay ($p = 0.025$) and +9.55 pp with matched replay (CI [#sym.minus;1.08, +20.17], $p = 0.187$), while negative paired DiD estimates (#sym.minus;7.89 pp M4-F1) showed no evidence of positive folding-by-replay synergy.

*Development SmolLM2 transfer, multi-hop negative result, and GB10 determinism.* On SmolLM2-1.7B 4K `val` ($N = 8$, 15% cap, RTX 3060), zero-retuning CF-Phase achieved 8/8 Needle, 5/8 Overflow, 4/8 QA Cont., and 5.90 PPL (vs. 5.68 Full KV; adapted KVMerger collapsed to 0/8 Needle and 7.05 PPL). On a 25% RULER `val` pilot ($N = 4$/task), KeyDiff led SmolLM2 macro (0.578 vs. 0.517, VT 0.950 vs. 0.000). Separately, naive token-wise unfolding over 2--3 hops _reduced_ 4K QA containment by 29.2 pp (12/24 #sym.arrow.r 5/24, McNemar $p = 0.0156$). Unconditional hops 2--3 repeatedly displaced tokens and fragmented spans, so we kept CSR replay to one hop. Replacing non-deterministic FP32 `scatter_add_` on Blackwell GB10 (`sm_121a`) with deterministic `_ordered_band_scatter_sum` eliminated drift across 24/24 layers on SmolLM2-1.7B (0.500 #sym.arrow.r 0.000 logit maxdiff, bytewise exact) at $< 0.4%$ compaction overhead (+0.11% SmolLM2, +0.38% Qwen2.5).

*Audit A supplementary measurements (Section 5.2; 4 `val` documents).* On the common trace, every calibration update used clean clusters (416/416 clean head-events across the 10 sampled layers; 1,456/1,456 across all 36 layers; 0 fallbacks), sampled conditional value error averaged 0.437 (p90 0.769), and 0/202,432 assigned pairs exhibited a key norm ratio $>= 2.0$. On actual trajectories, @eq-decomp holds per query to $<= 6.24 times 10^(-6)$ rather than on the reported means of per-query relative quantities. CF-Witness production hook parity recorded 0/27,588 mismatches. CF-Witness+Val lowered Layer 0 relative $E_V$ 23.17% below CF-Witness and weighted conditional value error 10.26% below it (0.1990 #sym.arrow.r 0.1786). Mean Layer 0 compaction time was 24.52 ms for Realloc, 24.91 ms for CF-Witness (+1.56%) and 24.20 ms for CF-Witness+Val (#sym.minus;1.31%).

#figure(
  placement: none,
  kind: table,
  caption: [
    *Exploratory Audit C and Layer 0 falsification screen* on Qwen2.5-3B 4K `val` ($N = 8$/task, 15% cap, RTX 3060, exact item fingerprints; strictly _development_). All 5 arms verified 0 replay aborts and 0 truncations across 1.45M committed swaps (876,918 across the three count-only arms). The historical Realloc row ran before trimming fixed per-layer stats (`1,560 -> 1,040 B/layer`), giving 424/1,545 slots vs. the current 425/1,547 ledger. CF-Witness (+6.25 pp M4C, $p = 0.500$) and CF-Witness+Val (+5.63 pp, $p = 0.125$) improved M4C while raising QA TTFT (7.24 #sym.arrow.r 8.70 / 8.93 s; PPL wall 7.77 #sym.arrow.r 7.70 / 7.48 s). Bold marks the best entry per metric column.
  ],
)[
  #set text(size: 7.6pt)
  #set par(justify: false)
  #table(
    columns: (1.5fr, auto, auto, auto, auto, auto, auto, auto, auto),
    inset: (x: 3.0pt, y: 2.8pt),
    align: (left, right, right, right, right, right, right, right, right),
    stroke: none,
    fill: (x, y) => if y in (4, 5) { table_highlight } else { none },
    table.hline(stroke: table_outer),
    table.header([*4K `val` Arm ($N=8$)*], [*L0 / Std*], [*Needle*], [*Ovf.*], [*FWE*], [*QA-C (F1)*], [*M4C*], [*M4-F1*], [*PPL (QA TTFT)*]),
    table.hline(stroke: table_header),
    [CF-Phase (44 B)], [416 / 1,445], [1.000], [0.375], [0.633], [0.625 (0.642)], [0.658], [0.663], [5.252 (12.81s)],
    [CF-Count (44 B)], [416 / 1,445], [1.000], [0.375], [0.583], [0.625 (0.570)], [0.646], [0.632], [5.257 (8.05s)],
    [CF-Count-Realloc (pre-trim)], [424 / 1,545], [1.000], [0.375], [0.667], [0.500 (0.601)], [0.635], [0.661], [5.237 (*7.24s*)],
    [CF-Witness (0 B L0)], [425 / 1,547], [1.000], [*0.500*], [0.667], [0.625 (0.555)], [*0.698*], [0.680], [5.240 (8.70s)],
    [CF-Witness+Val (#sym.minus;8 L0)], [417 / 1,547], [1.000], [0.375], [*0.767*], [0.625 (*0.672*)], [0.692], [*0.703*], [*5.235* (8.93s)],
    table.hline(stroke: table_outer),
  )
] <tab-dev-val>

// ===== Appendix B =====
#pagebreak(weak: true)
= Appendix B: Formal Proofs and Bessel/Fenton-Wilkinson Derivations

*B.1 Proof of @eq-decomp Output-Error Decomposition and TV Range Bound.*
For a pre-replay partition $brace.l C_i brace.r$, $o = sum_i P_i macron(v)_i$ and $hat(o) = sum_i Q_i hat(v)_i$. Write $o - hat(o) = A + B$ with $A = sum_i P_i (macron(v)_i - hat(v)_i)$ and $B = sum_i (P_i - Q_i) hat(v)_i$. Expanding $norm(A + B)_2^2 = norm(A)_2^2 + norm(B)_2^2 + 2 A^top B$ gives the exact identity in @eq-decomp. By the triangle inequality, $norm(A)_2 <= sum_i P_i norm(macron(v)_i - hat(v)_i)_2$. For $B$, decompose $P_i - Q_i = d_i^+ - d_i^-$ into positive and negative parts; since $sum_i (P_i - Q_i) = 0$, both parts sum to $tau = "TV"(P, Q) = 1/2 sum_i |P_i - Q_i|$. If $tau = 0$, $B = 0$; otherwise $B = tau (u^+ - u^-)$ where $u^+ = sum_i (d_i^+/tau) hat(v)_i$ and $u^- = sum_i (d_i^-/tau) hat(v)_i$ lie in $"conv"(brace.l hat(v)_i brace.r)$, giving $norm(B)_2 <= tau thin "diam"(brace.l hat(v)_i brace.r)$ and completing @eq-decomp. Furthermore, for logit error $e_i = hat(L)_i - L_i$, direct substitution yields $D_"KL" (P parallel Q) = log EE_P [exp(e)] - EE_P [e]$. Along the path $p(t) = "softmax"(L + t e)$ for $t in [0, 1]$, $frac(d p_i, d t) = p_i (e_i - EE_(p(t))[e])$, so
$
  "TV"(P, Q) <= 1/2 integral_0^1 sum_i abs(frac(d p_i, d t)) d t = 1/2 integral_0^1 EE_(p(t)) [abs(e - EE_(p(t))[e])] d t <= (max_i e_i - min_i e_i) / 4,
$
using the elementary bound $EE[abs(X - EE[X])] <= (max X - min X) slash 2$ for any bounded random variable. Combining this with $"TV"(P, Q) <= 1$ yields $"TV"(P, Q) <= min(1, (max_i e_i - min_i e_i) slash 4)$.

*B.2 Global One-Sided Bessel Proxy Bound (Four-Band CF-Phase).*
Let $A_p >= 0$ be the allocated per-plane proxy amplitudes across incoherent planes, with power sums $S_r = sum_p A_p^r$ (setting $Psi_"ind" = Psi_"raw" = 0$ when $S_2 = 0$). Under independent uniform rotary phases, the exact proxy cumulant is $Psi_"ind" = sum_p log I_0 (A_p)$, whereas CF-Phase evaluates the participation-ratio approximation $Psi_"raw" = (S_2^2 / S_4) log I_0 (sqrt(S_4 / S_2))$.

#claim_box[
  *Theorem B.1 (Global One-Sided Bessel Proxy Bound).* In exact arithmetic, for all proxy amplitude vectors with $S_2 > 0$,
  $
    0 <= Psi_"ind" - Psi_"raw" <= (S_6 - S_4^2 / S_2) / 576.
  $ <eq-bessel-bound>
]
*Proof.* Set $x_p = A_p^2 >= 0$ and normalized weights $w_p = x_p slash S_2$, so $sum_p w_p = 1$, $EE_w [x] = S_4 slash S_2$, and $"Var"_w (x) = EE_w [x^2] - (EE_w [x])^2 = (S_6 - S_4^2 slash S_2) slash S_2 >= 0$. Define $f(x) = (log I_0 (sqrt(x))) slash x$ for $x > 0$ with continuous limit $f(0) = 1 slash 4$; then $Psi_"ind" = S_2 EE_w [f(x)]$ and $Psi_"raw" = S_2 f(EE_w [x])$. By the canonical Bessel infinite product and modified-Bessel connection formula @dlmf2025nist (NIST DLMF 10.21.E15 and 10.27.E6),
$
  I_0 (sqrt(x)) = product_(k=1)^infinity (1 + x / j_(0,k)^2)
  quad => quad
  f(x) = 1/x sum_(k=1)^infinity log(1 + x / j_(0,k)^2) = sum_(k=1)^infinity integral_0^(1 / j_(0,k)^2) (d t) / (1 + t x),
$
where $j_(0,k)$ are the positive zeros of $J_0$. Because $0 <= t / (1 + t x)^2 <= t$ and $0 <= frac(2 t^2, (1 + t x)^3) <= 2 t^2$ on $x >= 0$, and $sum_(k=1)^infinity j_(0,k)^(-2r) < infinity$ for $r >= 1$ (since $j_(0,k) = Theta(k)$), uniform summability justifies term-by-term differentiation twice under the sum:
$
  f^″(x) = sum_(k=1)^infinity integral_0^(1 / j_(0,k)^2) (2 t^2) / (1 + t x)^3 d t.
$
For $t > 0$, every integrand is positive and strictly decreasing on $x >= 0$, so $0 <= f^″(x) <= f^″(0)$ globally. From $log I_0 (sqrt(x)) = x slash 4 - x^2 slash 64 + x^3 slash 576 - dots$, we get $f(x) = 1 slash 4 - x slash 64 + x^2 slash 576 - dots$ and $f^″(0) = 2 slash 576 = 1 slash 288$. Convexity ($f^″ >= 0$) yields $EE_w [f(x)] >= f(EE_w [x])$ by Jensen’s inequality, establishing $Psi_"ind" - Psi_"raw" >= 0$. Second-order Taylor expansion around $mu = EE_w [x]$ with $f^″ <= 1 slash 288$ yields $f(x) <= f(mu) + f^′(mu)(x - mu) + (x - mu)^2 slash 576$; taking $EE_w [dot]$ and multiplying by $S_2$ gives $Psi_"ind" - Psi_"raw" <= S_2 "Var"_w (x) slash 576 = (S_6 - S_4^2 slash S_2) slash 576$, with equality when all nonzero $A_p$ coincide. *Scope boundary:* Theorem B.1 bounds the participation-ratio contraction on the independent-phase proxy; empirical phase correlations, 4-band allocation, small-moment thresholds, caps, Gaussian replacement, and softplus nonlinearity lie outside it.

#v(0.25em)
*B.3 Fenton-Wilkinson Moment Matching and Calibration Fallback.*
The CF-Phase bias in @eq-ext combines $Psi_"raw"$ with decoherence gate $g_i = 1 - exp(-min((omega_"ref" s_i)^2, 80) slash 2)$ and capped proxy $psi_k = min(kappa_h g_i Psi_"raw", sum_b norm(tilde(q)_"inc,b")_2 r_(i,b), 6)$. Replacing absorbed ghost logits with i.i.d. centered Gaussians of variance $2 psi_k$ yields moment-matched $psi_"eff" (psi_k, m) = psi_k - 1/2 log(1 + (e^(2 psi_k) - 1) / m)$, whose derivative $frac(partial psi_"eff", partial psi_k) = (m - 1) / (m + e^(2 psi_k) - 1)$ vanishes at $m = 1$ (so only uncapped $n_i >= 3$ clusters identify $kappa_h$). As $psi_k -> infinity$, $psi_"eff" -> 1/2 log m$; at $m = 2, psi_k = 6$, $psi_"eff" = 0.3466$ vs. exact Gaussian $EE[log cosh(sqrt(6) Z)] = 1.3895$ (1.0429-nat gap). When $|cal(S)_"clean"| < 8$, CF-Count-Realloc skips the update, whereas CF-Phase runs a displaced-only fallback without leader/softplus terms over fresh $n_d = 1$ displaced tokens $cal(D)_"fb"$ (reverting to all displaced tokens if none have $n_d = 1$), matching $"LSE"_(d in cal(D)_"fb") (hat(z)_d)$ against $"LSE"_(d in cal(D)_"fb") (hat(z)_(j(d)) - g_(j(d)) chevron.l tilde(q)_"inc", hat(k)_(j(d)) chevron.r + psi_"eff" + beta_h)$.

#pagebreak(weak: true)
*B.4 Full Proof of Proposition 1 (@eq-replay Replay Feasibility and Donor Surplus).*
Each accepted absent-token insertion ($A$) and resident-multi split ($S$) requires one distinct victim slot from the $M$ occupied slots, giving $K = A + S$ victims. Neither pinned slots ($P$) nor distinct unpinned split sources ($U$) may be evicted, leaving at most $M - P - U$ eligible victims, so $K <= M - P - U$ (when split sources are distinct and unpinned, $U = S$, so $A + P + 2S <= M$). Moreover, victim mass must fold into at least one non-victim survivor, requiring $M - K >= 1$, i.e., $K <= M - 1$. Conversely, when both inequalities hold, $K$ lowest-price eligible victims exist and fold into non-victim survivors, conserving total integer count $N = sum_i n_i >= M$ across $M - K$ occupied survivors. Since every survivor retains positive count $>= 1$, the removable surplus across all $M - K$ survivors equals $N - (M - K) = N - M + K >= K$ (because $N >= M$). Each accepted split source starts with $n >= 2$, is protected from eviction, and absorbs non-negative victim mass; reserving 1 unit per split source consumes $S$ units of removable surplus while keeping all split sources at count $>= 1$. The remaining removable surplus across non-victim survivors is at least $(N - M + K) - S >= K - S = A$, guaranteeing that exhaustive search over non-victim $n >= 2$ survivors finds a valid unit debit for every absent insertion while keeping all counts positive and conserving $sum_i n_i = N$.

// ===== Appendix C (shares page 14 cleanly with B.4) =====
= Appendix C: Algorithm 1, Selection Features, and Hyperparameters

*Selection features and price.* Over fold horizon $T_"fold" = max(64, "watermark" - n_"sink")$, coherent rotary planes follow the Dirichlet heuristic $n_"coh" = "clip"(sum_(p=1)^(d_h/2) bold(1)[abs(sin(omega_p T_"fold"/2) / (T_"fold" sin(omega_p/2))) > 0.5], 2, d_h/2 - 1)$. Using EMA-tracked squared post-RoPE query weights $hat(w) = q_"ema" / "mean"(q_"ema")$ (decay 0.90, averaging both plane coordinates for incoherent planes) and running mean squared value $macron(v)^2$ (decay 0.85), each candidate builds $U_i = [(sqrt(hat(w)_"coh") dot.o hat(k)_i^"coh") / s_"coh", thin sqrt(0.5)(sqrt(hat(w)_"inc") dot.o a_i) / s_"inc", thin hat(v)_i / sqrt(macron(v)^2)]$, where $a_(i,p)$ are incoherent radial amplitudes and $s_"coh", s_"inc"$ are per-token block RMS norms floored at $10^(-4)$. Nearest-neighbor distances run in FP32 (`nn_idx` in `int64`) and removal price runs in FP64: $"price"_i = (rho_i + mu_rho) n_i min_(j != i) norm(U_i - U_j)_2^2$, with $rho_i = C_i / max(E_i, 1)$, $mu_rho = max("mean"(rho), 10^(-6))$, and deterministic slot-index tie-breaking. Dense pairwise distance search costs $O(H d_f (M + B)^2)$ per compaction and $O(L H d_f (N/B)(M + B)^2)$ across $N/B$ compactions. At fixed chunk size $B$ this scales linearly in $N$ for fixed slot count $M$ and cubically at fixed budget fractions #box[$M = Theta(N)$]. The replay log grows linearly with $N$.

#block(width: 100%, breakable: false, above: 0.72em, below: 0.72em)[
  #set text(size: 8.0pt)
  #show raw: set text(font: "DejaVu Sans Mono", size: 7.6pt)
  #set par(leading: 0.50em, spacing: 0.58em, justify: false)
  #line(length: 100%, stroke: table_outer)
  #block(width: 100%, fill: soft_bg, inset: (x: 4pt, y: 3.5pt), below: 0pt, above: 0pt)[
    #text(weight: "bold", fill: ink)[Algorithm 1] #h(0.45em) Context Folding: Compaction, Witness Certificates, and Transactional Replay
  ]
  #line(length: 100%, stroke: table_header)
  #pad(x: 3pt, y: 4.5pt)[
    *1. Compaction ($M_"cand" > M_"slot"^ell$):* Build post-RoPE $U_i$; compute FP32 $d_"min"$ and `int64` `nn_idx` via tiled nearest-other search and FP64 $"price"_i$. If CF-Witness is enabled at Layer 0, _before_ top-$k$ selection prioritize pins, then the heavier endpoint of each reciprocal nearest-neighbor pair by $(rho_i + mu_rho) n_i$ (tie-breaking by lower index), retaining the highest-price winners that fit under capacity pressure; then select $n_"disp"$ lowest-price unpinned victims via zero-sync lexicographic rank sort (`is_pin * M_cand`). Assign each displaced slot to its nearest survivor via tiled BMM and accumulate $n_(j^*) <- n_(j^*) + sum_d n_d$ (ordering residual-bank eligibility by stable descending post-merge count on prefix `[:J]` for 18 B/head 1-bit RHT residuals $r_(j^*)$ in CF-Witness+Val, or 4-band $r_(j^*,b)^2$ and radius $s_(j^*)$ in CF-Phase). During document prefill, update $beta_h$ via 4 damped 1D-GN steps on clean clusters ($|cal(S)_"clean"| >= 8$; CF-Phase runs 2D-GN on $(kappa_h, beta_h)$ with displaced-only fallback if $|cal(S)_"clean"| < 8$).

    *2. Freeze & Optional Snapshot:* At document end, freeze $beta_h$ (and $kappa_h$ for CF-Phase); optionally copy active state + `inv_freq` into a counted Tier-2 rollback snapshot (21.58 MiB on Qwen2.5-3B 4K).

    *3. Query-Time Replay:* Route query n-grams via CSR (alphanumeric canonicalization, maximal consecutive grams with tape-IDF $>= ln N$, same-line $<= 64$-tok or sentence-snapped units, priority $frac(I(g), abs(S(g)))$ up to $R_"max"$). Re-encode spans with 64-tok left warm-up over sinks + warm-up + span at absolute RoPE positions (padded work up to $N_"span" max_j (r_j + w_j)$). Per head: stage $n = 1$ pins; pre-validate priority-ordered prefix satisfying @eq-replay ($K <= M - P - U, K <= M - 1$); fold victims into non-victim survivors; commit splits first (or reserve their $S$ units) before absent-key insertions using shortlist + exhaustive non-victim $n >= 2$ donor fallback (rolling back pins on abort); assert $sum n_i = N$ and $n_i >= 1$.
  ]
  #line(length: 100%, stroke: table_outer)
]

#figure(
  placement: none,
  kind: table,
  caption: [
    *Shared hyperparameters across Qwen2.5-3B-Instruct ($n_"kv" = 2, d_h = 128$) and SmolLM2-1.7B-Instruct ($n_"kv" = 32, d_h = 64$)* without per-model retuning; Qwen2.5-3B byte examples scale with both $n_"kv"$ and $d_h$.
  ],
)[
  #set text(size: 7.6pt)
  #set par(justify: false)
  #table(
    columns: (auto, 1fr),
    inset: (x: 3.2pt, y: 2.5pt),
    align: (left, left),
    stroke: none,
    table.hline(stroke: table_outer),
    table.header([*Component*], [*Specification*]),
    table.hline(stroke: table_header),
    [Segments & schedule], [$n_"sink" = 48$; $W = 128$ (4K) or $256$ (16K); prefill chunk 512; decode hysteresis $Delta_"hyst" = 64$ (moves 65 toks from $W + 1$ to $W - 64$).],
    [Slot metadata], [CF-Count-Realloc / CF-Witness: 12 B/head (`n_i` int32, `tag` mod-65536 int16, `C_i` fp32, `E_i` int16; 24 B/slot on Qwen2.5-3B). CF-Phase: 22 B/head (44 B/slot on Qwen; adds `slot_pos_spread` $s_i$ int16 and 4#sym.times; FP16 `slot_r2_band` $r^2$). CF-Witness+Val: +18 B/head L0 residual bank ($J = 231$ at 4K; $J = 926$ at 16K), read out as $Q(V + R) - sum_(Q_i >= 0.05) Q_i r_i$ to avoid $[Q, M, d_h]$ materialization.],
    [Fixed stats / layer], [1,040 B/layer on Qwen2.5-3B Realloc / Witness / Witness+Val (`q_ema`, `v_rms2`, `beta_h`); 1,560 B/layer on CF-Phase and fixed-layout CF-Count (+`plane_shape` 512 B, `kappa_h` 8 B), scaling with $n_"kv"$ and $d_h$.],
    [Calibration & caps], [4 damped GN steps (diag $10^(-2)$, clamp $[#sym.minus;0.4, 0.4]$, EMA $max(0.35, 1/(c+1))$; $beta_h in [#sym.minus;1.5, 1.0]$, $kappa_h in [0, 1.5]$, $tau_"cap" = 6.0$, softplus $[#sym.minus;40, 40]$).],
    [Replay & CSR], [24-bit ring log (3 B/tok + 16 B); 64-tok left warm-up; $R_"max" = min(R_"cap", floor(M_"slot"^(1) slash 4), floor(0.75 M_"slot"^(0)))$ (256 at 4K, 384 at 16K); same-line $<= 64$ toks, max raw gap 3, significance filter at $>= 8$ sibling lines.],
    table.hline(stroke: table_outer),
  )
] <tab-hparams>

// ===== Appendix D =====
#pagebreak(weak: true)
= Appendix D: Related-Work Structural Matrix and TurboQuant Layer 0 Audit B

#figure(
  placement: none,
  kind: table,
  caption: [
    *Structural comparison of Context Folding against closest KV-cache compression methods* across seven comparison dimensions (plus method identifier). #sym.dagger;TurboQuant QJL is an inner-product correction, not cluster multiplicity; #sym.dagger.double;SelKV runs 1 full prefill pass plus a partial observation-window rerun.
  ],
)[
  #set text(size: 7.55pt)
  #set par(justify: false)
  #table(
    columns: (1.36fr, 0.72fr, 0.48fr, 0.98fr, 0.90fr, 0.75fr, 0.78fr, 0.80fr),
    inset: (x: 2.2pt, y: 2.7pt),
    align: (left, left, left, left, left, left, left, left),
    stroke: none,
    fill: (x, y) => if y in (7, 8) { table_highlight } else { none },
    table.hline(stroke: table_outer),
    table.header([*Method*], [*Q Vis.*], [*Passes*], [*Stored Rep.*], [*Mass Corr.*], [*Val Fit*], [*Ext. Arch.*], [*Peak Acct.*]),
    table.hline(stroke: table_header),
    [H2O / SnapKV @zhang2023h2o @li2024snapkv], [Aware/Blind], [1], [BF16 subset], [None], [None], [None], [Final KV],
    [KeyDiff @park2025keydiff], [Blind], [1], [BF16 subset], [None], [None], [None], [Final KV],
    [TurboQuant @zandieh2025turboquant], [Blind], [1], [Rot. $b$-bit all], [QJL IP#sym.dagger;], [None], [None], [Bit-rate],
    [KeepKV @tian2025keepkv], [Blind], [1], [Merged BF16], [Count $log n$], [Avg.], [Full KV], [Working KV],
    [SelKV @bouyahiaoui2026selkv], [Blind], [1+#sym.dagger.double;], [Soft-merged], [Prefill ratio], [Cos-gate], [None], [Final KV],
    [Attn. Matching @zweiger2026attentionmatching], [Blind], [Multi], [Orig. K; fit V/b], [Fitted $b$], [Least-sq.], [Fit arena], [Budgeted],
    [*CF-Count-Realloc*], [Blind], [1], [L0 BF16; Q4], [1D-GN $beta_h$], [None], [3 B/tok], [All-buffer],
    [*CF-Witness+Val*], [Blind], [1], [L0+18 B/head, Q4], [1D-GN $beta_h$], [L0 gated], [3 B/tok], [All-buffer],
    table.hline(stroke: table_outer),
  )
] <tab-relwork>

*Same-device RTX 3060 TurboQuant Layer 0 sensitivity (Audit B).* We compared `turboquant` and `turboquant_l0_bf16` on Qwen2.5-3B-Instruct at a 30% cap. Both used our $b = 3$ MSE quantizer without QJL inner-product correction and evicted no tokens (`ev=0`). We tested 2 diagnostic documents and 4 items per task on six-task RULER `val`. Isolated K/V relative L2 errors were similar in Layer 0 (0.2300 K / 0.1833 V) and Layers 1--35 (0.2308 / 0.1839). Yet Layer 0 scaled-logit MAE was 6.4#sym.times; as large (4.2771 vs. 0.6713 nats, p99 = 23.6742 vs. 3.2283 nats). Layer 0 relative output L2 error reached 1.2754. Keeping Layer 0 in BF16 raised the live footprint to 26.4--26.7% from 24.5--25.0% (+776 B/tok). It raised final-token logit cosine similarity from 0.0150 to 0.8191 and top-1 agreement with Full KV from 0/2 to 1/2. The six-task RULER mean rose from 0.000 to 0.600 (1.000 NIAH-S, 0.500 NIAH-MK, 0.400 VT, 0.450 CWE, 0.750 FWE, 0.500 QA). This test covers our MSE implementation on Qwen2.5-3B. Separate tests of K-only protection, V-only protection, and QJL residuals remain open.

// ===== Appendix E (shares page 15 cleanly with D) =====
= Appendix E: Exact Retained-Byte Formulas, Four-Tier Memory, and Audit D

For Qwen2.5-3B-Instruct ($L = 36, n_"kv" = 2, d_h = 128$), exact retained-state nominal capacity obeys
$
  B = B_"log" + sum_(ell=0)^35 [1024(48 + W) + 12 W + F_"stat" + M_ell (K_ell + D) + B_"res"^(ell)],
$
where $B_"log" = 3 N + 16$ when replay is enabled ($B_"log" = 0$ in no-replay arms, reallocating freed bytes into extra slots), $K_0 = 1024$, $K_(ell > 0) = 264$, $D = 44, F_"stat" = 1560$ for CF-Phase and fixed-layout CF-Count, $D = 24, F_"stat" = 1040$ for CF-Count-Realloc, CF-Witness, and CF-Witness+Val, and $B_"res"^(0) = 36 J$ solely for CF-Witness+Val (0 elsewhere). Against confirmatory target caps (`22,634,496 B` at 4K; `75,497,472 B` at 16K), nominal capacities are: CF-Phase `22,633,212 B` (416/1,445) and `75,488,704 B` (1,666/5,778); CF-Count-Realloc and CF-Witness `22,632,264 B` (425/1,547 = 21.584 MiB; pre-trim Audit D Realloc was 424/1,545 = 21.581 MiB) and `75,487,840 B` (1,698/6,181; no-replay rebudgeted 1,700/6,186); CF-Witness+Val `22,632,196 B` (417 + 231 res / 1,547 at 4K) and `75,488,688 B` (1,667 + 926 res / 6,181 at 16K). Shared process-level CSR router LUTs (`910,242 B` = 0.868 MiB) and method tables (`103,484 B` = 0.099 MiB; `103,996 B` for CF-Witness+Val) are reported separately as per-process static overhead; occupied runtime bytes never exceed nominal capacity.

*Four-tier memory ledger (RTX 3060, Qwen2.5-3B 4K, 15% cap).* The tiers of @fig-mem (Panel a) are non-additive, and Audit D used the pre-trim Realloc ledger above. *Tier 1 Retained State* is 21.581 MiB against 144.43 MiB for Full KV (6.69#sym.times;), reported beside *Process Static Overhead* (0.868 MiB CSR router LUTs + 0.099 MiB method tables). *Tier 2 Active + Snapshot* is 43.163 MiB when an optional post-document rollback snapshot is held (\~30% of 4K BF16 KV), plus CF-Phase per-layer FP32 decode assembly (3.053 MiB). *Tier 3 Compaction Scratch* is 29.219 MiB untiled at 4K for CF-Phase (24.57 MiB/tile at 16K). *Tier 4 Simultaneous Peak VRAM* is 6,179 MiB for Realloc and 6,246 MiB for Phase against 6,199 MiB for Full KV.

#figure(
  placement: none,
  kind: table,
  caption: [
    *Matched-workload Audit D prefix-reuse ledger on RTX 3060* (Qwen2.5-3B, 2 #sym.times; 4K `val` docs, 15% cap, identical questions $Q_0, dots, Q_(K-1)$ across Reuse, Fresh Re-Prefill, and Full-KV Reference, `max_new_tokens = 24`). Both CF arms achieved 16/16 (32/32 total) bit-exact final-prefill logits (`max diff = 0.0`) and tokens vs. fresh execution.
  ],
)[
  #set text(size: 7.55pt)
  #set par(justify: false)
  #table(
    columns: (1.22fr, auto, auto, auto, auto, auto, auto, auto),
    inset: (x: 3.0pt, y: 2.7pt),
    align: (left, right, right, right, right, right, right, right),
    stroke: none,
    table.hline(stroke: table_outer),
    table.header([*Method*], [*Build+Snap*], [*Restore*], [*K=1 TTFT*], [*K=2 TTFT*], [*K=4 TTFT*], [*K=8 TTFT (Spd)*], [*Peak VRAM*]),
    table.hline(stroke: table_header),
    [Full KV (fresh ref)], [—], [—], [1.95 s], [1.74 s], [1.64 s], [1.60 s (—)], [6,199.0 MiB],
    [CF-Phase (Reuse)], [9.05 s], [18.2 ms], [12.94 s], [8.64 s], [6.33 s], [5.44 s (*2.46#sym.times;*)], [6,245.6 MiB],
    [CF-Phase (Fresh)], [—], [—], [13.09 s], [13.12 s], [13.08 s], [13.37 s (1.00#sym.times;)], [6,245.6 MiB],
    [CF-Count-Realloc (Reuse)], [5.24 s], [25.8 ms], [8.95 s], [6.42 s], [5.20 s], [4.65 s (*1.98#sym.times;*)], [6,179.0 MiB],
    [CF-Count-Realloc (Fresh)], [—], [—], [8.62 s], [8.83 s], [8.95 s], [9.22 s (1.00#sym.times;)], [6,181.0 MiB],
    table.hline(stroke: table_outer),
  )
] <tab-audit-d>

// ===== Appendix F =====
#pagebreak(weak: true)
= Appendix F: `CF-ERNIE-Unified` Contract, Archive Guard, and `sm_121a` Kernels

*Contract separation, metric definitions, and pinned-archive formula.* In Section 5.4, `S` denotes configured concurrent session slots, `C` active concurrent requests in a wave, *Dec-Win* (`agg_decode_window`) aggregate decode-window tokens/s across active streams, *E2E* (`total_comp / wave_wall`) total completion tokens divided by full wave wall time (prefill included), and *Sum-Str.* the sum of per-stream decode rates. `CF-ERNIE-Unified` (`CTX_FOLD=5`, `MTP=5`, `REUSE=1`, live digest verification; 6 MLA layers, `page=256, span=16, window=2048, ring_cap=8192, sparse_cap=4096, sink=16, replay=256, v2_calib=0`) differs from the reference harness in five ways: online calibration is disabled, replay restores archived compressed MLA+FP8-indexer rows rather than re-encoding raw token IDs, routing matches raw token IDs, coordinates are 32-bit absolute, and storage is MLA-specific. For the 32K-archive baseline (`dd0a1f7`, `tape=32768`), the host pinned-memory guard obeys
$
  B_"archive" = S [T (6 (386 + 132) + 19) + 2 dot 6 dot 256 (386 + 132)],
$
requiring 1.551 GiB/Spark at `(T=32,768, S=16)`, 1.539 GiB at `(65,536, 8)`, 1.923 GiB at `(65,536, 10)`, and 2.308 GiB at `(65,536, 12)`. At `T=65,536`, the 2 GiB guard limits the baseline to `S=10`. Commit `dd0a1f7` passed CPU UBSan (`T1`--`T26`), Rust scheduler tests (110/110), GB10 GPU checks `G1`--`G14`, `compute-sanitizer memcheck` (0 errors), and `racecheck` (0 errors, 0 new warnings), verifying private-only collapsed CUDA Graph tables, live mutable hit-counter + `d_desc` TP=4 digests, and fail-closed survivor bounds. Pure-CF `ea91082` adds a 128K archive striped across 4 Sparks within the 2 GiB/Spark guard (recovery stops at 128K even at 262K configured context), TP-sharded compaction (`TP_SHARD_COMPACT=1`), and CoW/replay-pin commits (0 TP=4 rank divergences).

#figure(
  placement: none,
  kind: table,
  caption: [
    *Isolated single-GPU CUDA microbenchmarks* on Blackwell GB10 (`sm_121a`) and RTX 3060 (`sm_86`, CUDA 13.0.88; 0 spills, 0 sanitizer errors). *Cumul.* compares R3 median / worst-p95 ms vs. initial baselines; *Alt. R3* gives same-session 3#sym.times; alternating increment over R2; *Extra Mem* is calibration workspace in MiB/rank (`MiB/r`; 0 B off). Measures kernel headroom only, not end-to-end latency.
  ],
)[
  #set text(size: 7.55pt)
  #set par(justify: false)
  #table(
    columns: (1.20fr, auto, auto, auto, auto, auto, auto),
    inset: (x: 3.2pt, y: 2.6pt),
    align: (left, left, right, right, right, right, right),
    stroke: none,
    table.hline(stroke: table_outer),
    table.header([*Track / Kernel Shape*], [*GPU*], [*Init. Base*], [*R3 Opt.*], [*Cumul.*], [*Alt. R3*], [*Extra Mem*]),
    table.hline(stroke: table_header),
    [Compaction 6L `4352->4096` (unif)], [GB10 `sm_121a`], [8.77 / 9.37 ms], [*2.43 / 2.97 ms*], [*3.61#sym.times;*], [1.61#sym.times;], [0 B],
    [Compaction 6L `8449->8193` (unif)], [GB10 `sm_121a`], [51.68 / 52.22 ms], [*8.80 / 9.30 ms*], [*5.88#sym.times;*], [1.52#sym.times;], [0 B],
    [Compaction 6L `4352->4096` (unif)], [RTX 3060], [14.89 / 15.40 ms], [4.80 / 4.87 ms], [3.10#sym.times;], [1.43#sym.times;], [0 B],
    [GN Calib 4-step `nonzero_clean`], [GB10 `sm_121a`], [14.32 ms/L], [*1.02 / 1.17 ms/L*], [*14.06#sym.times;*], [1.59#sym.times;], [10.66 MiB/r],
    [GN Calib 4-step `fallback_rep`], [GB10 `sm_121a`], [30.63 ms/L], [*1.95 / 2.03 ms/L*], [*15.74#sym.times;*], [1.01#sym.times;], [10.66 MiB/r],
    table.hline(stroke: table_outer),
  )
] <tab-kernels>

// ===== Appendix G (shares page 16 cleanly with F) =====
= Appendix G: Frozen `confirm_v08` Manifest Digests and Resampling Provenance

All confirmatory runs evaluated the verified $N = 64$/task tier specified in the frozen protocol manifest (default tier $N = 128$/task; zero prior compressed-model evaluations; launch runner fixed to tier 64 before running any confirmatory arm). The dedicated source registry holds 218 Multi-Doc QA articles, 219 RULER QA articles, and 136 16K WikiText documents, with matched target/distractor formatting and fixed 16K boilerplate; an FWE-only Full-KV smoke check ($N = 4$/length, zero compressed-arm inspection) scored 0.917 at 4K and 1.000 at 16K. Primary inference pairs exact item fingerprints across arms with 100,000 paired stratified bootstrap resamples (`seed=20261212`) for 95% CIs, 100,000 two-sided Monte Carlo sign flips (`seed=20261212+17`; plus-one floor 1/100,001, min Holm $p_"holm" = 0.00006$), Holm-Bonferroni across H1--H6 ($alpha = 0.05$), and 25,000 draws for leave-one-task-out checks.

#figure(
  placement: none,
  kind: table,
  caption: [
    *SHA-256 provenance digests* locking the frozen `confirm_v08` protocol manifest, source registry, and all four canonical item-ID-sorted $N = 64$/task evaluation sets.
  ],
)[
  #set text(size: 7.55pt)
  #set par(justify: false)
  #let sha2(s) = [#raw(s.slice(0, 32))\ #raw(s.slice(32))]
  #table(
    columns: (1fr, auto, 172pt),
    inset: (x: 3.4pt, y: 2.5pt),
    align: (left, right, left),
    stroke: none,
    fill: (_, y) => if y > 0 and calc.even(y) { soft_bg } else { none },
    table.hline(stroke: table_outer),
    table.header([*Artifact / Split*], [*Items*], [*SHA-256 Digest (64 hex chars, 2 lines)*]),
    table.hline(stroke: table_header),
    [Frozen Protocol Manifest], [—], sha2(ev.phase_c_manifest_digests.manifest_sha256),
    [Source Registry (`source_registry.json`)], [573 docs], sha2(ev.phase_c_manifest_digests.source_registry_sha256),
    [Qwen2.5-3B 4K Core-5], [320], sha2(ev.phase_c_manifest_digests.qwen_4k_core5),
    [Qwen2.5-3B 16K Core-5], [320], sha2(ev.phase_c_manifest_digests.qwen_16k_core5),
    [Qwen2.5-3B 16K RULER-6], [384], sha2(ev.phase_c_manifest_digests.qwen_16k_ruler6),
    [SmolLM2-1.7B 4K Core-5], [320], sha2(ev.phase_c_manifest_digests.smollm2_4k_core5),
    table.hline(stroke: table_outer),
  )
] <tab-digests>

Figure 1 is drawn from specifications; `data/phase_c_results.json` and `data/locked_evidence.json` supply Figures 2--5, Tables 1--4, 7, and 9, and Audits A, B, and D. Code, frozen manifests, harnesses, and companion logs/scripts (descriptive RULER and Appendices A, F) are ready for release.
