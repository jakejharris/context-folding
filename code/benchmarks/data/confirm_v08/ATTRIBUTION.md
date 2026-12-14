# Packaged `confirm_v08` Confirmatory Corpora Attribution

The three public `confirm_v08` confirmatory datasets packaged in this directory are derived from third-party open-access datasets and retain their respective upstream licenses (not PolyForm Noncommercial 1.0.0). Full provenance and 0% overlap verification records are locked in `source_registry.json` (SHA-256 `74d8b5378f3d0408a6bdca0c7aa036f9f1650c012e1c8b2d633946874b521f14`).

## 1. `long_qa_confirm_v08.json.gz`

- **Upstream Source:** `huggingface:rajpurkar/squad` (`split=train`, disjoint half A; 218 unique articles, 872 distractor passages)
- **License:** CC BY-SA 4.0 (SQuAD v1.1, Rajpurkar et al., EMNLP 2016; Wikipedia source text CC BY-SA)
- **Checksums:**
  - `long_qa_confirm_v08.json.gz` (371,725 bytes) SHA-256: `c3c7e7bf96ef254c819e4e0bb316f924c74a981bc68d15679a10047d0a45bb19`
  - Uncompressed raw JSON (989,426 bytes) SHA-256: `b5a45badbe70a0068eda459cb697379ba2f4ada5f8d06dd44068c05f22346ee5`

## 2. `ruler_qa_confirm_v08.json.gz`

- **Upstream Source:** `huggingface:rajpurkar/squad` (`split=train`, disjoint half B; 219 unique articles, 9,371 paragraphs)
- **License:** CC BY-SA 4.0 (SQuAD v1.1, Rajpurkar et al., EMNLP 2016; Wikipedia source text CC BY-SA)
- **Checksums:**
  - `ruler_qa_confirm_v08.json.gz` (2,559,986 bytes) SHA-256: `f0e97a64ee46ef25113c0870be1a30a3511fc3ce7b38d394ec9952ff468e838a`
  - Uncompressed raw JSON (7,128,434 bytes) SHA-256: `cabc364ab2f803edb091c5bed1d626de196cd993f5c425a22f080840108d0279`

## 3. `long_ppl_confirm_v08.jsonl.gz`

- **Upstream Source:** `huggingface:Salesforce/wikitext` (`wikitext-103-raw-v1`; 136 long documents from 680 unique Wikipedia articles)
- **License:** CC BY-SA 3.0 (WikiText-103, Merity et al., ICLR 2017; Wikipedia source text CC BY-SA 3.0)
- **Checksums:**
  - `long_ppl_confirm_v08.jsonl.gz` (4,402,387 bytes) SHA-256: `88a8d129346991054643775675f780808c63b9c039f0dfca04088d598393f7f7`
  - Uncompressed raw JSONL (12,165,053 bytes) SHA-256: `df2d21c775477a4c6bbcbce0b213c60a3d95795c9ff0c61882d000f1732def41`

## 4. Withheld File (`haystack_confirm_v08.json.gz`)

`haystack_confirm_v08.json.gz` is intentionally excluded from the public archive because 131 of its 511 distractor paragraphs were excerpted from private internal workspace documents. Its locked SHA-256 digests (`gz_sha256`: `f613f6de4219e328ae34ce3ff01d6dbfb58fc128d13d3134a6b9f574c1932203`; `raw_sha256`: `8d6ecdf753d3bccb91e846be4f3f5e17484ebc7a4f0cb8141db1bb5eb67181d6`) remain recorded in `source_registry.json` and `results_v08_track1/PHASE_C_PROTOCOL_MANIFEST.json`.

## Upstream Citations

> Pranav Rajpurkar, Jian Zhang, Konstantin Lopyrev, and Percy Liang. 2016. *SQuAD: 100,000+ Questions for Machine Comprehension of Text.* EMNLP 2016.

> Stephen Merity, Caiming Xiong, James Bradbury, and Richard Socher. 2017. *Pointer Sentinel Mixture Models.* ICLR 2017.
