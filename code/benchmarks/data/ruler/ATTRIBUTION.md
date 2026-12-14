# Packaged RULER QA Source Data Attribution

- **File:** `squad-dev-v2.0.json.gz`
- **Source Dataset:** Stanford Question Answering Dataset (SQuAD) v2.0 development set (`dev-v2.0.json`)
- **Upstream URL:** https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json
- **Pinned RULER Reference:** `NVIDIA/RULER` commit `c3f5e3b4f87f97e048793bb510a3a6b19a46bf3a` (`scripts/data/synthetic/json/download_qa_dataset.sh`, `scripts/data/synthetic/qa.py`)
- **License:** CC BY-SA 4.0 (SQuAD 2.0, Rajpurkar, Jia, and Liang, ACL 2018; Wikipedia source text CC BY-SA)
- **Citation:**
  > Pranav Rajpurkar, Robin Jia, and Percy Liang. 2018. *Know What You Don't Know: Unanswerable Questions for SQuAD.* ACL 2018.
  > Cheng-Ping Hsieh, Simeng Sun, Samuel Kriman, Shantanu Acharya, Dima Rekesh, Fei Jia, Yang Zhang, and Boris Ginsburg. 2024. *RULER: What's the Real Context Size of Your Long-Context Language Models?* COLM 2024.
- **Checksums:**
  - `squad-dev-v2.0.json` (uncompressed, 4,370,528 bytes) SHA-256:
    `80a5225e94905956a6446d296ca1093975c4d3b3260f1d6c8f68bc2ab77182d8`
  - `squad-dev-v2.0.json.gz` (gzip -9, mtime=0, 772,961 bytes) SHA-256:
    `8d2cb6661a4c665eff17f0aaa4b023dcbdda8e2156f779d8b3dc6ef841e7f32d`
- **Split Partitioning:**
  All 35 source articles in `dev-v2.0.json` are deterministically partitioned by article index (`idx % 3`) into `val` (12 articles), `test` (12 articles), and `blind_test` (11 articles) *before* selecting evidence or distractor paragraphs, ensuring zero cross-split article, paragraph, question, or 24-word shingle overlap.
