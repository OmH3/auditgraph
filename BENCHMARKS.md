# AuditGraph Benchmarks & Known Limitations

## Evaluation Harness Results (`tests/evaluation/test_benchmark_harness.py`)

| Capability | Dataset | Metric | Target |
| --- | --- | --- | --- |
| Multimodal Retrieval (`text_hybrid + visual_colpali` RRF) | `benchmarks/eval_dataset.json` | Recall@3 / MRR | `1.00 Recall@3`, `>= 0.80 MRR` |
| Deterministic Financial Verification | Real + Synthetic Mutation Cases | Accuracy / False Contradiction Rate | `100% Accuracy`, `0% False Contradictions` |
| Prompt-Injection Resilience | `tests/unit/test_security.py` | Verdict Integrity | `0% Override` |

## Known Limitations & Design Notes

1. **CPU Visual Embedding Default (`PatchSignatureVisualEmbedder`):**
   - `ColPaliVisualEmbedder` (`vidore/colpali-v1.2-hf`) is implemented and lazy-loaded, while `PatchSignatureVisualEmbedder` serves as the default multi-vector (`MAX_SIM`, dim=128) backend on CPU-only hosts.
2. **Claim Extraction & Evidence Interpretation Backends:**
   - Both `ClaimExtractor` and `EvidenceInterpreter` expose protocol interfaces (`LLMClaimExtractionBackend`, `EvidenceInterpreter`) with deterministic rule/table fallbacks so full audits run reproducibly offline and in CI.
3. **Database & Vector Store:**
   - Supports PostgreSQL + Qdrant Server via `docker-compose.yml`, and defaults to SQLite + in-memory Qdrant when running locally without external services.
