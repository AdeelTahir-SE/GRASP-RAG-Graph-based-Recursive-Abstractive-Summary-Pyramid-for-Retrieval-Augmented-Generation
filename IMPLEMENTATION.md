# GRASP implementation (second approach: GNN + decoder)

**GRASP**: Graph-based Recursive Abstractive Summary Pyramid. This implements the design in `README.md`.

## Layout

| File | Stage |
|---|---|
| `grasp/segment.py` | 1. Text → paragraph nodes (long ones split by sentence) |
| `grasp/encoder.py` | 2. all-MiniLM-L6-v2, frozen → 384-d |
| `grasp/graph.py` | 3. Typed edges: self, prev, next, 5-NN similarity |
| `grasp/gnn.py` | 4. Relational GAT, 3 layers × 8 heads, residual + LayerNorm (plain PyTorch) |
| `grasp/boundary.py` | 5. Boundary MLP + exact DP grouping (2–6 children, ≤1000 tokens, no stray singletons) |
| `grasp/decoder.py` | 6. BART-base + attention pool + 384 → 8×768 prefix |
| `grasp/pipeline.py` | Inference loop → `HierarchicalGraph` (JSON: id, level, text, children, parent) |
| `grasp/data.py` | arXiv loading (streamed), summary + boundary examples |
| `grasp/train.py` | Stages a, b, c1, c2 |
| `grasp/evaluate.py` | Boundary F1 / WindowDiff / Pk, ROUGE, BERTScore, NLI consistency, ablations |
| `configs/colab.yaml` | Full GPU run; checkpoints to Google Drive |
| `configs/smoke.yaml` | 5 steps per stage, to check everything runs |
| `colab/train_grasp.ipynb` | The Colab notebook |
| `tests/` | 25 tests with tiny random models (no downloads) |

## Training on Colab

1. Copy this folder to **My Drive** as `Graph-RAG-Research` (or sync it with Google Drive for desktop).
2. Open `colab/train_grasp.ipynb` in Colab and set the runtime to GPU.
3. Run the cells: tests → smoke run → stage a → stage b → stages c1+c2 → evaluation.

Checkpoints land in `My Drive/Graph-RAG-Research/checkpoints/` (`stage_a`, `stage_b`, `stage_c1`, `stage_c2`, `final`). Each stage starts from the previous one, so a disconnect only costs the current stage.

Approximate sizes: each checkpoint is about 560 MB, mostly BART.

## Commands

```
python scripts/train.py --config configs/colab.yaml --stages a
python scripts/train.py --config configs/colab.yaml --stages b --init <ckpt>/stage_a
python scripts/train.py --config configs/colab.yaml --stages c1 c2 --init <ckpt>/stage_b
python scripts/evaluate.py --checkpoint <ckpt>/final --ablations full no_prefix no_sim_edges fixed_grouping
python scripts/run_pipeline.py doc.txt --checkpoint <ckpt>/final --out tree.json
```

Override any config value with `--set`, e.g. `--set train.stage_a_steps=2000 data.train_docs=5000`.

## Design notes and deviations

- **Boundary labels are synthetic by default.** The arXiv datasets on the Hub don't record which paragraph belongs to which section. Stage b therefore trains on Choi-style documents: runs of consecutive paragraphs either from distant parts of one paper (section-like jumps) or from different papers. For real section breaks, give a JSONL of Markdown documents (`{"text": "# Intro\n..."}`) and set `data.boundary_source: markdown`, `data.boundary_path: ...`.
- **Grouping is an exact dynamic programme**, not thresholding: it picks the most probable segmentation under the size and token rules, so leftover single nodes are merged automatically. If a level can't shrink (every node too long), nodes are paired, and `max_levels` forces a final root.
- **Only the root has a reference summary** (the abstract). Stages a and c train the decoder on body → abstract; lower levels reuse the same decoder on shorter inputs.
- **Stage c1** trains only the pool and projection (BART and GNN frozen). **Stage c2** trains everything with `L_summary + λ·L_boundary` (λ = 0.5). The summary loss reaches the GNN only through the prefix, as in the README.
- **Ablations in `evaluate.py` switch components off at inference.** For a clean ablation, also train with the flag, e.g. `--set decoder.use_prefix=false`.
- **Mixed precision** uses bf16 where the GPU supports it, otherwise fp16 with a gradient scaler (T4).
