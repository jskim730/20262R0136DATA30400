# Contriever MaxSim fine-tuning: experiment design

> A development-time record. Commands and `src/`/`scripts/` paths refer to the pre-cleanup layout (commit `5d73d4f`); linked files that no longer exist are in that history. For current usage, follow the [reproduction guide](reproduction.md).

## Data and split

- Uses the 50,000 products and 20,000 labeled queries in `data/processed/contriever`. Each query has five reviews and one gold product. Product input in training and evaluation uses the existing `product_text` order: `title`, `store`, `features`, `description`.
- `category_hierarchy.stratified_split` is used on the full 4-level category path. In canonical query order, seed 42 fixes 18,000 train and 2,000 validation queries. Gold product IDs are unique overall, and all 500 paths appear on both sides. For every query, at least 17 other training products share exactly the same path.
- The 2,000 validation gold products are excluded from every training negative pool. Evaluation searches all 50,000 products. Validation reviews and labels are not used in training or mining. Product category labels come only from the gold IDs of train queries. No category label is added to product or review input.
- This split's train contains 3,586 of the earlier fold-0 outer 4,000. The comparisons here are evaluated on the new 2,000-query validation set.

Verified processed manifest SHA-256: `54b9edcb86841f91041735607b00fb94bf9a1981da738ec775143ff9afcb1e26`. Split SHA-256: `f9f603d34b0efa778d700d5721670f449406a72f7fcd47d9150c7e392cfbb756`, computed over `json.dumps(split, sort_keys=True, separators=(',', ':')).encode()`.

## Model and scoring

Starts from the same `facebook/contriever-msmarco` revision `abe8c1493371369031bcb1e02acb754cf4e162fa` as the frozen evaluation. Query and doc share the BERT backbone, the LoRA adapter and a bias-free `768 → 128` token projection. The five reviews are encoded separately and each product once. No E5 prefix or ColBERT query-expansion tokens are added. [Contriever repository](https://github.com/facebookresearch/contriever), [Contriever MS MARCO checkpoint](https://huggingface.co/facebook/contriever-msmarco)

Starting limits are 192 tokens per review and 384 per product. Measured WordPiece lengths exceed these for 10.51% of the 100,000 reviews and 25.44% of the 50,000 products. Limits include special tokens. Padding and the boundary tokens added by the tokenizer are excluded from token scores and CE pooling; punctuation and `[UNK]` from the text are included. An input with no content tokens after preprocessing is guaranteed one valid token, and such cases are counted.

The score of review $r$ and product $d$ uses cosine between L2-normalised 128-dimensional tokens: take the maximum over product tokens and average over valid review tokens. Per product, the three highest of the five review scores are averaged. Averaging over review tokens reduces the chance that a long review enters the Top-3 merely through the size of its sum. This is a project variant of ColBERT that divides ColBERT's sum by length and aggregates five separately encoded reviews. [ColBERT paper](https://arxiv.org/abs/2004.12832), earlier E5 MaxSim experiment (`docs/MaxSim_Colab.md`, removed)

$$m(r,d)=\frac{1}{|r|}\sum_{i\in r}\max_{j\in d}(z_{ri}^{\top}z_{dj}),\qquad S(q,d)=\operatorname{mean}\big(\operatorname{Top3}_{r\in q} m(r,d)\big).$$

Token tensors are query `[B,5,Lq,128]` and product `[U,Ld,128]`, where `U` is the number of unique candidate products in the microbatch. After mapping candidate indices, scores go `[B,8,5] → [B,8]`, with the gold in column 0 of each row. Product padding is masked to `-inf` before the max, and review padding is removed from both the sum and the denominator of the mean. Normalisation, mean reduction and the loss are computed in FP32; GPU matmuls follow the runtime precision. The existing `maxsim_scores`, `top3_reviews` and `listwise_loss` can be reused in the training path (then `src/review_matching/maxsim.py` and `lora_model.py`).

## Category path CE for query and doc

The query head takes `[B,768]`: the backbone hidden state masked-mean pooled per review, then averaged over the five reviews with equal weight. The doc head takes the gold product's masked mean `[B,768]`. Each head computes a 4-level conditional category CE: at each level a softmax over the children of the gold parent, with the four CEs averaged. Query and gold doc use the same gold path. If per-product classification scores are needed, the conditional log-probabilities along each path are summed into a full-path score. (Implementation then in `src/review_matching/category_hierarchy.py`.)

$$\mathcal L=\operatorname{CE}(S/\tau,0)+0.1\,\mathcal L_{q,\mathrm{path}}+0.1\,\mathcal L_{d^+,\mathrm{path}},\qquad \tau=0.05.$$

All three losses apply from the first update. The ranking loss back-propagates through the MaxSim projection and the shared LoRA, and the two category losses through their heads and the shared LoRA. Gradients of the backbone hidden state are kept when computing the category losses. All five reviews contribute to the query CE, regardless of the ranking's Top-3. The product CE applies to the one gold product per query, so the label coverage of the negative pool or stage-specific composition cannot change the CE's sample weights. Final retrieval ranks use MaxSim.

## Negative curriculum

The listwise ranking CE uses one gold and seven distinct negatives; this size is fixed across arms and stages. Only explicit negatives are used at first, and gradient accumulation only sets the optimizer batch size.

| Epoch | Random | BM25 | Global dense or MaxSim | Exact same path |
| --- | ---: | --- | --- | --- |
| 1–2 | 4 | 3, BM25 ranks 31–100 | 0 | 0 |
| 3–4 | 2 | 2, BM25 ranks 1–30 | 3, frozen Contriever pooled ranks 11–100 | 0 |
| 5–6, 7–8 if extended | 1 | 1, BM25 ranks 1–30 | 2, global top 20 re-ranked by epoch-4 MaxSim | 3, top 10 same-path by epoch-4 MaxSim |

- Stage 2 dense ranks are produced the frozen-Contriever way: per-review masked mean, raw dot product, Top-3 aggregation per candidate. The Stage 3 global pool is the union of the frozen dense Top-100 and BM25 Top-100, rescored with MaxSim by the epoch-4 checkpoint. The same-path pool first gathers every other training product on the query's path and scores them with the same checkpoint. A pool built at a stage boundary is fixed for that stage.
- The gold and validation gold products are removed, and negatives are drawn without duplicates in the order same path → global → BM25 → random. Within each pool, sampling without replacement is reproducible from seed, epoch and canonical query row. When duplicates or filters leave a quota short, it is filled from the next saved ranks of the same source and the fallback count is recorded. Random draws uniformly from eligible catalog products. The same-path count in the table is an explicit quota; other pools may also yield same-path products.
- A fixed train probe and the same checkpoint score the candidates of all three stages. The median and quantiles of `gold score − negative score`, the share of negatives above the gold, the actual same-path share and deduplication counts are recorded to confirm that difficulty rises by stage. High-scoring candidates with other product IDs are checked as potential false negatives.
- The existing BM25 Top-100 cache matched on input SHA-256, query/catalog ID order and result-array hashes. After removing validation golds and each query's own gold, at least 85 remain per train query, and at least 58 within the original ranks 31–100. Dense and MaxSim pools are rebuilt for this split and checkpoint.

## Running and evaluation

- Starting settings: LoRA `r=8`, `alpha=16`, `dropout=0.05` on BERT attention `query` and `value`. LoRA LR `2e-5`, projection and both category heads LR `3e-4`, effective batch 32, GPU microbatch 1, gradient checkpointing. `auto` selects FP32 on TITAN Xp, FP16 autocast with GradScaler on T4, and BF16 on GPUs that support it. The scheduler is set for 8 epochs from the start, and the default run stops at 6; `--resume --until-epoch 8` continues. Training state and mining pools are recorded in the run directory.
- The smoke run uses part of the real data and runs 2 updates in each curriculum stage. Each of the three losses is back-propagated separately to confirm gradients reach the category heads, the shared LoRA and the token projection. On CUDA it also runs forward/backward with five maximum-length reviews and eight products to record training peak VRAM.
- Exact MaxSim ranks over all 50,000 products are computed for the 2,000 validation queries. `best.pt` is the checkpoint with the highest **Candidate Recall@K** for the number of candidates `K` passed to the cross-encoder. Following the cross-encoder design, `K=200` is the default; ties go to the higher retriever Recall@10, then to the checkpoint saved first. `last.pt` holds the latest training state. (Cross-encoder design: `docs/Cross_encoder_reranker` design document, removed.)
- Default evaluation epochs are 2, 4, 5 and 6, plus 7 and 8 if extended. Each evaluation saves the checkpoint, per-query validation gold ranks, and Top-300 product rows and scores; `catalog_ids.json` maps product rows to IDs. Evaluation disables dropout and re-encodes products and reviews with each checkpoint. Product score ties are broken by catalog row order. The padded FP16 product-token cache for CUDA evaluation peaks at about 4.58 GiB; `--catalog-device cpu` keeps it in host RAM and sends it to the GPU in blocks.
- With a cross-encoder attached, only the real Top-K candidates are reranked, and queries whose gold is missing from the candidates count as failures, so final Recall@10 is computed over the whole validation set. Candidate Recall@K is therefore the ceiling on final Recall@10 for that candidate set.
- First, frozen Contriever pooled is re-evaluated on the same validation set; frozen evaluation and dense mining also use 192 review tokens and 384 product tokens. Follow-up controls can measure the doc CE's contribution with `λ_doc=0`, MaxSim's contribution against mean-vector cosine with the same projection, and the curriculum order's contribution by mixing the same three stages' candidates in every epoch.

## Running on the school server

Upload `contriever_maxsim_server_12gb.zip` to the server and unzip it into a new folder. The ZIP contains the code, the source and processed catalog/train_gold needed for training, and the BM25 Top-100 cache. The first run downloads the [public Contriever weights](https://huggingface.co/facebook/contriever-msmarco/tree/main) into `cache/huggingface`. To reuse an existing Hugging Face cache, point the config's `cache_dir` at it.

```bash
unzip contriever_maxsim_server_12gb.zip -d contriever_maxsim
cd contriever_maxsim

# Activate an environment with CUDA PyTorch 2.6 or later first.
python -m pip install -r environment/requirements-lora.txt
python scripts/contriever_maxsim_server.py --check-data
nvidia-smi --query-gpu=index,uuid,name,memory.used,memory.free --format=csv
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv
```

If GPU 0 on `aikusrv04` is free, use the UUID below; otherwise substitute a free GPU's UUID. When creating a new CUDA environment, PyTorch 2.7.1 cu118, whose CUDA forward/backward was confirmed on the existing TITAN Xp, can be installed separately. [PyTorch install commands](https://pytorch.org/get-started/previous-versions/)

```bash
# Install in a separate environment if needed
# python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu118
export CUDA_VISIBLE_DEVICES=GPU-19207dd8-4879-2d42-3da7-bf9f92de9c74
python -u scripts/contriever_maxsim_server.py --smoke --run-id contriever_smoke
```

Check training peak VRAM in the smoke run's `smoke_max_length`. To leave VRAM headroom for the full evaluation cache, add `--catalog-device cpu` to the main run; it keeps the same FP16 cache in RAM. Full evaluation and mining take time, so run the following in a tmux session.

```bash
set -o pipefail
python -u scripts/contriever_maxsim_server.py --run-id contriever_maxsim_v1 \
  2>&1 | tee contriever_maxsim_v1.log
cat runs/contriever_maxsim_v1/summary.json
```

To resume after an interruption, add `--resume` with the same run ID. To extend to 8 epochs after checking the 6-epoch results, run the command below. `best.pt` holds the LoRA, projection and both category heads; `last.pt` also holds the optimizer, scheduler, scaler, RNG state and progress needed to resume.

```bash
python -u scripts/contriever_maxsim_server.py --run-id contriever_maxsim_v1 \
  --resume --until-epoch 8 2>&1 | tee -a contriever_maxsim_v1.log
```

Data and split were verified locally, and a CPU smoke run with a small BERT confirmed training, mining, evaluation and checkpoint saving through all three stages. The real Contriever checkpoint and peak VRAM on a 12 GB GPU are confirmed by the server smoke run.
