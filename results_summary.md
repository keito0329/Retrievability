# Search-Explainability Analysis: Results Summary

> **更新**: Normalized Search Gate の official main result を
> **current reviewer-safe implementation の validation-selected `normalized_search_gate` を official test に一度だけ評価した行** に固定。
> GLoSS-BM25 / GLoSS-Dense も `filter_seen=True` で再評価済みのため、本文の主性能表は unified protocol に統一する。

---

## 評価プロトコル

| プロトコル | 対象モデル | filter_seen | 本文での扱い |
|-----------|-----------|:-----------:|------|
| unified idrec-style | SASRec, BSARec, LIS-{BM25,Dense}, GLoSS-{1b,8b}-{BM25,Dense}, Normalized Search Gate | **True** | **主結果** |
| legacy HF | 旧 GLoSS / 旧 LIS-Dense analysis | **False** | 参考・付録候補。主表からは外す |

> ユーザー・テスト正解アイテム（ASIN）は両プロトコルで **100% 一致**。
> 旧 HF 結果との cross-protocol 比較は confounded なので、本文の主張は下の unified protocol 表を使う。

---

## メインパフォーマンス (Recall@5 / NDCG@5, unified protocol)

> 全モデル `filter_seen=True`。Normalized Search Gate は validation-selected main result。
> GLoSS-Dense は `src.gloss.idrec.evaluate_gloss_dense_filtered` による filter_seen=True 再評価。
> 詳細 CSV: `outputs/search_explainability/summary/unified_protocol_main_results.csv`

| Model | Beauty R@5 | N@5 | Toys R@5 | N@5 | Sports R@5 | N@5 |
|-------|----------:|----:|---------:|----:|-----------:|----:|
| SASRec          | 3.14% | 1.97% | 4.17% | 2.88% | 2.04% | 1.39% |
| BSARec          | 7.01% | 5.01% | 7.90% | 5.71% | 4.12% | 2.87% |
| Normalized Search Gate (BSARec base) | **7.87%** | **5.44%** | **9.25%** | **6.52%** | **4.77%** | **3.24%** |
| Normalized Search Gate (SASRec base) | 6.04% | 4.28% | 7.80% | 5.42% | 3.33% | 2.29% |
| LIS-BM25        | 5.00% | 3.67% | 6.37% | 4.36% | 2.46% | 1.71% |
| LIS-Dense (e5s) | 4.79% | 3.49% | 6.59% | 4.66% | 2.51% | 1.74% |
| GLoSS-1b-BM25   | 4.70% | 2.97% | 6.65% | 4.24% | 2.33% | 1.49% |
| GLoSS-8b-BM25   | 6.35% | 4.09% | 7.40% | 4.66% | 3.40% | 2.12% |
| GLoSS-1b-Dense  | 5.14% | 3.25% | 7.38% | 4.67% | 2.58% | 1.64% |
| GLoSS-8b-Dense  | 7.13% | 4.43% | 8.35% | 5.24% | 3.81% | 2.31% |

### Legacy HF protocol（filter_seen=False, 参考）

| Model | Beauty R@5 | N@5 | Toys R@5 | N@5 | Sports R@5 | N@5 |
|-------|----------:|----:|---------:|----:|-----------:|----:|
| GLoSS-1b-BM25   | 4.55% | 2.70% | 6.38% | 3.91% | 2.27% | 1.36% |
| GLoSS-8b-BM25   | 6.81% | 4.23% | 7.88% | 4.74% | 3.63% | 2.19% |
| GLoSS-1b-Dense  | 4.56% | 2.97% | 6.77% | 4.41% | 2.26% | 1.45% |
| GLoSS-8b-Dense  | 6.81% | 4.42% | 7.96% | 5.29% | 3.64% | 2.38% |
| LIS-BM25 (HF)   | 4.38% | 2.35% | 5.36% | 2.76% | 2.15% | 1.13% |
| LIS-Dense (e5s) | 4.18% | 2.24% | 5.53% | 2.88% | 2.12% | 1.12% |

> 旧 HF 結果は再現性確認用に残すが、本文の主性能比較には使わない。

---

## RQ1: SearchExplainableHitRate (SEHR@5)

> `SEHR@K(M, S) = |Hit@K(M) ∩ Hit@K(S)| / |Hit@K(M)|`
> target ASIN は unified protocol と legacy HF protocol で一致するが、本文では原則 unified protocol の性能表と分けて解釈する。

### 全モデル × 全 search definitions（K=5）

| Model | Dataset | BM25-pos1 | Dense-pos1 | BM25∪Dense | oracle(pos1–5) | historical |
|-------|---------|----------:|-----------:|-----------:|---------------:|-----------:|
| GLoSS-1b-BM25  | beauty | 36.6% | 32.9% | 39.4% | 50.1% | 52.2% |
| GLoSS-1b-BM25  | toys   | 47.3% | 44.9% | 54.5% | 61.1% | 61.9% |
| GLoSS-1b-BM25  | sports | 28.0% | 24.5% | 31.2% | 41.2% | 43.3% |
| GLoSS-8b-BM25  | beauty | 35.7% | 31.4% | 38.4% | 47.9% | 50.5% |
| GLoSS-8b-BM25  | toys   | 42.1% | 39.9% | 49.2% | 54.6% | 55.2% |
| GLoSS-8b-BM25  | sports | 22.4% | 19.9% | 24.9% | 33.1% | 34.7% |
| GLoSS-1b-Dense | beauty | 36.7% | 32.9% | 39.5% | 50.2% | 52.3% |
| GLoSS-1b-Dense | toys   | 44.2% | 41.7% | 51.5% | 58.3% | 59.1% |
| GLoSS-1b-Dense | sports | 27.7% | 24.3% | 31.1% | 40.6% | 42.9% |
| GLoSS-8b-Dense | beauty | 35.8% | 31.5% | 38.5% | 48.1% | 50.6% |
| GLoSS-8b-Dense | toys   | 42.1% | 39.7% | 49.3% | 54.9% | 55.4% |
| GLoSS-8b-Dense | sports | 22.6% | 19.9% | 25.2% | 33.3% | 34.8% |
| BSARec         | beauty | 27.7% | —     | —     | 35.5% | 38.2% |
| BSARec         | toys   | 37.9% | —     | —     | 46.7% | 47.2% |
| BSARec         | sports | 16.8% | —     | —     | 23.0% | 25.8% |
| SASRec         | beauty | 25.6% | —     | —     | 31.9% | 35.6% |
| SASRec         | toys   | 41.2% | —     | —     | 48.0% | 48.5% |
| SASRec         | sports | 16.7% | —     | —     | 21.3% | 24.9% |

### 発見 1: BM25-LIS > Dense-LIS（SEHR）

BM25-pos1 の SEHR は Dense-pos1 を **3〜4pp** 上回る（beauty: 35.7% vs 31.4%）。
BM25∪Dense 合算で BM25 単独より **+2〜5pp** — 補完的だが弱い。

### 発見 2: GLoSS-BM25 ≈ GLoSS-Dense（SEHR はほぼ同一）

| 比較 | beauty | toys | sports |
|-----|-------:|-----:|-------:|
| GLoSS-1b-BM25 vs GLoSS-1b-Dense（BM25-pos1 SEHR） | 36.6% vs 36.7% | 47.3% vs 44.2% | 28.0% vs 27.7% |
| GLoSS-8b-BM25 vs GLoSS-8b-Dense（BM25-pos1 SEHR） | 35.7% vs 35.8% | 42.1% vs 42.1% | 22.4% vs 22.6% |

→ retriever（BM25 vs Dense）の違いが SEHR にほぼ影響しない（差 ≤ 0.1〜3.1pp）。
→ **search-explainability は LLM の query generation に支配され、retriever の種類には依存しない。**

---

## RQ2: Position-wise Anchor Curve (BM25, K=5)

| Anchor | Beauty | Toys | Sports |
|--------|-------:|-----:|-------:|
| pos-1 (last item) ← 標準 LIS | 4.83% | 5.99% | 2.42% |
| pos-2             | 2.33% | 3.45% | 1.21% |
| pos-3             | 1.85% | 2.25% | 1.02% |
| pos-4             | 1.56% | 1.84% | 0.78% |
| pos-5             | 1.23% | 1.45% | 0.57% |
| oracle (pos1–5) ← upper bound | **9.35%** | **10.32%** | **5.19%** |

| Dataset | oracle/pos1 比 |
|---------|---------------:|
| Beauty  | **1.93×** |
| Toys    | **1.72×** |
| Sports  | **2.15×** |

---

## Hit Decomposition (K=5, fraction of all users)

> カテゴリは排他的（上から優先）。

| Model | Dataset | LIS-BM25 | Recent-BM25 | Dense-LIS | Hist-BM25 | Model-only | Miss |
|-------|---------|:--------:|:-----------:|:---------:|:---------:|:----------:|:----:|
| GLoSS-8b-BM25  | beauty | 2.4% | 0.8% | **0.1%** | 0.2% | 3.2% | 93.2% |
| GLoSS-8b-BM25  | toys   | 3.3% | 1.0% | **0.4%** | 0.0% | 3.1% | 92.1% |
| GLoSS-8b-BM25  | sports | 0.8% | 0.4% | **0.1%** | 0.1% | 2.3% | 96.4% |
| GLoSS-8b-Dense | beauty | 2.4% | 0.8% | **0.1%** | 0.2% | 3.2% | 93.2% |
| GLoSS-8b-Dense | toys   | 3.4% | 1.0% | **0.4%** | 0.0% | 3.1% | 92.0% |
| GLoSS-8b-Dense | sports | 0.8% | 0.4% | **0.1%** | 0.1% | 2.3% | 96.4% |
| BSARec         | beauty | 1.9% | 0.5% | 0.0% | 0.2% | **4.3%** | 93.0% |
| BSARec         | toys   | 3.0% | 0.7% | 0.0% | 0.0% | **4.2%** | 92.1% |
| BSARec         | sports | 0.7% | 0.3% | 0.0% | 0.1% | **3.1%** | 95.9% |
| SASRec         | beauty | 0.8% | 0.2% | 0.0% | 0.1% | 2.0% | 96.9% |
| SASRec         | toys   | 1.7% | 0.3% | 0.0% | 0.0% | 2.1% | 95.8% |
| SASRec         | sports | 0.3% | 0.1% | 0.0% | 0.1% | 1.5% | 98.0% |

### 発見 3: Dense-LIS-explainable は非常に小さい

「BM25-oracle では説明できないが Dense-pos1 では説明できる」ケースは 0.0〜0.4%。
**BM25 と Dense の hit 集合はほぼ重なっており、Dense は BM25 に対して補完的ではない。**

### 発見 4: BSARec の Model-only が GLoSS より大きい

beauty: BSARec 4.3% vs GLoSS-8b 3.2%。
BSARec は検索では取れない hit をより多く生成 → ID-based 系列学習の固有貢献が大きい。
GLoSS の Model-only が小さい理由：GLoSS の hits は search と重なりやすい（LLM が item text を使うため）。

---

## Search-easy vs Search-hard (K=5)

### BM25 vs Dense の search-easy 重複

| Dataset | BM25-easy | Dense-easy | 両方 easy | BM25-only | Dense-only |
|---------|----------:|-----------:|----------:|----------:|-----------:|
| Beauty  | 4.8%      | 4.2%       | 3.6%      | 1.2%      | 0.5%       |
| Toys    | 6.0%      | 5.5%       | 4.6%      | 1.4%      | 0.9%       |
| Sports  | 2.4%      | 2.1%       | 1.7%      | 0.7%      | 0.4%       |

→ BM25-easy の 75〜77% が Dense-easy でもある（高い重複）。
→ BM25-only は Dense-only の約 2× 多い（BM25 が unique に易しいケースを多く持つ）。

### モデル別 Recall@5（BM25-pos1 基準の easy/hard）

**Beauty**

| Model | Overall | Easy | Hard | ratio |
|-------|--------:|-----:|-----:|------:|
| GLoSS-8b-BM25  | 6.81% | 50.3% | 4.6% | **11.0×** |
| GLoSS-8b-Dense | 6.81% | 50.4% | 4.6% | **11.0×** |
| BSARec         | 7.01% | 38.5% | 5.3% | **7.2×**  |
| SASRec         | 3.14% | 16.0% | 2.5% | **6.5×**  |

**Toys**

| Model | Overall | Easy | Hard | ratio |
|-------|--------:|-----:|-----:|------:|
| GLoSS-8b-BM25  | 7.88% | 55.5% | 4.8% | **11.4×** |
| GLoSS-8b-Dense | 7.96% | 56.0% | 4.9% | **11.4×** |
| BSARec         | 7.90% | 47.5% | 5.2% | **9.1×**  |
| SASRec         | 4.17% | 27.3% | 2.6% | **10.4×** |

**Sports**

| Model | Overall | Easy | Hard | ratio |
|-------|--------:|-----:|-----:|------:|
| GLoSS-8b-BM25  | 3.63% | 33.7% | 2.9% | **11.7×** |
| GLoSS-8b-Dense | 3.64% | 34.1% | 2.9% | **11.8×** |
| BSARec         | 4.12% | 28.2% | 3.5% | **8.0×**  |
| SASRec         | 2.04% | 13.9% | 1.7% | **8.0×**  |

---

## Router analysis: search-easy / hard を履歴から見分けられるか

> Label は `BM25-HF pos1@5` の search-easy。router に使える特徴は target を見ない履歴特徴だけ。`target_*` 特徴は解釈用 diagnostic。

### 履歴特徴の主な差

| Dataset | Feature | Search-easy | Search-hard | 差 |
|---------|---------|------------:|------------:|---:|
| Beauty | recent5 last-to-prev title Jaccard mean | 0.0905 | 0.0505 | +0.0401 |
| Beauty | recent5 adjacent BM25 link rate@20 | 0.1785 | 0.0945 | +0.0840 |
| Toys | recent5 last-to-prev title Jaccard mean | 0.1429 | 0.0521 | +0.0908 |
| Toys | recent5 adjacent BM25 link rate@20 | 0.2918 | 0.1134 | +0.1785 |
| Sports | recent5 last-to-prev title Jaccard mean | 0.0487 | 0.0242 | +0.0246 |
| Sports | recent5 adjacent BM25 link rate@20 | 0.1106 | 0.0575 | +0.0531 |

**解釈**: search-easy は、最近の履歴 item 同士が title/BM25 的に近い「局所探索」状態に多い。Toys はカテゴリ・brand・title の局所性が強く、router で見分けやすい。

### History-only router baseline

| Dataset | Router | Prevalence | ROC-AUC | AP | Precision@top5% | Lift@top5% |
|---------|--------|-----------:|--------:|---:|----------------:|-----------:|
| Beauty | Random forest | 4.83% | 0.700 | 0.167 | 19.1% | 3.96× |
| Toys | Random forest | 5.98% | 0.762 | 0.254 | 27.6% | 4.61× |
| Sports | Random forest | 2.42% | 0.666 | 0.060 | 6.6% | 2.71× |

### Hard routing simulation

> held-out 30% split で random-forest router score 上位を BM25-LIS、それ以外を base model に送る簡易 simulation。

| Dataset | Base | Policy | Recall | Delta vs base | Union upper bound |
|---------|------|--------|-------:|--------------:|------------------:|
| Beauty | GLoSS-8b-BM25 | top5% to search | 6.44% | -0.12pp | 8.91% |
| Beauty | SASRec | top5% to search | 3.79% | +0.63pp | 7.17% |
| Toys | GLoSS-8b-BM25 | top5% to search | 7.94% | +0.00pp | 10.69% |
| Toys | SASRec | top5% to search | 4.71% | +0.52pp | 8.33% |
| Sports | GLoSS-8b-BM25 | top5% to search | 3.49% | +0.01pp | 5.21% |
| Sports | SASRec | top5% to search | 2.09% | +0.13pp | 4.07% |

**解釈**: pure search に置き換える hard router は、GLoSS-8b/BSARec のような強い base では効果が小さいか悪化する。一方、SASRec のような弱い base では search-easy 予測上位に search を使うと改善する。実用的には **search-only への置換より、router score を使った candidate augmentation / blending** が有望。

詳細: `outputs/search_explainability/summary/router_analysis_report.md`

---

## Accuracy maximization: search 候補を ID-rec に補完する

> `analysis.hybrid_candidate_experiment` で、SASRec/BSARec の top20 予測に、BM25 anchor search 候補を非 oracle に混合した。Search source は `pos1`, `recent5_concat`, `recent5_rrf_equal`, `recent5_rrf_recency`, `history_concat`。Policy は search/base slot fill, interleave, RRF。router-gated 版も random-forest router score で評価。

### Best all-user hybrid policy

| Dataset | Base | Best source | Policy | Recall@5 | Base Recall@5 | Gain | NDCG gain | Candidate oracle |
|---------|------|-------------|--------|---------:|---------------:|-----:|----------:|-----------------:|
| Beauty | BSARec | pos1 depth20 | base4_search_fill | 7.61% | 7.01% | +0.60pp | +0.23pp | 17.80% |
| Beauty | SASRec | recent5_rrf_recency depth50 | rrf_w2.0 | 5.67% | 3.14% | +2.53pp | +1.94pp | 26.79% |
| Toys | BSARec | pos1 depth50 | rrf_w1.0 | 8.79% | 7.90% | +0.89pp | +0.58pp | 21.55% |
| Toys | SASRec | recent5_concat depth50 | rrf_w2.0 | 7.29% | 4.17% | +3.12pp | +2.22pp | 27.66% |
| Sports | BSARec | recent5_concat depth20 | rrf_w1.0 | 4.44% | 4.12% | +0.32pp | +0.05pp | 16.66% |
| Sports | SASRec | recent5_concat depth50 | rrf_w1.0 | 3.12% | 2.04% | +1.08pp | +0.71pp | 18.96% |

### Best router-gated hybrid policy

| Dataset | Base | Best source | Policy | Routed | Recall@5 | Base Recall@5 | Gain |
|---------|------|-------------|--------|-------:|---------:|---------------:|-----:|
| Beauty | BSARec | pos1 depth20 | base4_search_fill | 50% | 7.59% | 7.08% | +0.51pp |
| Beauty | SASRec | recent5_rrf_recency depth20 | rrf_w4.0 | 50% | 5.54% | 3.16% | +2.38pp |
| Toys | BSARec | recent5_concat depth50 | rrf_w2.0 | 30% | 8.51% | 7.61% | +0.89pp |
| Toys | SASRec | recent5_rrf_recency depth20 | rrf_w2.0 | 50% | 6.58% | 4.19% | +2.39pp |
| Sports | BSARec | pos1 depth20 | rrf_w1.0 | 50% | 4.48% | 4.23% | +0.24pp |
| Sports | SASRec | recent5_rrf_recency depth20 | rrf_w2.0 | 50% | 2.89% | 1.96% | +0.94pp |

**解釈**:

- 精度最大化では、search-only への hard switch ではなく **candidate augmentation / RRF / reranking** が第一候補。
- SASRec のような弱い sequential model では BM25 anchor 候補の追加だけで +1.08〜+3.12pp と大きい。
- BSARec のような強い base でも全 dataset で改善するが、gain は +0.32〜+0.89pp と小さい。検索候補は上位全置換ではなく、下位 slot 補完または RRF weight を控えめにするのが良い。
- `candidate_oracle` が 16.7〜27.7% と実際の Recall@5 よりかなり高い。つまり候補集合には target が入っているが、固定融合だけでは上位 5 に持ち上げきれていない。次は **router だけで search/base を切り替えるより、候補 reranker を学習する** 方が精度上限に近い。

推奨する最終手法:

1. Candidate generation: `ID-rec topN ∪ BM25-pos1 top50 ∪ BM25-recent5-RRF top50` を作る。Dense は補完が小さいため ablation 扱い。
2. Router は hard switch ではなく特徴量として使う。`search_easy_score`, recent title cohesion, adjacent BM25 link rate, category/brand concentration を reranker に渡す。
3. Reranker label は `search_easy` ではなく、`target が candidate set にあり base top5 では miss`、または NDCG gain を直接最適化する `gain_easy` にする。
4. Reranker features: base rank/score、search rank/source、anchor position、anchor-title overlap、same brand/category、item popularity、history cohesion、router score。
5. Validation で dataset/base model ごとに search weight と候補数を tune する。固定 heuristic だけでも改善するが、candidate oracle との差を埋めるには learned reranking が必要。

詳細: `outputs/search_explainability/summary/hybrid_candidate_report.md`

---

## Memory-safe reranking trial: BSARec をさらに上げる

> `analysis.learned_reranker_experiment` を追加。前回の `ID-rec top20 ∪ BM25 anchor` の固定融合から一歩進め、BSARec 上位 N 件を保持し、残り slot を search-aware score で rerank する。大きい候補 DataFrame で memory OOM が出たため、`max_candidates=100`, `popular_depth=10`, heuristic-only, dataset 別プロセス、数値列の `float32/int16` 化で実行。

実行条件:

```bash
docker compose run --rm --user 1002:1002 gloss \
  python -m analysis.learned_reranker_experiment \
  --config configs/search_explainability.yaml \
  --datasets <dataset> --models BSARec \
  --k 5 --ml_models none --max_candidates 100 --popular_depth 10
```

### Validation-selected test results

| Dataset | Policy | Test Recall@5 | Base Recall@5 | Gain | NDCG gain | Candidate oracle |
|---------|--------|--------------:|--------------:|-----:|----------:|-----------------:|
| Beauty | heuristic_rrf_w1.0 + base4 fixed | 7.38% | 6.68% | +0.69pp | +0.27pp | 23.50% |
| Toys | heuristic_rrf_w1.0 + base2 fixed | 9.10% | 7.81% | +1.29pp | +0.61pp | 25.42% |
| Sports | heuristic_pos1_w1.0 + base4 fixed | 4.38% | 4.13% | +0.25pp | +0.10pp | 15.98% |

### Best test rows（探索用、validation 選択ではない）

| Dataset | Best policy | Recall@5 | Base Recall@5 | Gain | NDCG gain |
|---------|-------------|---------:|--------------:|-----:|----------:|
| Beauty | heuristic_rrf_w0.5 + base3 fixed | 7.78% | 6.68% | +1.10pp | +0.45pp |
| Toys | heuristic_rrf_w1.0 + base2 fixed | 9.10% | 7.81% | +1.29pp | +0.61pp |
| Sports | heuristic_rrf_w0.5 + base2 fixed | 4.68% | 4.13% | +0.55pp | +0.26pp |

**解釈**:

- BSARec の上位 2〜4 件は強いので、全部 rerank すると壊れる。**top-N preserve + search-aware fill** が安定。
- `candidate_oracle` は 16〜25% あり、まだ大きい上限が残る。ただし ML reranker の素朴な pointwise 学習は Beauty で過剰に search 候補を上げて悪化した。paper-final では validation interaction で pairwise/listwise にし、base score を入れる必要がある。
- CIKM/SIGIR 向けには「router で search/base を hard switch」より、**Search-aware Conservative Reranking** として出す方が強い。つまり searchability は routing decision ではなく、BSARec の top ranks を壊さず tail slots に search evidence を入れる制御信号にする。

詳細: `outputs/search_explainability/summary/learned_reranker_report.md`

---

## Field-aware Anchor Search Reranking（推薦 + 検索のみ）

> SASRec など別 sequential recommender は使わない。BSARec を主軸にし、検索側を強くする。具体的には、title-only BM25 に加えて、dataset ごとに LIS field comparison で強かった metadata field search を item-to-item anchor search として使う。User split は candidate coverage に依存しない固定 random split に変更した。

使用した検索 field:

| Dataset | Search fields |
|---------|---------------|
| Beauty | `title`, `title+brand` |
| Toys | `title`, `title+category+description+brand` |
| Sports | `title`, `title+category+description+brand` |

手法:

1. Candidate set: `BSARec top20 ∪ BM25-title anchors ∪ BM25-field-aware anchors ∪ recent category/brand popular candidates`
2. Ranking: BSARec top-2/top-3 を preserve
3. Remaining slots: multi-field BM25 RRF / field evidence で rerank
4. Model selection: validation users で policy/weight を選択し、固定 test users に適用

### Validation-selected test results（fixed split）

| Dataset | Selected policy | Recall@5 | Base Recall@5 | Gain | NDCG gain | Candidate oracle |
|---------|-----------------|---------:|--------------:|-----:|----------:|-----------------:|
| Beauty | field_rrf_w1.0 + base3 fixed | 8.29% | 7.09% | +1.21pp | +0.51pp | 24.70% |
| Toys | field_evidence_w0.25 + base2 fixed | 8.40% | 6.86% | +1.55pp | +0.70pp | 26.19% |
| Sports | field_rrf_w0.25 + base2 fixed | 4.75% | 4.00% | +0.74pp | +0.31pp | 17.23% |

### Best test rows（探索用、validation 選択ではない）

| Dataset | Best policy | Recall@5 | Gain | NDCG gain |
|---------|-------------|---------:|-----:|----------:|
| Beauty | field_rrf_w0.5 + base3 fixed | 8.34% | +1.25pp | +0.53pp |
| Toys | field_adaptive_w1.0 + base2 fixed | 8.48% | +1.62pp | +0.73pp |
| Sports | field_rrf_w0.25 + base2 fixed | 4.75% | +0.74pp | +0.31pp |

**解釈**:

- 新規性の核は、別 recommender ensemble ではなく **searchability-aware / field-aware anchor search を sequential recommender の top slots に保守的に注入する** 点。
- title-only BM25 では拾えない brand/category/description anchor が candidate oracle を増やす。特に Toys/Sports では long metadata field が効く。
- BSARec の top rank は壊さず、search は top-2/top-3 の後ろを補完するのが安定。これは実システム上も説明しやすい。
- paper-final では、validation interaction で field set / preserve-N / search weight を tune し、official test は一度だけ評価する設計にする。

詳細: `outputs/search_explainability/summary/learned_reranker_report.md`

---

## Dynamic Search Router（履歴から検索を使うか決める）

> 固定 slot 割当ではなく、user ごとに **BSARec base-only** と **field-aware search rerank** を切り替える。Router は target を見ず、履歴特徴だけを入力にする。学習ラベルは `search-aware rerank が BSARec より NDCG@5 を改善するか`。Validation で検索 budget と threshold を選び、test へ適用。

Router features:

- history length
- recent5 category/brand concentration
- recent5 title cohesion
- recent5 adjacent BM25 link rate
- recent-history searchability gate

Routing candidates:

- `base-only`: BSARec ranking
- `search-rerank`: field-aware anchor search reranking

### Validation-selected budgeted routing

| Dataset | Search budget / actual routed | Search policy | Recall@5 | Base Recall@5 | Gain | NDCG gain | Router AUC |
|---------|------------------------------:|---------------|---------:|--------------:|-----:|----------:|-----------:|
| Beauty | 10% / 8.9% | field_rrf_w1.0 + base3 fixed | 7.20% | 7.09% | +0.11pp | +0.05pp | 0.529 |
| Toys | 20% / 20.2% | rrf_w0.5 + base2 fixed | 7.40% | 6.86% | +0.54pp | +0.26pp | 0.645 |
| Sports | 20% / 20.4% | field_adaptive_w1.0 + base2 fixed | 4.14% | 4.00% | +0.14pp | +0.07pp | 0.632 |

### Best budgeted test rows（探索用）

| Dataset | Routed | Policy | Recall@5 | Gain | NDCG gain |
|---------|-------:|--------|---------:|-----:|----------:|
| Beauty | 28.6% | field_evidence_w0.25 + base2 fixed | 7.44% | +0.36pp | +0.17pp |
| Toys | 30.5% | rrf_w0.5 + base2 fixed | 7.68% | +0.83pp | +0.38pp |
| Sports | 30.2% | field_evidence_w0.25 + base2 fixed | 4.33% | +0.32pp | +0.15pp |

**解釈**:

- 動的 routing は実装できる。検索を全 user に使わず、履歴から search-gain がありそうな user にだけ使っても改善する。
- ただし現状の history-only router は modest。Beauty では AUC が低く、full field-aware rerank ほどは伸びない。
- トップ会議向けの主張としては、`full rerank が精度上限`, `budgeted dynamic router が検索コスト制約下の実用設定` という二段構成がよい。
- 次に伸ばすなら、router label を pointwise gain ではなく **counterfactual rank gain / listwise utility** にし、検索結果の分布特徴（anchor agreement, field agreement, top candidate entropy）も router 入力に入れる。これは target を見ないので deployable。

詳細: `outputs/search_explainability/summary/dynamic_router_report.md`

---

## Search-Gated Utility Ranker（SIGIR向けの学習型 search/recommend fusion）

> hard switch router ではなく、BSARec score を fixed prior として残し、その上に **candidate-level gate を通した search evidence** を足す。主手法は `normalized_search_gate` であり、search evidence は fixed nonnegative BM25/RRF evidence として計算し、必ず `gate * e_search` の形でだけ最終スコアに入れる。学習ラベルは search_easy ではなく、candidate set 内で正解 item の listwise utility を直接最大化する。公式評価では validation target で学習・tune し、official test target で一度だけ評価する。

実装:

- `BSARec/src/trainers.py`: optional `pred_scores` 保存を追加
- `BSARec/src/main.py`: `--save_eval_split validation|test|both` に応じて validation/test を評価
- `analysis/loader.py`: idrec `validation` split を追加
- `analysis/search_gated_ranker.py`: listwise/pairwise search-gated ranker を追加

Score:

```text
s(u,i) = alpha * rho_base(u,i)
       + delta_base(u,i)
       + gate(u,i,H_u) * e_search(u,i,H_u)
```

Loss:

```text
L(u) = -log softmax(s(u,y_u); C_u)
     + lambda * mean_{i:e_search(u,i)>0} gate(u,i,H_u) * e_search(u,i,H_u)
```

### Flexible extension sweep（official validation -> official test）

設定:

- `policy=learned_full`, `objective=listwise`
- `eval_topk=100`, `base_depth=50`, `search_depth=80`, `max_candidates=120`
- field sets:
  - Beauty: `title`, `title+brand`
  - Toys/Sports: `title`, `title+category+description+brand`
- `cost_lambda` は validation NDCG@5 で選択
- 固定 preserve-N rule は使わず、最終順位は learned score のみで決める
- この block は high-capacity extension の結果。principled formulation は後述の `normalized_search_gate`。
- 試した flexible scorer:
  - `gated_linear`: 線形の base/search tower
  - `gated_mlp`: 非線形 MLP tower
  - `gated_mlp_other`: MLP tower + raw rank/score など候補特徴

Validation-selected flexible extension:

| Dataset | Selected variant | Selected lambda | Recall@5 | Base Recall@5 | Gain | NDCG@5 | NDCG gain | Candidate oracle |
|---------|------------------|----------------:|---------:|--------------:|-----:|-------:|----------:|-----------------:|
| Beauty | gated_mlp_other | 0.0100 | 8.11% | 7.01% | +1.10pp | 5.57% | +0.56pp | 25.91% |
| Toys | gated_mlp | 0.0100 | 9.52% | 7.90% | +1.62pp | 6.75% | +1.05pp | 27.24% |
| Sports | gated_mlp_other | 0.0010 | 4.82% | 4.12% | +0.70pp | 3.31% | +0.44pp | 18.28% |

All tried flexible variants:

| Dataset | Variant | Recall@5 | Gain | NDCG@5 | NDCG gain | Valid NDCG@5 |
|---------|---------|---------:|-----:|-------:|----------:|-------------:|
| Beauty | gated_linear | 7.65% | +0.64pp | 5.35% | +0.34pp | 6.51% |
| Beauty | gated_mlp | 7.75% | +0.74pp | 5.37% | +0.36pp | 6.43% |
| Beauty | gated_mlp_other | 8.11% | +1.10pp | 5.57% | +0.56pp | 6.74% |
| Toys | gated_linear | 9.27% | +1.37pp | 6.56% | +0.86pp | 8.05% |
| Toys | gated_mlp | 9.52% | +1.62pp | 6.75% | +1.05pp | 8.33% |
| Toys | gated_mlp_other | 9.75% | +1.85pp | 6.92% | +1.21pp | 8.31% |
| Sports | gated_linear | 4.38% | +0.26pp | 2.99% | +0.12pp | 3.73% |
| Sports | gated_mlp | 4.66% | +0.54pp | 3.20% | +0.33pp | 3.81% |
| Sports | gated_mlp_other | 4.82% | +0.70pp | 3.31% | +0.44pp | 3.95% |

Rejected trials after the variant sweep:

| Dataset | Trial | Result | Why rejected |
|---------|-------|-------:|--------------|
| Beauty | field/source-specific rank features, all fields, max100 | 7.87% | candidate truncation で oracle が 25.91%→24.97% に下がり、best 8.11% を下回った |
| Beauty | field/source-specific rank features, title+brand, max120 | 7.89% | oracle は同じ 25.91% だが valid NDCG が 6.56% で best 6.74% を下回った |
| Sports | hard-negative pairwise objective | 3.85% | listwise と違って BSARec 自体も下回った |
| Sports | hidden=64 MLP+other | 4.82% | test はほぼ同等だが valid NDCG が 3.88% で hidden=32 best 3.95% を下回った |

**解釈**:

- 既存の history-only hard router より SIGIR 向けに筋が良い。search_easy 分類ではなく、ランキング効用を直接最適化している。
- BSARec prior scale も学習対象にしたので、固定 slot や固定重みの fusion ではない。
- 以前の full field-aware conservative rerank は test-target 内 user split の探索結果であり、この表は official validation -> official test なので直接比較しない。paper-final ではこちらの protocol を採用する。
- 線形 gate から MLP にすると Toys/Sports が伸び、raw rank/score 系の候補特徴を足すと Beauty/Sports がさらに伸びる。oracle gap の一部は「検索候補があるが ranker が上げきれていない」問題だった。
- Toys は test だけを見ると `gated_mlp_other` が 9.75% で最大だが、paper-clean には validation NDCG@5 が最良の `gated_mlp` を選ぶ。test leak を避けるため、この区別は明記する。
- Candidate oracle はまだ 18〜27% あり、上限との差は大きい。次の改善余地は、候補生成そのものよりも、anchor/source agreement や field-specific evidence をより細かく ranker に入れること。
- ただし単純に field/source 列を増やすだけでは Beauty で悪化した。source agreement を使うなら、候補 row に多数の sparse rank 列を足すより、user-level confidence や anchor-consensus を低次元に圧縮して gate に入れる方が安全。

詳細: `outputs/search_explainability/summary/search_gated_ranker_report.md`
不採用試行: `outputs/search_explainability/summary/search_gated_ranker_rejected_trials.csv`

Flexible extension run script: `scripts/run_search_gated_utility_ranker.sh`
（default は validation-selected flexible variant に合わせて `SCORER=gated_mlp`, `USE_OTHER_FEATURES=auto`）

### Principled formulation: Normalized Search Gate

> `normalized_search_gate` を追加。Search-Gated Utility Ranker の **principled formulation** として位置づける。既存 `gated_mlp` 系では `gate * learned_search_evidence` の scale 非識別性があるため、search evidence を fixed nonnegative BM25/RRF evidence \(e_search\) に置き換え、search signal が必ず `gate * e_search` の形でだけ入るようにした。Penalty も `mean(gate)` ではなく、default では `mean(gate * e_search)` にする。

Score:

```text
s(u,i) = alpha * rho_base(u,i)
       + delta_base(u,i)
       + gate(u,i,H_u) * e_search(u,i,H_u)
```

Loss:

```text
L(u) = -log softmax(s(u,y_u); C_u)
     + lambda * mean_{i:e_search(u,i)>0} gate(u,i,H_u) * e_search(u,i,H_u)
```

実装上の要点:

- `e_search` は BM25/RRF rank evidence と source agreement から固定計算し、user 内 candidate set ごとに `max` normalization。
- `normalized_search_gate` では search rank/score は gate 外の scorer に入れない。
- `missing_target_policy=skip` を default とし、target が candidate set にない train users は listwise loss から除外する。skip rate は report に出力。
- 追加 ablation scorer: `base_prior_only`, `base_plus_delta`, `fixed_search_no_gate`, `normalized_search_gate_no_cost`, `random_search_evidence`, `concat_mlp_baseline`。

Validation-selected test results:

| Dataset | Recall@5 | Base Recall@5 | Gain | NDCG@5 | NDCG gain | Validation-selected flexible Recall@5 | Gap to validation-selected flexible |
|---------|---------:|--------------:|-----:|-------:|----------:|------------------------------------:|--------------------------------:|
| Beauty | 7.87% | 7.01% | +0.86pp | 5.44% | +0.43pp | 8.11% | -0.24pp |
| Toys | 9.25% | 7.90% | +1.35pp | 6.52% | +0.82pp | 9.52% | -0.27pp |
| Sports | 4.77% | 4.12% | +0.65pp | 3.24% | +0.37pp | 4.82% | -0.05pp |

### Principled vs flexible variant

| Dataset | Normalized gain | Flexible gated MLP gain | Retained gain | Recall gap |
|---------|----------------:|------------------------:|--------------:|-----------:|
| Beauty | +0.86pp | +1.10pp | 78% | -0.24pp |
| Toys | +1.35pp | +1.62pp | 83% | -0.27pp |
| Sports | +0.65pp | +0.70pp | 94% | -0.05pp |

**解釈**:

- `normalized_search_gate` を単なる安全性 ablation ではなく、Search-Gated Utility Ranker の主となる数式として出す。
- 既存 `gated_mlp/gated_mlp_other` は **flexible high-capacity extension** として扱う。最高精度はそちらがわずかに高いが、search evidence tower が learned なので解釈は弱い。
- 制約を強くした `normalized_search_gate` でも flexible variant の改善の 78〜94% を維持する。非識別性を避けた設計で、最高精度との差は Beauty -0.24pp、Toys -0.27pp、Sports -0.05pp に留まる。
- `Validation-selected flexible` は validation NDCG@5 で選んだ paper-clean な flexible variant。Toys の `gated_mlp_other` は test Recall@5 だけなら 9.75% だが、validation NDCG が `gated_mlp` より低いため主表には使わない。
- 論文上の書き方: “Normalized Search Gate is our principled formulation, while the learned gated MLP is a higher-capacity extension. The latter gives the best accuracy, but the former recovers most of the gain with a cleaner and more identifiable search-control mechanism.”

詳細:

- `outputs/search_explainability/summary/normalized_search_gate_report.md`
- `outputs/search_explainability/summary/normalized_search_gate_results.csv`
- `outputs/search_explainability/summary/normalized_search_gate_gate_diagnostics.csv`
- `outputs/search_explainability/summary/normalized_search_gate_ablation.csv`
- `outputs/search_explainability/summary/normalized_search_gate_lambda_curve.csv`
- `outputs/search_explainability/summary/normalized_search_gate_recovery_damage.csv`
- `outputs/search_explainability/summary/normalized_search_gate_recovery_damage_ablation.csv`
- `outputs/search_explainability/summary/normalized_search_gate_candidate_type_gate_diagnostics.csv`
- `outputs/search_explainability/summary/unified_protocol_main_results.csv`

Run script: `scripts/run_normalized_search_gate.sh`

> Official main result は **current reviewer-safe implementation の validation-selected `normalized_search_gate` を official test に一度だけ評価した行** に固定。過去の単独 run に由来する normalized 数値は主表では使わない。

### Full ablation results（validation-selected test）

| Method | Beauty R@5 | N@5 | Toys R@5 | N@5 | Sports R@5 | N@5 | 役割 |
|--------|-----------:|----:|---------:|----:|-----------:|----:|------|
| BSARec / base prior | 7.01% | 5.01% | 7.90% | 5.71% | 4.12% | 2.87% | base |
| `base_plus_delta` | 7.01% | 5.02% | 7.96% | 5.73% | 4.14% | 2.89% | base-side residual |
| `fixed_search_no_gate` | 7.70% | 5.35% | 9.33% | 6.60% | 4.69% | 3.20% | gate なし search injection |
| `normalized_search_gate_no_cost` | 7.90% | 5.50% | 9.38% | 6.64% | 4.78% | 3.25% | cost ablation |
| `random_search_evidence` | 7.15% | 5.08% | 8.05% | 5.81% | 4.18% | 2.92% | search evidence negative control |
| `concat_mlp_baseline` | 7.60% | 5.28% | 9.29% | 6.64% | 4.60% | 3.19% | standard LTR baseline |
| `normalized_search_gate` | **7.87%** | **5.44%** | 9.25% | 6.52% | 4.77% | 3.24% | principled method |
| validation-selected flexible gated MLP | 8.11% | 5.57% | 9.52% | 6.75% | 4.82% | 3.31% | high-capacity extension |

**Ablation 解釈**:

- `base_plus_delta` はほぼ base と同等で、改善は search evidence 由来。
- `random_search_evidence` は user 内で `e_search` を shuffle する negative control。Beauty/Toys で大きく落ち、特に Toys は 9.25% → 8.05% なので、候補集合を増やしただけでなく「どの候補に search evidence が付くか」が重要。Sports は差が小さく、検索証拠の識別力が弱い dataset として扱う。
- `concat_mlp_baseline` は全 dataset で normalized gate と近い。Beauty では normalized gate が Recall/NDCG とも上回り、Toys/Sports では差が小さい。提案手法は単純 LTR と同等級の精度を保ちつつ、search contribution を `gate * e_search` として制御できる点が主張になる。
- `fixed_search_no_gate` と `normalized_search_gate_no_cost` は強い。特に no-cost は test では主手法を上回る場合がある。したがって cost は精度最大化のためではなく、search reliance を制御・診断可能にするための項として説明するのが安全。

### Recovery / Damage（normalized_search_gate）

| Dataset | Recovered users | Damaged users | Recovery@5 | Damage@5 | Conditional recovery | Conditional damage |
|---------|----------------:|--------------:|-----------:|---------:|---------------------:|-------------------:|
| Beauty | 447 | 254 | 2.00% | 1.14% | 2.15% | 16.21% |
| Toys | 396 | 134 | 2.04% | 0.69% | 2.22% | 8.75% |
| Sports | 539 | 306 | 1.51% | 0.86% | 1.58% | 20.87% |

**解釈**: normalized gate の overall gain は `Recovery - Damage`。全 dataset で recovery が damage を上回り、BSARec が外した user を検索由来候補で救っている。一方で base hit の一部は壊すため、本文では damage を隠さず、cost/gate はこの trade-off を制御する機構として説明する。

手法間比較は `outputs/search_explainability/summary/normalized_search_gate_recovery_damage_ablation.csv` に出力。`fixed_search_no_gate` と `concat_mlp_baseline` も recovery が damage を上回るが、normalized gate は `gate * e_search` と cost でこの trade-off を明示的に測れる。

### Candidate coverage / missing-target handling

| Dataset | Train skip rate | Valid candidate oracle | Test candidate oracle | Covered R@5 | Covered base R@5 | Miss R@5 | Miss base R@5 |
|---------|----------------:|-----------------------:|----------------------:|------------:|-----------------:|---------:|--------------:|
| Beauty | 70.86% | 28.97% | 25.91% | 30.38% | 27.05% | 0.00% | 0.00% |
| Toys | 70.06% | 30.57% | 27.24% | 33.96% | 29.00% | 0.00% | 0.00% |
| Sports | 79.25% | 20.96% | 18.28% | 26.11% | 22.53% | 0.00% | 0.00% |

`missing_target_policy=skip` では target が candidate set にない train users は listwise loss から除外する。Evaluation では target を追加しない。Candidate set は BSARec top50 を含むため、candidate-miss users は BSARec@5 も proposed@5 も 0 になり、overall metric が end-to-end 性能を表す。

### Candidate-type gate diagnostics

| Dataset | Candidate type | Mean gate | Mean e_search | Mean gate*e_search |
|---------|----------------|----------:|--------------:|-------------------:|
| Beauty | BSARec-only | 0.513 | 0.000 | 0.000 |
| Beauty | Search-only | 0.491 | 0.706 | 0.349 |
| Beauty | BSARec∩Search | 0.587 | 0.528 | 0.320 |
| Beauty | pos1 retrieved | 0.499 | 0.718 | 0.362 |
| Toys | BSARec-only | 0.403 | 0.000 | 0.000 |
| Toys | Search-only | 0.499 | 0.672 | 0.343 |
| Toys | BSARec∩Search | 0.568 | 0.505 | 0.308 |
| Toys | pos1 retrieved | 0.509 | 0.689 | 0.360 |
| Sports | BSARec-only | 0.550 | 0.000 | 0.000 |
| Sports | Search-only | 0.554 | 0.686 | 0.391 |
| Sports | BSARec∩Search | 0.623 | 0.435 | 0.292 |
| Sports | pos1 retrieved | 0.562 | 0.693 | 0.401 |

**解釈**: non-search candidates は gate が高くても `e_search=0` なので search contribution は 0。Search-supported candidates の contribution は明確に高く、`gate * e_search` の形に制限した設計意図と整合する。Sports では gate 自体は search candidates に高く出ていないが、contribution は evidence によって制御されているため、dataset-specific な弱さとして正直に扱う。

### Source ablation for `e_search`

> `e_search` の中身を分解。各 variant は同じ candidate set / official validation selection / official test evaluation。詳細: `outputs/search_explainability/summary/normalized_gate_source_ablation.csv`

| Evidence variant | Beauty R@5 | Toys R@5 | Sports R@5 | 解釈 |
|------------------|-----------:|---------:|-----------:|------|
| pos1-title only | 7.48% | 9.32% | 4.70% | last-item lexical evidence |
| pos1-field only | 7.86% | 9.22% | 4.44% | metadata field evidence |
| recent5-RRF-title only | 7.79% | 9.31% | 4.55% | multi-anchor title evidence |
| recent5-RRF-field only | **7.90%** | 9.28% | 4.74% | multi-anchor metadata evidence |
| source agreement only | 7.39% | 9.05% | 4.53% | source/anchor agreement without rank evidence |
| full evidence | 7.87% | 9.25% | **4.77%** | main `rrf_with_agreement` |

**解釈**: Beauty は field evidence、Sports は full evidence が最も安定。Toys は title 系だけでも強く、source agreement only は全 dataset で弱い。したがって、単に「複数 source に出た」だけでは不十分で、ranked BM25/RRF evidence の item 対応が重要。

### Lambda curve as controllability evidence

> Validation split 上の lambda sweep。本文図では x軸を `lambda`、y軸を NDCG@5 / `mean(gate*e_search)` / recovery / damage にする。詳細: `outputs/search_explainability/summary/normalized_search_gate_lambda_curve.csv`

| Dataset | Selected lambda | Valid NDCG@5 | Mean gate*e_search | Recovery | Damage |
|---------|----------------:|-------------:|-------------------:|---------:|-------:|
| Beauty | 0.0100 | 6.53% | 0.243 | 2.17% | 1.34% |
| Toys | 0.0001 | 8.12% | 0.240 | 2.27% | 0.72% |
| Sports | 0.0001 | 3.80% | 0.257 | 1.38% | 0.96% |

**解釈**: lambda は単純に精度を上げる knob ではなく、search contribution / recovery / damage の trade-off を可視化する knob。generic concat MLP との違いは、`gate*e_search` という明示的な search contribution を直接測れる点。

### Searchability bins and gate contribution

> user ごとの searchability score で test users を5分位に分け、gate contribution と Recall gain を確認。詳細: `outputs/search_explainability/summary/normalized_gate_searchability_bins.csv`

| Dataset | Group | Mean searchability | Mean gate*e_search | Base R@5 | Ours R@5 | Gain |
|---------|-------|-------------------:|-------------------:|---------:|---------:|-----:|
| Beauty | bottom20 | 0.071 | 0.215 | 3.24% | 4.16% | +0.92pp |
| Beauty | top20 | 0.672 | 0.267 | 12.25% | 13.41% | +1.16pp |
| Toys | bottom20 | 0.068 | 0.210 | 4.02% | 5.08% | +1.06pp |
| Toys | top20 | 0.764 | 0.284 | 17.45% | 20.01% | +2.55pp |
| Sports | bottom20 | 0.066 | 0.241 | 3.38% | 3.65% | +0.27pp |
| Sports | top20 | 0.534 | 0.282 | 5.73% | 7.12% | +1.39pp |

**解釈**: 履歴が title/BM25 的に局所探索になっている user ほど `gate * e_search` が大きく、Recall gain も大きい。これは前段の search-easy/hard 履歴特徴分析と、candidate-level gate の挙動を接続する結果。

### Seed variance and paired tests

> BSARec prediction は固定し、reranker training seed のみ 5 seed で変更。詳細: `outputs/search_explainability/summary/normalized_gate_seed_variance.csv`, `outputs/search_explainability/summary/normalized_gate_significance_tests.csv`

| Dataset | Recall@5 mean ± std | NDCG@5 mean ± std | Gain mean ± std |
|---------|--------------------:|------------------:|----------------:|
| Beauty | 7.96% ± 0.10pp | 5.51% ± 0.08pp | +0.95pp ± 0.10pp |
| Toys | 9.41% ± 0.11pp | 6.69% ± 0.10pp | +1.51pp ± 0.11pp |
| Sports | 4.74% ± 0.04pp | 3.23% ± 0.02pp | +0.62pp ± 0.04pp |

Paired randomization test では、BSARec に対する normalized gate の改善は全 dataset で Recall/NDCG とも `p=0.0005`。`fixed_search_no_gate` / `concat_mlp_baseline` とは同等級で、Beauty では Recall 改善が有意、Toys/Sports では差が小さい。論文では「generic LTR を常に大きく上回る」ではなく、「同等級の精度を保ちながら search contribution を明示的に制御できる」と書くのが安全。

### Decision level comparison

| Method | Decision level | 論文上の位置づけ |
|--------|----------------|------------------|
| Hard router | user-level | 検索を使う/使わないを user 全体で決めるため粗い。Beauty AUC 0.529 のように history-only では限界がある。 |
| Conservative rerank | slot-level | BSARec top slots を守るため安定だが、固定 slot / weight の heuristic に見える。 |
| Normalized Search Gate | candidate-level | 同じ user 内でも、search-supported candidate には evidence を使い、BSARec-only candidate は prior を保つ。 |

主張: search usefulness は user-level property だけではない。同一 user の中でも search evidence に頼るべき候補と、ID-based prior を保つべき候補が混在するため、candidate-level gate が自然。

### Paper contribution / figure plan

Contribution は3つに固定する:

1. **Search-explainability analysis**: 逐次推薦の hit の一部は recent anchor retrieval で説明できる。
2. **Ranking gap**: pure search / hard routing は不十分だが、ID-rec 候補と anchor-search 候補の和集合には正解が入る。課題は candidate generation だけでなく ranking。
3. **Normalized Search Gate**: BSARec prior を保持し、fixed nonnegative search evidence を bounded candidate-level gate で注入する。

本文図は5枚に絞る:

1. Overview: BSARec candidates + anchor retrieval + Normalized Search Gate
2. Anchor curve: pos1, pos2, ..., oracle(pos1-5)
3. Ranking gap: base recall, candidate oracle, heuristic fusion, normalized gate
4. Ablation: concat MLP, random evidence, no gate, no cost
5. Gate/lambda diagnostics: candidate type別 contribution または lambda trade-off

### 論文用メモ: 最良手法の正確な説明

詳細版: `outputs/search_explainability/summary/search_gated_ranker_paper_memo.md`

最も論文に載せやすい整理は **Search-Gated Utility Ranker** を全体手法名とし、その主手法を **Normalized Search Gate**、高容量拡張を **learned gated MLP** と分ける形。Search/base の hard switch router ではなく、BSARec の ranking を prior として残し、target を見ずに生成した BM25 anchor-search evidence を candidate-level gate で制御して注入する。主張の中心は、検索証拠が必ず `gate * e_search` の形でのみスコアに入る点。

Candidate generation:

```text
C_u = dedupe(BSARec_top50(u)
             ∪ ⋃_{f in F} BM25_pos1^f(u)
             ∪ ⋃_{f in F} BM25_recent5_RRF^f(u))
```

- BSARec predictions は `eval_topk=100`, `filter_seen=true` で保存し、candidate には top50 を使う。
- BM25 search は履歴 item を anchor にした item-to-item retrieval。seen item は除外する。
- `pos1` は last item anchor、`recent5_RRF` は直近5 item anchor の recency-weighted RRF。
- Search depth は 80、candidate set は最大 120 件に truncate。
- Field sets は Beauty で `title`, `title+brand`、Toys/Sports で `title`, `title+category+description+brand`。
- 論文上は `title` と `title+available metadata` の2 family として扱い、dataset-specific な field choice は validation/source ablation で説明する。test target による field 選択はしない。
- `candidate_oracle_recall` は target が candidate set に含まれるかだけを見る upper bound であり、実手法ではない。

Main scoring（principled formulation）:

```text
s(u,i) = alpha * rho_base(u,i)
       + delta_base(u,i)
       + gate(u,i,H_u) * e_search(u,i,H_u)
```

- `rho_base` は BSARec rank-based prior。raw score だけでなく rank prior を必ず含む。
- `delta_base` は BSARec rank/score/top-k/popularity など base 側だけの軽い補正。
- `e_search` は BM25/RRF rank evidence と source/field agreement から固定計算した非負・正規化済み search evidence。
- `gate(.)` は search evidence を candidate ごとに弱める/強める sigmoid gate。
- `normalized_search_gate` では search rank/score は gate 外の scorer に入れない。これにより gate と search tower の scale 非識別性を避ける。

Flexible extension:

```text
s_flex(u,i) = alpha * rho_base(u,i)
            + f_base(x_base(u,i))
            + g(x_gate(u,i,H_u)) * f_search(x_search(u,i,H_u))
            + f_other(x_other(u,i))
```

`gated_mlp/gated_mlp_other` はこの高容量 variant。最高精度はやや高いが、learned search evidence tower を持つため、主手法ではなく extension として扱う。

Training objective:

```text
L(u) = - log exp(s(u,y_u)) / sum_{i in C_u} exp(s(u,i))
     + lambda * mean_{i:e_search(u,i)>0} gate(u,i,H_u) * e_search(u,i,H_u).
```

これは search_easy classifier ではなく、candidate set 内の正解 item を上位に置く listwise softmax loss。第二項は raw gate ではなく effective search contribution を罰する cost。`lambda` は `{0.0, 0.0001, 0.001, 0.01, 0.05}` から validation NDCG@5 で選ぶ。

Paper-clean protocol:

1. Official validation target に対する BSARec prediction から train/valid candidate set を作る。
2. Validation users を `train_frac=0.8` で分割し、学習と model selection に使う。
3. Variant と `lambda` は validation NDCG@5 で選択する。
4. 選択済み model を official test target に一度だけ評価する。

Final validation-selected results（principled formulation）:

| Dataset | Selected variant | lambda | Recall@5 | Base Recall@5 | Gain | NDCG gain | Candidate oracle |
|---------|------------------|-------:|---------:|--------------:|-----:|----------:|-----------------:|
| Beauty | `normalized_search_gate` | 0.0100 | 7.87% | 7.01% | +0.86pp | +0.43pp | 25.91% |
| Toys | `normalized_search_gate` | 0.0001 | 9.25% | 7.90% | +1.35pp | +0.82pp | 27.24% |
| Sports | `normalized_search_gate` | 0.0001 | 4.77% | 4.12% | +0.65pp | +0.37pp | 18.28% |

Flexible high-capacity extension:

| Dataset | Validation-selected flexible | Recall@5 | Gain | Gap vs normalized |
|---------|------------------------------|---------:|-----:|------------------:|
| Beauty | `gated_mlp_other` | 8.11% | +1.10pp | +0.24pp |
| Toys | `gated_mlp` | 9.52% | +1.62pp | +0.27pp |
| Sports | `gated_mlp_other` | 4.82% | +0.70pp | +0.05pp |

Toys は test だけを見ると `gated_mlp_other` が 9.75% で最大だが、validation NDCG@5 が `gated_mlp` より低いため、paper-clean には使わない。

論文での書き方は、`oracle(pos1-5)` や `candidate_oracle` を実用手法として見せるのではなく、「candidate set には target が存在するが、固定融合では上位に持ち上げきれない」という ranking gap の upper bound として扱うのが安全。Search-Gated Utility Ranker は、その gap の一部を target-aware oracle なしに埋める学習機構として位置づける。主張は “Normalized Search Gate removes the scale ambiguity of learned search towers while retaining a majority of the gain achieved by the more flexible gated MLP variant, with an explicit and regularized search contribution.” が最も安全。

---

## Controls

### Random Anchor Baseline（Beauty, K=5）

| Anchor | Search Recall@5 |
|--------|----------------:|
| pos-1（last item） | 4.83% |
| random history item（mean ± std, 5 seeds） | 1.84% ± 0.06% |
| oracle(pos1–5) | 9.35% |

> last item は random anchor の **約 2.6×**。last item の特権的地位は確認されるが oracle との差は大きい。

### Category Overlap

| Dataset | Search-easy | Search-hard |
|---------|------------:|------------:|
| Beauty  | 41.8% | 8.9%  |
| Toys    | 69.5% | 13.7% |
| Sports  | 54.2% | 4.5%  |

---

## 主要発見サマリー

| 問い | 答え |
|-----|------|
| BM25 vs Dense: どちらが GLoSS hits をより説明できるか？ | **BM25 > Dense**（beauty: 35.7% vs 31.4%） |
| BM25 と Dense は補完的か？ | 弱い補完。union で +2〜5pp のみ |
| GLoSS-BM25 vs GLoSS-Dense の SEHR 差は？ | **ほぼゼロ**（0.1pp 以内、beauty） |
| Dense-LIS が BM25 oracle で取れない hit を説明できるか？ | **ほぼない**（<0.4%） |
| BSARec の Model-only は GLoSS より大きいか？ | **Yes**（beauty: 4.3% vs 3.2%） |
| last item は oracle より何%弱いか？ | oracle は pos1 の **1.7〜2.2×** |
| search-hard における GLoSS vs BSARec 差は縮むか？ | **Yes**（beauty: 4.6% vs 5.3%、ほぼ同等） |
| 精度最大化には search/base の切替が有効か？ | hard switch より **candidate augmentation / RRF / learned reranking** が有効 |
| BSARec をさらに上げるには？ | **top-N preserve + search-aware conservative reranking** が安定して改善 |
| 新規性を出しつつさらに高精度化するには？ | **Field-aware Anchor Search Reranking**。別 recommender ensemble ではなく検索側を多視点化する |
| 動的に検索/推薦を使い分けられるか？ | **Yes**。history-only search-gain router で budgeted routing が可能。ただし精度最大化では full field-aware rerank が上 |
| SIGIR向けの学習機構にするには？ | **Search-Gated Utility Ranker**。search_easy分類ではなく、listwise ranking utility と search gate を同時に学習する |
| oracle gap をさらに縮めるには？ | 線形 gate より **MLP + raw rank/score evidence** が有効。official test で BSARec から +0.70〜+1.62pp |

---

## ML-1M での実験（BM25 search augmentation の限界）

> MovieLens-1M データ（6040 ユーザー、3416 映画、平均シーケンス長 165.5）で same pipeline を適用。
> 前処理: `src.gloss.data.process_ml1m`、config: `configs/search_explainability.yaml` に ml1m エントリ追加済み。
> BSARec: R@5=18.54%, N@5=12.69%（epoch 64）、SASRec: R@5=14.42%, N@5=9.65%（epoch 79）。

### 結果（title + title+category BM25 検索）

| Method | Model | selected w | R@5 | Base R@5 | Δ@5 | N@5 | R@10 | R@20 | Candidate oracle |
|--------|-------|----------:|----:|---------:|----:|----:|-----:|-----:|----------------:|
| rrf_w_grid（学習不要） | BSARec | 0.2 | 18.44% | 18.54% | **−0.10pp** | 12.67% | 27.65% | 38.66% | 56.1% |
| rrf_w_grid（学習不要） | SASRec | 0.5 | 14.42% | 14.42% | 0.00pp | 9.79% | 21.74% | 27.93% | 53.6% |
| fixed_no_gate（学習あり） | BSARec | 0.0 | 18.59% | 18.54% | +0.05pp | 12.96% | 27.53% | 39.75% | 56.1% |
| fixed_no_gate（学習あり） | SASRec | 0.0 | 14.65% | 14.42% | +0.23pp | 9.79% | 21.67% | 24.12% | 53.6% |

### Amazon との比較（rrf_w_grid Δ@5）

| Dataset | BSARec | SASRec | 理由 |
|---------|-------:|-------:|------|
| Beauty | +0.60pp | +2.60pp | 商品タイトルに lexical overlap あり |
| Toys | +1.05pp | +3.27pp | 同上 |
| Sports | +0.46pp | +1.16pp | 同上 |
| **ML-1M** | **−0.10pp** | **0.00pp** | 映画タイトルは CF で説明済み |

### 解釈

**ML-1M では BM25 search augmentation がほぼ効かない。** 根本的な理由：

1. **Candidate oracle が高い（54〜56%）**: BSARec top-50 がすでにターゲットをカバーしている。Amazon（21〜27%）と比べて検索が追加する新規候補が少ない。
2. **映画タイトルの lexical similarity が弱い**: 「Toy Story」の次に「Jurassic Park」を見るユーザーは多いが、タイトルに共通キーワードはない。Amazon では同じブランド・カテゴリの商品が BM25 で見つかるが、映画は固有名詞中心。
3. **ML-1M はシーケンス長が長い（平均 165.5）**: ユーザーが幅広い映画を見ているため、最終アイテムの anchor からの BM25 が次の映画を予測しにくい。

**示唆**: BM25 anchor search augmentation は「テキスト類似度が次アイテム予測に有効なドメイン」（Amazon 商品）で有効であり、「協調フィルタリングが支配的なドメイン」（映画）では効果が限定的。論文では Amazon 3 データセットを main result とし、ML-1M を null result / domain-dependence analysis として扱うのが自然。

---

## Normalized Search Gate: SASRec ベース結果

> BSARec ベースと同じ設定（`normalized_search_gate`、`official_validation` プロトコル）で SASRec を base model として実行。
> Validation NDCG@5 で cost_lambda を選択し、official test に一度だけ評価。
> 詳細 CSV: `outputs/search_explainability/{dataset}/normalized_search_gate_sasrec_SASRec_selected.csv`

### Validation-selected test results（SASRec base）

| Dataset | Selected λ | R@5 | Base R@5 | Δ R@5 | N@5 | Base N@5 | Δ N@5 | R@10 | Δ R@10 | R@20 | Δ R@20 | Candidate oracle |
|---------|----------:|----:|---------:|------:|----:|---------:|------:|-----:|-------:|-----:|-------:|----------------:|
| Beauty | 0.0100 | 6.04% | 3.14% | +2.89pp | 4.28% | 1.97% | +2.31pp | 8.03% | +3.20pp | 10.18% | +2.70pp | 21.55% |
| Toys   | 0.0010 | 7.80% | 4.17% | +3.63pp | 5.42% | 2.88% | +2.53pp | 10.67% | +4.63pp | 14.00% | +5.41pp | 23.33% |
| Sports | 0.0000 | 3.33% | 2.04% | +1.29pp | 2.29% | 1.39% | +0.90pp | 4.73% | +1.62pp | 6.25% | +1.51pp | 14.13% |

### SASRec vs BSARec base 比較（Normalized Search Gate）

| Dataset | SASRec+Gate R@5 | SASRec base R@5 | BSARec+Gate R@5 | BSARec base R@5 | SASRec Gain | BSARec Gain |
|---------|----------------:|----------------:|----------------:|----------------:|------------:|------------:|
| Beauty | 6.04% | 3.14% | 7.87% | 7.01% | +2.89pp | +0.86pp |
| Toys   | 7.80% | 4.17% | 9.25% | 7.90% | +3.63pp | +1.35pp |
| Sports | 3.33% | 2.04% | 4.77% | 4.12% | +1.29pp | +0.65pp |

**解釈**:

- SASRec base では BM25 anchor search の追加が **+1.29〜+3.63pp** と非常に大きい。弱い sequential model ほど search evidence の補完効果が大きいという先行分析（hybrid_candidate_experiment）と一致。
- BSARec base では gain が +0.65〜+1.35pp と小さい。BSARec 自体が強いため、search-only では取れない hit を多く持つため。
- SASRec+Gate の絶対値は BSARec+Gate を全 dataset で下回る（beauty: 6.04% vs 7.87%）。BSARec の ID-based 系列学習が固有に重要。
- @10/@20 でも SASRec は大きく改善する（Beauty: base 4.83% → +3.20pp @ @10）。SASRec の top-5 外にも検索候補が有効。
- 実行スクリプト: `scripts/run_sasrec_search_gate.sh`（`EXPORT_SASREC=true` で prediction 再生成）

---

## Simple Search-Evidence Injection 実験

> 手法の複雑さを削減し、シンプルなベースラインでも SOTA を達成できるかを検証。
> 4 手法 × 2 base model × 3 dataset の全組み合わせを `official_validation` プロトコルで評価。
> 詳細 CSV: `outputs/search_explainability/{dataset}/simple_{method}_{model}_selected.csv`

### 手法の複雑さ対比

| 手法 | 学習 | パラメータ数 | 数式 |
|------|:----:|:-----------:|------|
| `rrf_w_grid` | なし（grid search のみ） | 1 (w) | `base_score_norm + w · norm_search_rrf` |
| `two_scalar` | あり | 2 (α, w) | `α · base_score_norm + w · e_search` |
| `linear_gate` | あり | n_gate + 1 | `α · base_rrf + sigmoid(v·history) · e_search` |
| `fixed_search_no_gate` | あり | delta_base MLP + 1 (w) | `α · base_rrf + Δ_base(features) + w · e_search` |
| `normalized_search_gate` (proposed) | あり | gate MLP + delta_base MLP | `α · base_rrf + Δ_base + gate(H) · e_search` |

### BSARec base の結果（Recall@5）

| Method | Beauty | Δ | Toys | Δ | Sports | Δ |
|--------|-------:|--:|-----:|--:|-------:|--:|
| BSARec base          | 7.01% | — | 7.90% | — | 4.12% | — |
| `rrf_w_grid`（no training） | 7.61% | +0.60pp | 8.95% | +1.05pp | 4.57% | +0.46pp |
| `two_scalar`         | 5.28% | **−1.73pp** | 9.30% | +1.40pp | 4.70% | +0.58pp |
| `linear_gate`        | 5.45% | **−1.56pp** | 7.10% | **−0.79pp** | 2.86% | **−1.26pp** |
| `fixed_search_no_gate` | 7.68% | +0.68pp | 9.30% | +1.40pp | 4.72% | +0.60pp |
| `normalized_search_gate` | **7.87%** | **+0.86pp** | **9.25%** | +1.35pp | **4.77%** | **+0.65pp** |

### SASRec base の結果（Recall@5）

| Method | Beauty | Δ | Toys | Δ | Sports | Δ |
|--------|-------:|--:|-----:|--:|-------:|--:|
| SASRec base          | 3.14% | — | 4.17% | — | 2.04% | — |
| `rrf_w_grid`（no training） | 5.74% | +2.60pp | 7.43% | +3.27pp | 3.20% | +1.16pp |
| `two_scalar`         | 4.97% | +1.82pp | 6.44% | +2.28pp | 3.09% | +1.05pp |
| `linear_gate`        | 5.28% | +2.13pp | 6.98% | +2.81pp | 2.71% | +0.67pp |
| `fixed_search_no_gate` | 6.18% | **+3.03pp** | 7.59% | +3.43pp | 3.17% | +1.13pp |
| `normalized_search_gate` | 6.04% | +2.89pp | **7.80%** | **+3.63pp** | **3.33%** | **+1.29pp** |

### 発見と解釈

**発見 1: `rrf_w_grid`（学習不要）が全データセットで安定した改善**

- BSARec で +0.46〜+1.05pp、SASRec で +1.16〜+3.27pp
- 学習不要、1 パラメータ w のみ（validation で grid search）
- `fixed_search_no_gate` の gains の 65〜100% を達成

**発見 2: `two_scalar`・`linear_gate` は BSARec beauty で悪化**

- `two_scalar`（beauty: −1.73pp）・`linear_gate`（beauty: −1.56pp）は基準を下回る
- 原因: `base_score_norm` or `base_rrf`（スケール≈0.01）と `e_search`（[0,1]）のスケール不一致
- toys/SASRec では `two_scalar` が機能する（搜索信号が強い場合は学習で補正できる）

**発見 3: `fixed_search_no_gate` ≈ `normalized_search_gate`（精度面）**

| 比較 | Beauty | Toys | Sports |
|------|-------:|-----:|-------:|
| fixed_search_no_gate vs norm_gate (BSARec) | 7.68% vs 7.87% (−0.19pp) | 9.30% vs 9.25% (+0.05pp) | 4.72% vs 4.77% (−0.05pp) |
| fixed_search_no_gate vs norm_gate (SASRec) | 6.18% vs 6.04% (+0.14pp) | 7.59% vs 7.80% (−0.21pp) | 3.17% vs 3.33% (−0.16pp) |

→ gate は **精度**ではなく **検索貢献の制御・解釈可能性** のために存在する。

**論文への示唆**:

1. **シンプルな手法でも SOTA**: `fixed_search_no_gate`（base MLP + scalar w）は gate なしで `normalized_search_gate` とほぼ同等。SOTA 手法のほとんどの gain は gate ではなく「候補生成 + 基本的な検索証拠スコア注入」から来る。
2. **学習不要版も有効**: `rrf_w_grid` は0訓練でも SASRec で +3.27pp を達成。「検索で hit できるアイテムは ID-rec よりも先に search で上位に来る」という分析的主張を支持する。
3. **gate の論文上の位置づけ**: 精度最大化のためではなく、`gate · e_search` を通じて **どれだけ検索証拠に依存しているか** を明示的に制御・測定する機構として説明するのが正確。

実行スクリプト: `scripts/run_simple_methods.sh`
新実装: `search_gated_ranker.py` に `rrf_w_grid`（grid search），`two_scalar`，`linear_gate`，`--base_prior_col` オプションを追加。

---

## 残タスク

- [x] **Step 2**: GLoSS を filter_seen=True で再評価 → 統一プロトコル比較表
  - GLoSS-BM25: `src.gloss.idrec.evaluate_gloss_filtered`
  - GLoSS-Dense: `src.gloss.idrec.evaluate_gloss_dense_filtered`
  - LIS-Dense: `src.gloss.idrec.evaluate_dense_lis_idrec_protocol`
  - 出力: `outputs/search_explainability/summary/unified_protocol_main_results.csv`
- [ ] GLoSS-Dense × Dense-LIS の SEHR 計算（Dense model の hits vs Dense-LIS baseline、同一プロトコル）
- [x] search-easy / hard の履歴特徴分析と history-only router baseline
- [x] SASRec/BSARec × BM25 anchor candidate の hybrid accuracy experiment
- [x] memory-safe BSARec conservative reranking trial
- [x] Search-Gated Utility Ranker の実装
- [x] Search-Gated Utility Ranker を full field-aware setting で beauty/toys/sports 全実行
- [x] Search-Gated Utility Ranker の MLP / raw rank-feature variant sweep
- [x] Recovery / Damage、candidate coverage、candidate-type gate diagnostics
- [x] Source ablation、searchability-bin gate analysis、seed variance、paired randomization tests
- [x] SASRec base の Normalized Search Gate 実行（@5/@10/@20 評価）
- [x] Simple method 探索（rrf_w_grid / two_scalar / linear_gate / fixed_search_no_gate）
- [x] ML-1M での実験（BSARec / SASRec 学習 + rrf_w_grid / fixed_no_gate 評価）
- [ ] simple method で field-aware search（title+field）を使った再実験
- [ ] 図の論文向け仕上げ（LaTeX スタイル統一）
- [ ] LaTeX 原稿執筆
