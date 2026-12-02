# Judge round 4 (after v3-60k, "Beyond Poems")

Question: does reading classical prose make the poems make more sense (taste), without hurting form?

| group | role | poems |
|---|---|---|
| v3-60k | new: data v2 poems + prose, 50/50 per batch | 150 (after training) |
| v2-60k | same compute, poems only | 150 |
| v2-40k | ≈ the same number of poem passes (≈15 vs ≈12.5) | 150, `pool_v2-40k.jsonl` (seed 4 sample of its 500 form-test poems) |
| long20k | anchor (in every round, catches judge drift) | 150 |
| real | random real poems | 150 |

Blind, fresh judge helpers, same rubric as rounds 3–3c (`judge/PROMPT.md`).
藏头诗: 3 rounds over the same 50 heads, seeds 2000+i / 3000+i / 4000+i, 4 models per round (see PLAN.md "Evaluation plan after v3-60k").
