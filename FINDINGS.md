# Findings

What I learned from training small GPTs (18–30M parameters) from scratch on classical Chinese poems, as questions and answers. Each answer gives the numbers, what they mean, and what they don't prove. Every run, with all settings: [checkpoints/EXPERIMENTS.md](checkpoints/EXPERIMENTS.md). Chinese terms: [glossary in the README](README.md#glossary-for-english-readers).

**How models are compared** (details in the [README](README.md#how-a-model-is-judged-loss-is-not-the-only-standard)): fair loss (every held-out poem scored from its own first character) · form, checked by code against real poems as the yardstick · taste, a blind LLM judge, 150 poems per model with real poems mixed in.

---

## 1 · Is a lower loss a better poem? Not much.

![Loss vs. taste for four models](docs/loss_vs_taste.png)

From the first model to the bigger v2 models, loss fell by up to 0.16, and every gap between neighbours is beyond the noise (±0.01). Taste rose by 0.54, but **almost all of it came from one step: more data** (+0.38). Making the model 1.5× bigger, deeper or wider, cut the loss again for real (−0.04 to −0.06) and moved taste only +0.1 to +0.16, about one standard error, so possibly chance. Form didn't improve either: the deep model rhymes *less* often (75% vs 85%).

**What it means:** loss measures how well a model predicts the next character of real poems. Much of that is easy local patterns (which characters follow which), and a bigger model gets better at those without understanding more. A poem is judged as a whole. So I report loss, form and taste side by side and never pick a model by loss alone.

**Doesn't prove:** that size never helps. These are small models and one seed per run; a much bigger model might behave differently.

## 2 · What helped most: more steps, more data, or a bigger model?

| change (one per run) | loss | taste | verdict |
|---|---|---|---|
| more steps (5k → 20k), v1 data | 4.22 → 4.01, flat from ~16k | | helps until the data runs out |
| **more poems:** + 274k poems from later dynasties (less famous, same forms) | −0.10 | **+0.38** (≈ 4 standard errors) | **the biggest gain** |
| deeper (12 layers) or wider (512), ~30M parameters | −0.06 / −0.04 | +0.16 / +0.11 (≈ 1 SE) | loss yes, poems barely |

The data step also ran longer (60k steps vs 20k), but v1 had already stopped improving at ~16k steps, so the extra steps alone can't explain it. **Ordinary poems count:** the new poems are mostly unknown Ming and Qing verse, not masterpieces, and they still helped more than anything else.

## 3 · Does the training layout matter? Less than it first looked.

Three ways to turn poems into training windows: **packed** (random 128-character windows over all poems joined), **padded** (one poem per row), **document masking** (packed, but attention stops at each poem).

| layout | val loss during training | **fair loss** |
|---|---|---|
| packed | 4.005 | 3.934 |
| padded | **3.930** (looked best by 0.075) | 3.938 (a tie) |
| document masking | 3.982 | **3.908** (−0.026) |

Padding's lead was an artefact: its val rows always start at a poem's first character, while packed val windows start at random points, often mid-poem with almost no context. **With the same test for every model, padding ties packing.** Document masking's small real gain (−0.026) didn't show up in form or taste, so I kept the simplest layout.

**Lesson:** compare models only with the same test. This is why the fair loss exists.

## 4 · What did the model learn, and what not?

| (500 poems each) | real poems | v2 model (19M) |
|---|---|---|
| right shape (4 or 8 lines × 5 or 7 characters, punctuation) | 100% | 99% |
| rhyme (平水韵) | 88% | 85% |
| tone rules (平仄), all pass | 74% | **81%** |
| a character used ≥ 3 times | 3% | 10% |

- **Form is learned.** The models follow the tone rules *more* often than the real data does: many real poems are older-style verse without these rules, and the model copies the majority style a little too consistently.
- **Rhyme misses are near misses:** three rhyme characters agree and one drifts to a similar-sounding group. The model has never seen a rhyme table; it only knows which endings occur together.
- **Repeats** (年年有几年) are a typical small-model habit.
- **Meaning is the gap.** The judge's four taste scores, deep model vs real poems:

| | sense | coherence | imagery | feeling |
|---|---|---|---|---|
| real poems | 7.7 | 7.3 | 6.2 | 6.3 |
| v2 deep | 5.1 | 4.7 | 5.0 | 4.4 |
| gap | **2.6** | **2.6** | 1.2 | 1.9 |

The models produce good *images* (moon, pines, river clouds) but lines that don't parse and poems that drift between topics. That is what the next experiment targets (question 8).

## 5 · Can an LLM judge taste? Yes, after checking it.

Before trusting the judge, I gave it 250 shuffled poems, source hidden:
- **It ranks real poems in the expected order:** famous anthology poems 8.69 > little-known poems by master poets 7.53 > random real poems 6.83 > model poems 3.8–3.9.
- **It has a fame bias:** famous poems it *recognised* scored 9.13, the ones it didn't 7.42. Model poems are never recognised, so they are compared only with each other and with random real poems.
- **Small open models can't do it yet:**

  | | Qwen2.5-7B | Qwen2.5-14B | DeepSeek | main judge (Claude) |
  |---|---|---|---|---|
  | rank agreement with the main judge | 0.60 | 0.74 | **0.91** | 1 |
  | a random real poem beats a model poem | 67% | 72% | 87% | 96% |
  | sense of model poems | 8.0 (calls word salad fluent) | 4.4 | 4.4 | 4.1 |

  The 14B model stops praising nonsense, but it scores *everything* low (random real poems 4.25 instead of 6.83), so real and model poems blur together. A bigger judge is not just stricter, it has to separate better.
- **A second strong judge agrees:** DeepSeek gives every group almost the same score as Claude (within 0.4) and agrees on the ranking at 0.91. Two very different models (one trained mostly on English, one on far more Chinese) reaching the same verdict is the best evidence that the taste score measures the poems, not one model's preferences.
- **Check that the judge scored the right poem:** in one batch of 50, DeepSeek slipped one line and from then on described the *next* poem; I caught it because each reason quotes phrases that must come from its own poem. Any judge that answers a long list in one reply needs this check.
- **50 poems per model is not enough:** the order of the top three models flipped between two rounds of 50. With 150 per model (3 rounds pooled, fresh judges, the same anchor model in every round) the standard error is about ±0.09.

## 6 · Does it copy real poems? No.

Every generated line was searched in all 500,590 real poems: 1–3 of ~950 lines per model appear word for word. The models write new lines.

## 7 · Acrostic poems (藏头诗): does a constraint change the ranking? Yes.

50 heads that no real poem uses (idioms, wishes, modern words such as 人工智能 "artificial intelligence", nature words), the same seed per head for every model, so each head is a paired contest.
- **The wider model wins under the constraint** (taste 4.60, best on 20 of 50 heads), although the deeper one tied or led in free poems. Paired difference deep − wide: −0.25 ± 0.15. A hypothesis: width helps when the model must fit a given character into a line.
- **Wishes and modern words are hardest** (≈ 3.7–4.4): characters like 健康 "health" or 智能 "intelligence" are rare in classical poems, so the model writes awkward lines around them. Nature heads are easiest (up to 5.75).

## 8 · Does reading classical prose help? Not the way I tried it.

**Hypothesis:** a model that only reads poems learns the form but not the meaning, like a child who memorised poems without reading anything else. Question 4 points the same way: sense and coherence have the biggest gap. So data v3 adds **55.5M characters of classical prose** (histories, philosophers, essays), half of every training batch, with a tag (`<POEM>` / `<PROSE>`) before each text; the poem test sets stay exactly the same. Called "Beyond Poems", after 功夫在诗外, "the real skill of poetry lies outside poetry".

Then four follow-ups, each changing one thing: 2.5× the steps (150k), 12 layers, width 512, a 256-character window. Everything compared with the poems-only v2-60k (same compute as v3-60k) and v2-40k (about the same number of passes over the poems). Full tables: [judge/round5/README.md](judge/round5/README.md).

![Poems-only vs. + prose: loss and taste](docs/prose_vs_poems.png)

| model | fair loss ↓ | rhyme | repeats ↓ | **free taste** | nonsense (of 150) | **藏头诗 taste** |
|---|---|---|---|---|---|---|
| **v2-60k** (poems only) | **3.707** | **82%** | 10% | **4.85 ± 0.09** | **10** | **4.72 ± 0.09** |
| v2-40k (poems only) | 3.737 | 80% | 9% | 4.51 | 20 | 4.44 |
| v3-wide512 | 3.730 | 72% | 12% | 4.50 | 23 | 4.58 |
| v3-win256 | 3.763 | 79% | 12% | 4.38 | 21 | 4.55 |
| v3-150k | 3.736 | 79% | 12% | 4.24 | 29 | 4.47 |
| v3-deep12 | 3.720 | 79% | 11% | 4.17 | 39 | 4.37 |
| v3-60k | 3.799 | 79% | 13% | **3.99** | **46** | 4.41 |

- **No v3 model beats the poems-only model on anything.** Loss, rhyme, repeats, free taste and 藏头诗 taste all favour v2-60k. The gap in free taste (0.35 to 0.86) is 3 to 7 standard errors of the difference, so it is not noise.
- **Sense got worse, not better:** v3-60k writes nonsense (sense ≤ 3) in 46 of 150 poems, v2-60k in 10. The thing prose was supposed to fix is exactly what it hurt.
- **Not just "fewer poem passes":** v3-60k saw the poems ≈12.5 times, v2-40k ≈17 times, yet v3-60k is 0.5 worse in taste. More steps help (v3-150k, ≈31 passes, +0.25) but still don't reach v2-40k.
- **Width helps most, depth least, again:** the wide model is the best v3 model in both taste tests (as in v2's 藏头诗 test), while the deep model has the best v3 loss and the second-worst taste. **Loss and taste disagree once more** (question 1).
- **The longer window gives nothing for loss:** at 120k steps v3-150k has read exactly as many characters as v3-win256 and has the lower loss (3.748 vs 3.763). Its small taste edge (4.38 vs 4.24) is within noise.
- **A replication:** the two anchor models were judged again by new judges in round 5; the 藏头诗 gap between them moved from −0.28 to −0.31.

**What it means:** at this size (19–30M parameters), half of the training budget spent on prose is half not spent on poems, and the prose doesn’t come back as meaning. One possible reason was that the tags let the model keep two separate modes; the follow-up below tests it.

**Follow-up (v4): do the tags keep two separate modes, and does a poem fine-tune help?** Full tables: [judge/round6/README.md](judge/round6/README.md), tag checks in [EXPERIMENTS.md](checkpoints/EXPERIMENTS.md).

- **The tags really are a mode switch.** Starting a test poem with `<PROSE>` instead of `<POEM>` raises v3's poem loss by +0.35. Putting 60 characters of real prose before each poem raises v3-win256's loss by +0.67: with pure windows it never saw prose followed by a poem.
- **Mixed windows fix the switch, not the poems.** M1 trains on windows of one prose block + whole poems (tags kept); prose in front now costs only +0.18. M2 uses one shared marker for everything; after prose it expects more prose (+0.81), since nothing says "a poem starts here". But neither writes better poems than v3-win256: fair loss 3.776 / 3.767 vs 3.763, free taste 4.31 / 4.23 vs 4.32.
- **A short poem-only fine-tune is what helps the prose models:** 5,000 steps with a learning rate falling to 0 raise free taste by about +0.3 (v3-win256 4.32 → 4.65, M1 → 4.60, M2 → 4.55), closing most of the gap to poems-only.
- **Poems-only still wins:** the same fine-tune on v2-60k gives the best model of the project: fair loss 3.669, free taste 4.76, 藏头诗 4.82. Mixing made no measurable difference before or after the fine-tune.

| model (round 6, same judges) | fair loss ↓ | free taste | nonsense | 藏头诗 taste |
|---|---|---|---|---|
| **ft-v2-60k** (poems only + fine-tune) | **3.669** | **4.76 ± 0.09** | **17** | **4.82 ± 0.09** |
| v2-60k | 3.707 | 4.70 | 19 | 4.67 |
| ft-v3-win256 | 3.704 | 4.65 | 27 | 4.56 |
| ft-m1 (blocks, two tags) | 3.718 | 4.60 | 25 | 4.49 |
| ft-m2 (blocks, one marker) | 3.709 | 4.55 | 18 | 4.57 |
| v3-win256 / M1 / M2 before fine-tune | 3.763 / 3.776 / 3.767 | 4.32 / 4.31 / 4.23 | 30 / 28 / 35 | 4.52 / 4.39 / 4.44 |

(Round 6 used new judges and new samples; v2-60k's free taste moved from 4.85 in round 5 to 4.70, so compare within a round.)

**Judged side by side, the gap is clearer.** In [round 6b](judge/acrostic_r6g/README.md) the same 1,200 藏头诗 were judged again, each head's 8 poems shown together and ranked. Poems-only models rank 3.3–3.6 (of 8), every prose model 4.6–5.1; ft-v2-60k beats ft-m2 for 73% of heads. The two methods agree on the model order (rank correlation 0.74).

**Follow-up (data v5): prose or more poems, at the same data size?** Until now the prose came on top of the poems. Data v5 holds the size fixed: the v1 poems (8.4M characters) + 10.9M of prose = exactly v2's 19.3M of poems. Full tables: [judge/round7/README.md](judge/round7/README.md).

| model (round 7, same judges) | fair loss, v1 val ↓ | free taste | nonsense (of 100) | 藏头诗 average rank (of 3) |
|---|---|---|---|---|
| **v2-60k** (v1 + more poems) | **3.833** | **4.72 ± 0.12** | 15 | **1.65** |
| v1-60k (nothing added) | 3.911 | 4.71 ± 0.11 | **11** | 2.06 |
| v5-60k (v1 + prose, same size) | 3.963 | 4.09 ± 0.11 | 28 | 2.29 |

- **Prose loses even at equal size, and to nothing at all:** v5-60k is last on loss, free taste (−0.62 vs v1-60k) and 藏头诗; nonsense more than doubles.
- **The prose does stop overfitting** (train/val gap 0.31 vs 0.63; v1-60k's best checkpoint is at step 42,750), and the training-time val even favoured v5. The fair loss and the judges did not: **less overfitting is not better poems.**
- **More poems pay off in the harder task:** v2-60k ties v1-60k on free poems but wins the 藏头诗 side by side (65% of heads, nonsense 5 vs 19).

**Doesn't prove:** that prose never helps. The ratio (50/50), the tags and the model size were each tried once, with one seed per run.

## Limitations
- **One seed per run.** The spread between seeds is not measured, so I treat loss gaps under ~0.02 and taste gaps under ~0.2 as unproven.
- **One main judge, one cross-check.** Taste comes from Claude with my rubric, cross-checked by DeepSeek (agreement 0.91). Both are LLMs and share some biases (both favour poems they recognise).
- **Taste is far below real poems** (≈ 4.8 vs 6.9). Everything here is about small steps at the low end.
- **Sampling at temperature 1.0 only.** Lower temperatures would give safer, more repetitive poems; not compared.

## Poems

**Best (judge 7.75, copy-checked: no line exists in any real poem)**
> 寒松鹤影清，相对忽忘情。矫首人间世，吾心到太清。
>
> *Cold pines, a crane's clear shadow; facing them I forget myself. I lift my head above the human world: my heart has reached the great clarity.* (v2, 19M)

> 一泓凝碧绝纤埃，二月芳菲燕子来。旧日芜城新草色，凭谁说向凤凰台。
>
> *A pool of still green without a speck of dust; in the second month the blossoms open and the swallows return. New grass over the ruined city of old: who will carry the news to Phoenix Terrace?* (v2 deep, 30M)

**Typical (judge 4.75, the deep model's median)**
> 二月风光似未阑，向人脉脉倚阑干。慇懃把酒酬芳景，徙倚薰笼试早寒。乱世往来真左计，浮生消息是豪端。十年久病卢生懒，七水疏狂不自宽。
>
> *The light of the second month is not yet spent; tenderly I lean on the railing. I raise my wine to the fair scene, then stand by the incense warmer, testing the early cold. Coming and going in troubled times was a foolish plan; news of this floating life is [unclear]. Ten years ill, Master Lu is weary; [unclear], restless, I find no ease.*
>
> Judge: a spring scene, then a jump to chaos and illness; two phrases feel invented. This is what a 4.8 looks like: a good first half, then drift.

**Worst (judge 3)**
> 女病妻愁曝背窗，煖蛾飞过肉生缸。愿看出地红千点，暗把初来一半腔。
>
> *Daughter sick, wife worried, warming their backs at the window; a moth flies past, [meat grows in the jar?]. I wish to see a thousand red points rise from the ground, [secretly half a ___ of the first arrival?].*
>
> Judge: the first line works, then 肉生缸 and 一半腔 make no sense. The form is perfect, the meaning isn't.

**Best acrostic** (head 春江花月 "spring, river, flowers, moon", v2 wide, judge 7.5)
> 春梦醒时渔唱尽，江云漠漠草茫茫。花残汉苑莺声老，月照秦台雁影长。
>
> *When the spring dream ends, the fishermen's songs are gone; river clouds hang thick, the grass stretches without end. Flowers fade in the Han gardens, the orioles' song grows old; the moon shines on the Qin terrace, and the wild geese cast long shadows.*

---
Charts: `docs/make_chart.py` and `docs/make_chart_prose.py` (numbers from EXPERIMENTS.md and judge/round5/README.md).
