# V4W oracle diagnosis (inference only)

Sets: f3d5_all=316, book_clean=312, same_tree=2000, oracle_train20k=20,000 seeded rows. Models V2b/r3/r5.

## D1 f3d5_all (n=316)

| model | CE3 | mean p_draw | CE2 cond | AUC | sign | ECE |
|---|---|---|---|---|---|---|
| V2b | 0.998708 | 0.223069 | 0.746258 | 0.0 | 0.5158 | 0.3853 |
| r3 | 1.016977 | 0.225658 | 0.761183 | 0.0 | 0.5 | 0.3925 |
| r5 | 1.007579 | 0.223633 | 0.754394 | 0.0 | 0.4968 | 0.3869 |
| r1 | 0.975301 | 0.227338 | 0.717334 | 0.0 | 0.5538 | 0.3776 |
| r2 | 1.006327 | 0.225573 | 0.750646 | 0.0 | 0.5253 | 0.3896 |
| r4 | 1.000102 | 0.223327 | 0.747311 | 0.0 | 0.5253 | 0.3849 |
| r6 | 0.996158 | 0.225537 | 0.740522 | 0.0 | 0.4968 | 0.3846 |

- V2b ply: 1-10 n=48 ce3=0.9249 draw=0.23 auc=0.0; 11-20 n=90 ce3=0.9726 draw=0.2267 auc=0.0; 21-30 n=90 ce3=1.0159 draw=0.2225 auc=0.0; 31-+ n=88 ce3=1.0481 draw=0.2161 auc=0.0
- r3 ply: 1-10 n=48 ce3=0.9421 draw=0.2335 auc=0.0; 11-20 n=90 ce3=1.004 draw=0.2294 auc=0.0; 21-30 n=90 ce3=1.0303 draw=0.2254 auc=0.0; 31-+ n=88 ce3=1.0574 draw=0.2179 auc=0.0
- r5 ply: 1-10 n=48 ce3=0.9453 draw=0.2317 auc=0.0; 11-20 n=90 ce3=0.9892 draw=0.2273 auc=0.0; 21-30 n=90 ce3=1.0163 draw=0.2228 auc=0.0; 31-+ n=88 ce3=1.0515 draw=0.2163 auc=0.0
- r1 ply: 1-10 n=48 ce3=0.8875 draw=0.2334 auc=0.0; 11-20 n=90 ce3=0.9499 draw=0.2309 auc=0.0; 21-30 n=90 ce3=0.9906 draw=0.2279 auc=0.0; 31-+ n=88 ce3=1.0335 draw=0.2198 auc=0.0
- r2 ply: 1-10 n=48 ce3=0.9056 draw=0.2324 auc=0.0; 11-20 n=90 ce3=0.9912 draw=0.2291 auc=0.0; 21-30 n=90 ce3=1.0272 draw=0.2252 auc=0.0; 31-+ n=88 ce3=1.0554 draw=0.2186 auc=0.0
- r4 ply: 1-10 n=48 ce3=0.9211 draw=0.2315 auc=0.0; 11-20 n=90 ce3=0.9759 draw=0.2274 auc=0.0; 21-30 n=90 ce3=1.0171 draw=0.2222 auc=0.0; 31-+ n=88 ce3=1.0506 draw=0.2158 auc=0.0
- r6 ply: 1-10 n=48 ce3=0.9336 draw=0.2328 auc=0.0; 11-20 n=90 ce3=0.9788 draw=0.2292 auc=0.0; 21-30 n=90 ce3=1.0033 draw=0.2252 auc=0.0; 31-+ n=88 ce3=1.0407 draw=0.2181 auc=0.0

Implication: all 316 labels are -1 (legacy inverted build), so AUC 0.0/sign ~0.5 are degenerate; CE ~1.0 is close to ln(3)=1.099 with 0.22 draw mass.

## D1 book_clean (n=312)

| model | CE3 | mean p_draw | CE2 cond | AUC | sign | ECE |
|---|---|---|---|---|---|---|
| V2b | 0.99957 | 0.222966 | 0.747254 | 0.0 | 0.516 | 0.3855 |
| r3 | 1.017917 | 0.225531 | 0.762287 | 0.0 | 0.4968 | 0.3928 |
| r5 | 1.008249 | 0.223503 | 0.755233 | 0.0 | 0.4968 | 0.387 |
| r1 | 0.976035 | 0.227297 | 0.718121 | 0.0 | 0.5513 | 0.3778 |
| r2 | 1.006739 | 0.225476 | 0.751182 | 0.0 | 0.5256 | 0.3896 |
| r4 | 1.0014 | 0.223223 | 0.748743 | 0.0 | 0.5224 | 0.3853 |
| r6 | 0.996913 | 0.225419 | 0.741428 | 0.0 | 0.4936 | 0.3848 |

- V2b ply: 1-10 n=44 ce3=0.9243 draw=0.2299 auc=0.0; 11-20 n=90 ce3=0.9726 draw=0.2267 auc=0.0; 21-30 n=90 ce3=1.0159 draw=0.2225 auc=0.0; 31-+ n=88 ce3=1.0481 draw=0.2161 auc=0.0
- r3 ply: 1-10 n=44 ce3=0.942 draw=0.2333 auc=0.0; 11-20 n=90 ce3=1.004 draw=0.2294 auc=0.0; 21-30 n=90 ce3=1.0303 draw=0.2254 auc=0.0; 31-+ n=88 ce3=1.0574 draw=0.2179 auc=0.0
- r5 ply: 1-10 n=44 ce3=0.9444 draw=0.2315 auc=0.0; 11-20 n=90 ce3=0.9892 draw=0.2273 auc=0.0; 21-30 n=90 ce3=1.0163 draw=0.2228 auc=0.0; 31-+ n=88 ce3=1.0515 draw=0.2163 auc=0.0
- r1 ply: 1-10 n=44 ce3=0.8848 draw=0.2336 auc=0.0; 11-20 n=90 ce3=0.9499 draw=0.2309 auc=0.0; 21-30 n=90 ce3=0.9906 draw=0.2279 auc=0.0; 31-+ n=88 ce3=1.0335 draw=0.2198 auc=0.0
- r2 ply: 1-10 n=44 ce3=0.8993 draw=0.2323 auc=0.0; 11-20 n=90 ce3=0.9912 draw=0.2291 auc=0.0; 21-30 n=90 ce3=1.0272 draw=0.2252 auc=0.0; 31-+ n=88 ce3=1.0554 draw=0.2186 auc=0.0
- r4 ply: 1-10 n=44 ce3=0.9231 draw=0.2315 auc=0.0; 11-20 n=90 ce3=0.9759 draw=0.2274 auc=0.0; 21-30 n=90 ce3=1.0171 draw=0.2222 auc=0.0; 31-+ n=88 ce3=1.0506 draw=0.2158 auc=0.0
- r6 ply: 1-10 n=44 ce3=0.9332 draw=0.2327 auc=0.0; 11-20 n=90 ce3=0.9788 draw=0.2292 auc=0.0; 21-30 n=90 ce3=1.0033 draw=0.2252 auc=0.0; 31-+ n=88 ce3=1.0407 draw=0.2181 auc=0.0

Implication: these 312 rows are all label -1 (legacy inverted build), so AUC/sign are degenerate and CE only says the draw mass is ~0.22 on decisive positions.

## D1 same_tree (n=2000)

| model | CE3 | mean p_draw | CE2 cond | AUC | sign | ECE |
|---|---|---|---|---|---|---|
| V2b | 0.57614 | 0.214651 | 0.334497 | 1.0 | 1.0 | 0.3306 |
| r3 | 0.569271 | 0.214237 | 0.32816 | 1.0 | 1.0 | 0.3272 |
| r5 | 0.563187 | 0.213565 | 0.322935 | 1.0 | 0.9995 | 0.3238 |
| r1 | 0.554809 | 0.212454 | 0.315974 | 1.0 | 1.0 | 0.3197 |
| r2 | 0.555762 | 0.212534 | 0.316826 | 1.0 | 1.0 | 0.3202 |
| r4 | 0.557095 | 0.212731 | 0.317907 | 1.0 | 1.0 | 0.3208 |
| r6 | 0.564202 | 0.213647 | 0.323845 | 1.0 | 1.0 | 0.3241 |

- V2b ply: 1-10 n=18 ce3=0.722 draw=0.2276 auc=0.0; 11-20 n=207 ce3=0.6632 draw=0.2223 auc=0.0; 21-30 n=578 ce3=0.5788 draw=0.2153 auc=1.0; 31-+ n=1197 ce3=0.5576 draw=0.2128 auc=1.0
- r3 ply: 1-10 n=18 ce3=0.6607 draw=0.2231 auc=0.0; 11-20 n=207 ce3=0.6201 draw=0.22 auc=0.0; 21-30 n=578 ce3=0.5752 draw=0.2152 auc=1.0; 31-+ n=1197 ce3=0.5563 draw=0.2127 auc=1.0
- r5 ply: 1-10 n=18 ce3=0.633 draw=0.2206 auc=0.0; 11-20 n=207 ce3=0.5844 draw=0.2162 auc=0.0; 21-30 n=578 ce3=0.5696 draw=0.2145 auc=1.0; 31-+ n=1197 ce3=0.5553 draw=0.2126 auc=1.0
- r1 ply: 1-10 n=18 ce3=0.5648 draw=0.2139 auc=0.0; 11-20 n=207 ce3=0.5632 draw=0.2136 auc=0.0; 21-30 n=578 ce3=0.5558 draw=0.2126 auc=1.0; 31-+ n=1197 ce3=0.5527 draw=0.2122 auc=1.0
- r2 ply: 1-10 n=18 ce3=0.5708 draw=0.2146 auc=0.0; 11-20 n=207 ce3=0.5653 draw=0.2138 auc=0.0; 21-30 n=578 ce3=0.5579 draw=0.2128 auc=1.0; 31-+ n=1197 ce3=0.5529 draw=0.2122 auc=1.0
- r4 ply: 1-10 n=18 ce3=0.5767 draw=0.2152 auc=0.0; 11-20 n=207 ce3=0.5628 draw=0.2135 auc=0.0; 21-30 n=578 ce3=0.5617 draw=0.2133 auc=1.0; 31-+ n=1197 ce3=0.5536 draw=0.2123 auc=1.0
- r6 ply: 1-10 n=18 ce3=0.6324 draw=0.221 auc=0.0; 11-20 n=207 ce3=0.5911 draw=0.2169 auc=0.0; 21-30 n=578 ce3=0.5709 draw=0.2146 auc=1.0; 31-+ n=1197 ce3=0.5553 draw=0.2125 auc=1.0

Implication: draw mass stays ~0.22 and CE improves with ply because labels are perfectly colour-aligned, so the CE edge is a turn/colour alias, not antichess understanding.

## D1 f3d5_v2 (n=2000)

| model | CE3 | mean p_draw | CE2 cond | AUC | sign | ECE |
|---|---|---|---|---|---|---|
| V2b | 0.646262 | 0.220185 | 0.397517 | 0.9986 | 0.977 | 0.3209 |
| r3 | 0.666088 | 0.222097 | 0.414881 | 0.9943 | 0.958 | 0.3189 |
| r5 | 0.622416 | 0.219164 | 0.37498 | 0.9992 | 0.982 | 0.3286 |
| r1 | 0.699159 | 0.223989 | 0.445515 | 0.9791 | 0.907 | 0.3148 |
| r2 | 0.662235 | 0.221211 | 0.412173 | 0.993 | 0.9515 | 0.3108 |
| r4 | 0.634802 | 0.219203 | 0.387317 | 0.9956 | 0.966 | 0.3119 |
| r6 | 0.651852 | 0.221417 | 0.401522 | 0.9974 | 0.971 | 0.3207 |

- V2b ply: 1-10 n=106 ce3=0.8956 draw=0.2332 auc=0.851; 11-20 n=796 ce3=0.7011 draw=0.2248 auc=0.9983; 21-30 n=717 ce3=0.5938 draw=0.2168 auc=1.0; 31-+ n=381 ce3=0.5612 draw=0.2133 auc=1.0
- r3 ply: 1-10 n=106 ce3=0.9432 draw=0.2352 auc=0.6071; 11-20 n=796 ce3=0.7326 draw=0.2274 auc=0.9894; 21-30 n=717 ce3=0.6061 draw=0.2187 auc=1.0; 31-+ n=381 ce3=0.563 draw=0.2137 auc=1.0
- r5 ply: 1-10 n=106 ce3=0.8629 draw=0.2342 auc=0.8991; 11-20 n=796 ce3=0.6605 draw=0.2231 auc=0.9992; 21-30 n=717 ce3=0.579 draw=0.2159 auc=1.0; 31-+ n=381 ce3=0.5575 draw=0.213 auc=1.0
- r1 ply: 1-10 n=106 ce3=1.0385 draw=0.2337 auc=0.2859; 11-20 n=796 ce3=0.777 draw=0.2292 auc=0.9584; 21-30 n=717 ce3=0.6305 draw=0.2214 auc=0.9999; 31-+ n=381 ce3=0.5713 draw=0.2152 auc=1.0
- r2 ply: 1-10 n=106 ce3=0.9484 draw=0.2331 auc=0.5832; 11-20 n=796 ce3=0.7238 draw=0.226 auc=0.9876; 21-30 n=717 ce3=0.6027 draw=0.2179 auc=0.9999; 31-+ n=381 ce3=0.5661 draw=0.214 auc=1.0
- r4 ply: 1-10 n=106 ce3=0.9448 draw=0.233 auc=0.6025; 11-20 n=796 ce3=0.6782 draw=0.2234 auc=0.9952; 21-30 n=717 ce3=0.5824 draw=0.2159 auc=1.0; 31-+ n=381 ce3=0.5565 draw=0.2128 auc=1.0
- r6 ply: 1-10 n=106 ce3=0.9093 draw=0.2349 auc=0.7693; 11-20 n=796 ce3=0.7079 draw=0.2264 auc=0.9963; 21-30 n=717 ce3=0.599 draw=0.2181 auc=1.0; 31-+ n=381 ce3=0.5625 draw=0.2137 auc=1.0

Implication: same alias (won=black to move, lost=white to move), AUC ~0.99 is turn detection; r5 CE 0.622 is best but still a turn proxy.

## D1 oracle_train20k (n=20000)

| model | CE3 | mean p_draw | CE2 cond | AUC | sign | ECE |
|---|---|---|---|---|---|---|
| V2b | 0.63763 | 0.22004 | 0.389066 | 0.9991 | 0.9839 | 0.3308 |
| r3 | 0.62169 | 0.21968 | 0.373591 | 0.9999 | 0.9947 | 0.3431 |
| r5 | 0.608296 | 0.218477 | 0.36174 | 0.9998 | 0.9932 | 0.3347 |
| r1 | 0.593584 | 0.216617 | 0.349412 | 0.9997 | 0.9912 | 0.3269 |
| r2 | 0.597142 | 0.216717 | 0.352846 | 0.9998 | 0.9943 | 0.3299 |
| r4 | 0.586549 | 0.216016 | 0.343153 | 0.9999 | 0.9971 | 0.3292 |
| r6 | 0.609667 | 0.218571 | 0.36299 | 0.9999 | 0.9951 | 0.3375 |

- V2b ply: 1-10 n=34 ce3=0.8269 draw=0.2324 auc=0.975; 11-20 n=4526 ce3=0.7568 draw=0.2286 auc=0.9881; 21-30 n=8848 ce3=0.6272 draw=0.2199 auc=0.9999; 31-+ n=6592 ce3=0.5689 draw=0.2142 auc=1.0
- r3 ply: 1-10 n=34 ce3=0.7794 draw=0.2314 auc=1.0; 11-20 n=4526 ce3=0.7078 draw=0.2273 auc=0.9986; 21-30 n=8848 ce3=0.6177 draw=0.2198 auc=0.9999; 31-+ n=6592 ce3=0.5671 draw=0.2142 auc=1.0
- r5 ply: 1-10 n=34 ce3=0.7359 draw=0.2292 auc=1.0; 11-20 n=4526 ce3=0.6822 draw=0.2251 auc=0.9979; 21-30 n=8848 ce3=0.6033 draw=0.2185 auc=0.9999; 31-+ n=6592 ce3=0.5636 draw=0.2139 auc=1.0
- r1 ply: 1-10 n=34 ce3=0.7448 draw=0.2265 auc=0.9625; 11-20 n=4526 ce3=0.6528 draw=0.2217 auc=0.9971; 21-30 n=8848 ce3=0.5868 draw=0.2163 auc=0.9999; 31-+ n=6592 ce3=0.5612 draw=0.2135 auc=1.0
- r2 ply: 1-10 n=34 ce3=0.7458 draw=0.2276 auc=1.0; 11-20 n=4526 ce3=0.6616 draw=0.2223 auc=0.9985; 21-30 n=8848 ce3=0.591 draw=0.2165 auc=0.9999; 31-+ n=6592 ce3=0.5603 draw=0.2132 auc=1.0
- r4 ply: 1-10 n=34 ce3=0.6801 draw=0.2236 auc=1.0; 11-20 n=4526 ce3=0.632 draw=0.2204 auc=0.9994; 21-30 n=8848 ce3=0.583 draw=0.2159 auc=1.0; 31-+ n=6592 ce3=0.5596 draw=0.2132 auc=1.0
- r6 ply: 1-10 n=34 ce3=0.7508 draw=0.2301 auc=1.0; 11-20 n=4526 ce3=0.6849 draw=0.2256 auc=0.9988; 21-30 n=8848 ce3=0.6042 draw=0.2184 auc=0.9999; 31-+ n=6592 ce3=0.5646 draw=0.2139 auc=1.0

Implication: fresh method-B pool has the same colour alias, CE3 0.587-0.638 with ~0.22 draw mass on proven decisive rows.

## D2 gradient conflict (r5, 20x256, no step)

```
{"batch_rows": 256, "batches": 20, "cosine": 0.189033, "human_grad_norm": 0.009154, "oracle_grad_norm": 0.100561, "oracle_share_at_10pct": 0.5497}
```

Implication: cosine +0.189 means no conflict, but oracle value gradient is 11.0x the human norm and takes 55.0% of the total value gradient at 10% rows.

## D3 per-source loss (r5, 20 mixed batches)

```
{"human": {"legal": 0.005427, "policy": 0.479125, "share_of_abs_total": 0.7564, "value": 0.027248}, "oracle": {"kl": 0.021342, "legal": 0.005078, "policy": 0.074537, "share_of_abs_total": 0.2436, "value": 0.063895}}
```

Implication: human policy loss (0.479) dominates total share (75.6%), oracle contributes 24.4% via value (0.0639) and small KL (0.0213).

## D5 oracle CE vs Elo (known Elo only)

| model | Elo vs BEST/BEST-prev | f3d5_all CE3 | book_clean CE3 | same_tree CE3 |
|---|---|---|---|---|
| V2b | baseline | 0.998708 | 0.99957 | 0.57614 |
| r3 | +60.8 (vs r2) | 1.016977 | 1.017917 | 0.569271 |
| r5 | +10.4 (vs r3) | 1.007579 | 1.008249 | 0.563187 |
| r6 | -0.0 (vs r5) | 0.996158 | 0.996913 | 0.564202 |
| r1 | UNKNOWN | 0.975301 | 0.976035 | 0.554809 |
| r2 | UNKNOWN | 1.006327 | 1.006739 | 0.555762 |
| r4 | -26.7 (vs r3) | 1.000102 | 1.0014 | 0.557095 |

Implication: CE ranks r1 best and r3 worst while r3 gained +60.8 Elo, so oracle CE does not track Elo (n=7, rank correlation UNKNOWN; per-set correlation UNKNOWN because r1/r2 Elo missing).

## UNKNOWN

- D4 realised pool composition (CPU, S7), D6 per-tree/per-ply worst predictions (held-out is one tree only), D7 king tie-free table, D8 arena read savings: not measured yet.
- True antichess value signal of any set: every available set is either all-lost (legacy) or colour-aligned (per-tree), so a label-balanced multi-tree holdout was not measurable this session.
