# Algorithmic and modelling challenges of news recommender systems

Verification legend used in this file:
- Unmarked: read in the paper's full text or on its abstract page.
- **[snippet]**: seen only in a search-result summary; the paper itself was not opened.
- **[secondary]**: figure comes from a third-party summary or from another paper citing it.

Societal and normative issues, evaluation methodology and production engineering are out of scope. They are named only where they intersect (filter bubble, fairness, offline evaluation bias, 100 ms latency).

## What do the major surveys list as challenges?

### Takeaway
The surveys agree on a core set: permanent item cold-start from short article life, anonymous or sparse users, noisy click-only feedback, recency and popularity as dominant signals, and dynamic multi-faceted interests. The 2025 LLM survey adds credibility and hallucination, latency, weak multilingual support, and dataset over-reliance on MIND.

### Cited Findings

**Wu, Wu, Huang, Xie, "Personalized News Recommendation: Methods and Challenges"** (arXiv v3, Feb 2022). The arXiv page lists no journal; the ACM TOIS 2023 venue given in the assignment was not confirmed there — [arXiv](https://arxiv.org/abs/2106.08934). All points below are from the [full text](https://ar5iv.labs.arxiv.org/html/2106.08934), characters 0–200,000 of 233,759.
- It organises the field by core problem (news modelling, user modelling, ranking, training, evaluation, responsibility) rather than by CF/content/hybrid — [Wu et al.](https://ar5iv.labs.arxiv.org/html/2106.08934)
- News modelling: ID representations are hit because news "faces a severe cold-start problem"; graph news models struggle with new news having few connections; "many new entities and concepts" escape off-the-shelf knowledge bases — [Wu et al.](https://ar5iv.labs.arxiv.org/html/2106.08934)
- User modelling: clicks "are very noisy and may not necessarily indicate user interest"; RNNs are weak on global interest; news "may not be suitable to be modeled as a conventional sequential recommendation problem"; demographic and location features are privacy-sensitive and often inaccurate — [Wu et al.](https://ar5iv.labs.arxiv.org/html/2106.08934)
- Context: near-real-time CTR may be unavailable in some systems, and context features "may even have a stronger impact than personalized interest signals" (citing CTX) — [Wu et al.](https://ar5iv.labs.arxiv.org/html/2106.08934)
- Bias: DebiasRec and PP-Rec address position, size and popularity bias; exposure and selection bias are rarely studied; bias cannot be fully removed without unbiased reference data — [Wu et al.](https://ar5iv.labs.arxiv.org/html/2106.08934)
- Future directions (Sec. 10): deep news understanding (knowledge-aware PLMs, multimodal, unified publisher/popularity/recency features); universal user modelling (dislikes, reads, multi-grained interests); efficient ranking and long-term reward; hyperbolic representations; unified training with better negative sampling and offline+online learning; social context for breaking-news detection; security against poisoning; diversity; bias-free; fairness; content moderation — [Wu et al.](https://ar5iv.labs.arxiv.org/html/2106.08934)
- In the portion read, the survey praises PLMs but does not analyse their computational cost — [Wu et al.](https://ar5iv.labs.arxiv.org/html/2106.08934)

**Karimi, Jannach, Jugovac, "News recommender systems – Survey and roads ahead"** (IPM 2018) — [PDF](https://web-ainf.aau.at/pub/jannach/files/Journal_IPM_2018.pdf)
- Named challenge sections: user modelling (3.2), "permanent" cold-start and data sparsity (3.3), recency (3.4), diversity/novelty/serendipity (3.5), scalability (3.6) — [Karimi et al.](https://web-ainf.aau.at/pub/jannach/files/Journal_IPM_2018.pdf)
- Recency can enter at three stages: pre-filtering, recency modelling inside the algorithm, or post-filtering. How to set the threshold or decay factor is called an open question — [Karimi et al.](https://web-ainf.aau.at/pub/jannach/files/Journal_IPM_2018.pdf)
- Published thresholds vary widely, from articles of the last 6 hours to the last 20 days, with decay applied per second in some works and per hour in others; many papers do not report settings — [Karimi et al.](https://web-ainf.aau.at/pub/jannach/files/Journal_IPM_2018.pdf)
- Content-based methods appear in almost half of surveyed papers, yet relying on content alone can be insufficient; popularity and recency are "highly important" and hybrids are the method of choice for accuracy and CTR — [Karimi et al.](https://web-ainf.aau.at/pub/jannach/files/Journal_IPM_2018.pdf)
- Open items: relative weight of long- vs short-term preferences, hampered by lack of datasets with long histories; continuous deep-model updating, since new articles must be considered immediately — [Karimi et al.](https://web-ainf.aau.at/pub/jannach/files/Journal_IPM_2018.pdf)

**Raza & Ding, "News recommender system: a review of recent progress, challenges, and opportunities"** ([arXiv](https://arxiv.org/abs/2009.04964); Artificial Intelligence Review, 2022 **[snippet]**)
- Three named challenges: timeliness, user modelling, quality control of content. Cold-start and sparsity are skipped as already covered by earlier surveys — [Raza & Ding](https://arxiv.org/pdf/2009.04964)
- Domain contrasts: shelf-life of "minutes, hours or barely a few days"; thousands of incoming items per hour; requests above 100/sec with an expected response within 100 ms; consumption often anonymous — [Raza & Ding](https://arxiv.org/pdf/2009.04964)
- Implicit signals can mislead: long reading time may reflect fatigue or idleness rather than interest — [Raza & Ding](https://arxiv.org/pdf/2009.04964)
- Timeliness solution family: time-decay models and sliding windows — [Raza & Ding](https://arxiv.org/pdf/2009.04964)
- Content quality issues: duplication across URLs and sources, lack of semantics (slang and jargon), spamming and clickbait, and bias — [Raza & Ding](https://arxiv.org/pdf/2009.04964)
- Reading context is location, time, trending events, weather and mood; e.g. users uninterested in sport may want Olympic results — [Raza & Ding](https://arxiv.org/pdf/2009.04964)

**Wang, Liesaputra, Huang, "A Survey on LLM-based News Recommender Systems"** (arXiv, Feb 2025, preprint) — [abstract](https://arxiv.org/abs/2502.09797)
- Taxonomy: discriminative LLMs (BERT, RoBERTa, BART as encoders) vs generative LLMs (GPT-4, LLaMA, PaLM creating auxiliary text), across news-, user- and prediction-oriented modelling — [Wang et al.](https://arxiv.org/html/2502.09797)
- Challenges: MIND nearing overfitting; public datasets lack publisher, location and image fields; GLLM outputs "are not always credible"; context windows limit long documents; weak multilingual support; few GLLM user-modelling studies; high latency in one-tower designs; lack of accountability — [Wang et al.](https://arxiv.org/html/2502.09797)
- Experiments: MANNeR about 13% AUC above TANR on MIND; LKPNR about 7% average Recall above NAML on MIND; but on Adressa CAUM and LSTUR beat all LLM models on AUC, attributed to weak multilingual encoding — [Wang et al.](https://arxiv.org/html/2502.09797)
- Cost is stated only qualitatively; hallucination is named but not measured — [Wang et al.](https://arxiv.org/html/2502.09797)

### Inferences
- Older surveys treat scale and latency as the bottleneck; newer ones shift to credibility, cost per item and dataset monoculture. Cold-start is the constant across all of them.
- The LLM survey's headline gains coexist with Adressa results where non-LLM models win, so LLM superiority appears dataset- and language-dependent.

### Gaps
- Li & Wang, "A survey on personalized news recommendation technology" (2019): could not be located, so nothing from it is included.
- I found no second news-specific LLM survey from 2025–2026.

## Item cold-start and extreme news recency

### Takeaway
Most articles are effectively dead within about two days, though life varies 3–4x by category. Ablation and feature evidence shows time signals are among the strongest in the domain. I found no published figure for the share of test candidates that are new in MIND, Adressa or plista.

### Cited Findings

Lifetime numbers:
- MIND: survival time (first to last appearance in the dataset) is under two days for more than 84.5% of articles — [MIND paper](https://aclanthology.org/2020.acl-main.331.pdf)
- MIND, as cited later: about 80% of articles received their last click within 48 hours of publication — [LIME, 2025](https://arxiv.org/html/2508.13064). This differs from 84.5% and measures something different; the 80% wording does not appear in the MIND text I read.
- Four Norwegian newspapers (10,000 articles, more than 40M views): the two big papers are "heavily dominated" by articles under two days old, and clicks after five days are "almost ignorable"; one small paper has significant traffic up to 10 days — [Gulla & Marco](https://ceur-ws.org/Vol-1618/INRA_paper4.pdf)
- By category in that study, average age at view: News 0.6 days, Health about 2.2, Wine 2, Consumer 1.9. Some categories stay relevant 3–4x longer, which "severely questions" simple decay functions — [Gulla & Marco](https://ceur-ws.org/Vol-1618/INRA_paper4.pdf)
- Facebook generated almost 30% of the traffic to four-day-old articles at one paper, and extends life for some categories — [Gulla & Marco](https://ceur-ws.org/Vol-1618/INRA_paper4.pdf)
- Adressa topic-wise lifetimes: Consumer news over two weeks, Sport about 10 hours — [LIME, 2025](https://arxiv.org/html/2508.13064)
- Industry: median time for an article to reach 90% of its 30-day views is 2.6 days (top 5,000 posts per publisher, a couple of hundred publishers); above-average social traffic adds about 14 hours — [Parse.ly](https://parse.ly/data-on-article-lifespans/). Vendor data.
- Netflix comparison: interactions spread over roughly 32 months — [LIME, 2025](https://arxiv.org/html/2508.13064)

Half-life and decay:
- Article response rate is hypothesised to decay exponentially, f(t)=U·e^(Vt), half-life ln2/−V. Fits on NewsREEL 2017 (plista, 1–9 Feb 2016) show decay for all models except random on publisher B; parameters vary by publisher and model — [Kille & Albayrak, 2017](https://ceur-ws.org/Vol-1922/paper2.pdf)
- That paper measures decay of *model utility*, not of article clicks. Loss from not retraining is highest on day one, and it recommends updating models at least daily. Response rates level off once coverage reaches 50% — [Kille & Albayrak, 2017](https://ceur-ws.org/Vol-1922/paper2.pdf)

New-item arrival and share:
- plista publishers (Feb 2016): mean new articles per hour 19.8 (A), 1.0 (B), 7.0 (C), 7.2 (D) — [Kille & Albayrak, 2017](https://ceur-ws.org/Vol-1922/paper2.pdf)
- G1: over 100,000 new articles per month — [CHAMELEON](https://ar5iv.labs.arxiv.org/html/1904.10367)
- Only about 3% (Adressa) and 4% (G1) of clicks in each evaluation hour went to articles unseen in earlier training hours, under hourly retraining — [CHAMELEON](https://ar5iv.labs.arxiv.org/html/1904.10367)
- On Globo, 80.3% of test cases in the first fold are cold-start and 19.7% non-cold — [Gong & Zhu, SIGIR 2022](https://ar5iv.labs.arxiv.org/html/2205.06058) (authors and venue **[snippet]**). The definition differs from CHAMELEON's, so the two are not comparable.
- Across five domains in a 2026 LLM cold-start benchmark, 32–91% of cold-start targets are brand-new items with no training interactions, and single retrievers place the target in a 200-item pool only 4.6–22.9% of the time — [Dong et al., 2026](https://arxiv.org/abs/2606.29947). The abstract page does not break this out for news.

Why it is hard, and how much time signals matter:
- ID-based CF and low-rank factorisation are unsuitable because candidates expire quickly — [Okura et al., KDD 2017](https://research.lycorp.co.jp/en/publications/233)
- In the session model with implicit feedback, removing neutral temporal feedback gives the largest drop: Adressa HR@20 0.1658→0.1344, Globo 0.1852→0.1460, MIND 0.0495→0.0445 — [Gong & Zhu](https://ar5iv.labs.arxiv.org/html/2205.06058)
- RecSys Challenge 2024: CF models less effective, likely from the "severe cold-start problem"; top teams used GBDT ensembles with timeliness features. Removing future-information features cut AUC by 2–11.65 points for top teams — [Kruse et al.](https://arxiv.org/html/2409.20483v1)
- EB-NeRD baselines: most-clicks AUC 59.70, read-time 59.40, in-view 54.50, random 49.98 — [EB-NeRD](https://ar5iv.labs.arxiv.org/html/2410.03432)

Solution families:
- Content-first encoders: Okura et al. denoising autoencoder + RNN, online CTR +23% and duration +10% against a word-based system — [Okura et al.](https://research.lycorp.co.jp/en/publications/233)
- CF+content hybrids: Google News MinHash/PLSI/covisitation **[snippet]** ([Das et al.](https://www.www2007.cpsc.ucalgary.ca/papers/paper570.pdf)); a later content hybrid reported +30% CTR in a 10,000-user, 34-day A/B test **[secondary]** ([Controlled Personalization, 2025](https://arxiv.org/pdf/2510.09136))
- Exploration: LinUCB, 12.5% click lift over context-free bandit on 33M Yahoo events, with "dynamically changing pools of content" — [Li et al., WWW 2010](https://arxiv.org/abs/1003.0146)
- Lifetime-aware training: LANCER, up to about 40% accuracy gains on Adressa and MIND **[snippet]** — [LANCER, AAAI 2023](https://ojs.aaai.org/index.php/AAAI/article/view/25530)
- User-topic lifetime: LIME, click coverage within lifetime 90.08% (user-topic), 78.05% (topic), 55.88% (fixed); up to 12.67% AUC gain on Adressa with NRMS — [LIME](https://arxiv.org/html/2508.13064)
- Dynamic features: CHAMELEON recency (log2 of elapsed days) and novelty, normalised over a sliding one-hour window so they adapt to breaking news; β trades accuracy for novelty — [CHAMELEON](https://ar5iv.labs.arxiv.org/html/1904.10367)
- Content-to-latent mapping: ALMM on MIND beats Forbes and Oord in the cold setting, but absolute values are very low (MAP@10 0.0005) and BERT features were worse than TF-IDF — [Elgohary et al., 2025](https://arxiv.org/html/2508.01036)

### Inferences
- A two-day median-style life plus hourly arrivals means news cold-start is a permanent operating condition, not an edge case.
- Global decay is a weak fit: category-level differences of 3–4x favour learned or category-specific lifetimes, consistent with LIME's coverage gains.
- CHAMELEON's 3–4% against Globo's 80.3% shows "share of new items" depends entirely on retraining cadence and definition; any figure needs its protocol stated.
- The large leakage effect in RecSys 2024 implies that popularity after impression is highly predictive and that real-time popularity is valuable where it can be obtained legitimately.

### Gaps
- No published share of new candidates per impression for MIND, Adressa or plista. It could be computed from raw data, but I did not do so.
- No hour-level click half-life for articles in peer-reviewed form; Kille's fits are for model response rate, and I did not extract Table 2 parameters.
- The source of LIME's 80% figure could not be traced to the text of MIND.

## User cold-start, anonymous users, short sessions

### Takeaway
Sessions average under three clicks in public logs and about 9–11% of users have five or fewer clicks in MIND-style data. Those cold users score about 6 AUC points below heavy users. Session-based and popularity-backed models are the main responses.

### Cited Findings
- Users with ≤5 historical clicks: 11.08% on MIND and 8.69% on an industry dataset, with mean history length 36.72 and 226.49 — [BigFair, Wu et al.](https://arxiv.org/pdf/2202.13607)
- Cold-user AUC on MIND: NRMS 63.29 vs 69.64 for heavy users; PLM-NR (UniLM) 65.32 vs 71.23. Big models show larger unfairness scores (0.32–0.37 vs 0.03–0.06) — [BigFair](https://arxiv.org/pdf/2202.13607)
- MIND's users were sampled from those with at least 5 clicks in the window **[snippet]** ([Kaggle description](https://www.kaggle.com/datasets/arashnic/mind-news-dataset)), so true cold-user share on the platform is probably understated.
- Unseen vs overlap users on MIND: only slightly lower AUC (NRMS 67.41 vs 68.23 in the MIND paper's table layout), with no significant MRR/nDCG difference. Content-derived user vectors transfer to new users — [MIND paper](https://aclanthology.org/2020.acl-main.331.pdf)
- Average clicks per session: G1 2.84, Adressa 2.70, with about 3.2 and 3.1 sessions per user — [CHAMELEON](https://ar5iv.labs.arxiv.org/html/1904.10367); 2.69 / 2.79 / 2.38 for Globo / Adressa / MIND after preprocessing — [Gong & Zhu](https://ar5iv.labs.arxiv.org/html/2205.06058)
- plista publishers show 3.3–14.1 interactions per session on average, with large variance — [Kille & Albayrak](https://ceur-ws.org/Vol-1922/paper2.pdf)
- "Extreme user cold-start": CHAMELEON models only session-level interests because many users are anonymous — [CHAMELEON](https://ar5iv.labs.arxiv.org/html/1904.10367)
- First-time users are "not uncommon"; fallback signals include location, time of day, referrer, device and demographics; YourNews shows recent articles first; Lin et al. use an implicit expert network; Garcin et al. context trees suit one-time users — [Karimi et al.](https://web-ainf.aau.at/pub/jannach/files/Journal_IPM_2018.pdf)
- Session-based baselines compared on news: CBCF, STAN, GRU4Rec, SASRec, SRGNN, SGNNHN, STAMP, CPRS; the proposed model peaks at input length 1–2 against 3 for others on Globo — [Gong & Zhu](https://ar5iv.labs.arxiv.org/html/2205.06058)
- Popularity backstop: PP-Rec tests users with 0, 1, 3, 5 clicks and claims significant wins over personalised models (figure only, no exact numbers) — [PP-Rec](https://ar5iv.labs.arxiv.org/html/2106.01300)
- BigFair uses self-distillation to improve cold-user results without hurting heavy users — [BigFair](https://arxiv.org/pdf/2202.13607)
- LLM-generated histories: GENRE adds synthetic content for users with ≤5 items, raising AUC from 59.24 to 60.21 (NAML) and 59.49 to 59.88 (NRMS) — [ONCE](https://ar5iv.labs.arxiv.org/html/2305.06566)

### Inferences
- MIND's small overlap/unseen gap shows content-based user encoding handles the unseen-user case, but not the short-history case: history length drives the roughly 6-point gap, not ID novelty.
- Published cold-user shares are lower bounds for anonymous-heavy sites because logged datasets exclude or fragment one-off visitors.

### Gaps
- I found no reliable published percentage of one-time or anonymous visitors for news sites. Statements exist only qualitatively.
- Exact BigFair table alignment was recovered from a jumbled layout: its #clicks of 3,383,656 and #impressions of 2,232,748 are far below the 24M clicks and 15.8M impressions reported elsewhere for MIND, so it likely uses a subset or different counting.

## Data sparsity, implicit feedback, clickbait, bias

### Takeaway
News has no ratings, so models learn from clicks that overstate interest. Dwell-normalised, multi-signal training gives measurable lifts, while position and exposure bias are under-studied relative to their likely effect.

### Cited Findings
- No explicit ratings exist, so interest is inferred from clicks — [MIND paper](https://aclanthology.org/2020.acl-main.331.pdf)
- Sparsity approaches: "potential consumption" imputation, Twitter and social signals, implicit virtual expert networks, Linked Data, post-read action correlation (Agarwal et al.), and bandits — [Karimi et al.](https://web-ainf.aau.at/pub/jannach/files/Journal_IPM_2018.pdf)
- Clickbait gap: attractive exposure features can cheat a click. Counterfactual inference removes the direct effect of exposure features on click, using click feedback only — [Wang et al., SIGIR 2021](https://arxiv.org/abs/2009.09945)
- High shares of very short reads (under 10 s) may signal clickbait — [Wu et al.](https://ar5iv.labs.arxiv.org/html/2106.08934)
- CPRS uses personalised reading speed rather than raw dwell, since longer articles take longer; AUC 64.78 vs 63.24 (dwell weighting) vs 62.59 (NRMS) **[secondary]** — [CPRS, IJCAI 2020](https://www.ijcai.org/proceedings/2020/418)
- FeedRec uses explicit and implicit feedback with strong-to-weak attention and joint click/finish/dwell prediction **[snippet]** — [FeedRec](https://arxiv.org/abs/2102.04903v2)
- HyperNews jointly predicts recommendation and active time **[snippet]** — [HyperNews, IJCAI 2020](https://www.ijcai.org/proceedings/2020/482)
- Dwell as positive feedback, bucketed by floor(log2 t): removing it loses 2.4% HR and 5.5% NDCG on Adressa, 1.9% and 3.1% on Globo — [Gong & Zhu](https://ar5iv.labs.arxiv.org/html/2205.06058)
- Negative feedback: true impressions are often unavailable, so unclicked lists are inferred from publish-time proximity; overlap with real MIND impressions is only 0.0062 Jaccard vs 0.0044 for random. Removing negative feedback barely changes Adressa HR — [Gong & Zhu](https://ar5iv.labs.arxiv.org/html/2205.06058)
- A dedicated negative-feedback method exists **[snippet, title only]** — [Neural News Recommendation with Negative Feedback](https://arxiv.org/abs/2101.04328v1)
- Position bias: DebiasGAN pairs a bias-aware and a bias-invariant click model trained on randomised positions, with adversarial removal of position information; the abstract gives no effect size — [DebiasGAN](https://arxiv.org/abs/2106.06258)
- Layout effects: IMRec argues that clicks depend on the visual impression and layout, and builds IM-MIND — [IMRec, MM 2021](https://ar5iv.arxiv.org/html/2109.12651) **[snippet]**
- EB-NeRD records read time and scroll per impression and click, but publishes no distributions — [EB-NeRD](https://ar5iv.labs.arxiv.org/html/2410.03432)
- Offline data is biased by predecessor recommenders, and few works report online results (intersects evaluation) — [Wu et al.](https://ar5iv.labs.arxiv.org/html/2106.08934)

### Inferences
- Dwell's ablation effect (2–5%) is real but smaller than temporal context's, so post-click signals refine rather than replace freshness and popularity.
- Inferred negative impressions in session data are nearly random against true impressions, so anonymous-log negative sampling carries little exposure information.

### Gaps
- No news-specific quantification of position-bias magnitude was found, and no exposure-bias estimate.
- No verified published click-noise rate for news. Lu et al. (SIGIR 2018) could not be retrieved.

## Content understanding: short titles, entities, images, PLMs, LLMs, multilingual

### Takeaway
Titles are very short and entity-dense, so content encoders carry the cold-start burden. PLMs gain about 2.5–4 AUC points on MIND and 8–11% clicks online, at a training and serving cost that requires layer-freezing, distillation or fused multilingual encoders. Low-resource languages remain weak.

### Cited Findings
- MIND title average 11.52 words — [MIND paper](https://aclanthology.org/2020.acl-main.331.pdf); EB-NeRD titles 6.6±2.5, abstracts 17.3±8.6, bodies 363.2±306.2 words — [EB-NeRD](https://ar5iv.labs.arxiv.org/html/2410.03432)
- Simple to deep encoders on MIND, NRMS AUC: LDA 52.93, CNN+attention and self-attention about 66–67 — [MIND paper](https://aclanthology.org/2020.acl-main.331.pdf) (table layout partly jumbled; treat ordering as approximate).
- Entities: MIND ships WikiData links and TransE embeddings. DKN, KRED and KIM are knowledge-aware methods — [MIND paper](https://aclanthology.org/2020.acl-main.331.pdf); [Wu et al.](https://ar5iv.labs.arxiv.org/html/2106.08934)
- PLM-NR offline on MIND: EBNR 66.54→70.56, NRMS 68.18→70.64 — [PLM-NR](https://ar5iv.labs.arxiv.org/html/2104.07413)
- PLM-NR online at Microsoft News: +8.53% clicks and +2.63% pageviews in five English markets; +10.68% and +6.04% in 43 other markets — [PLM-NR](https://ar5iv.labs.arxiv.org/html/2104.07413)
- Cost handling in PLM-NR: huge PLMs "too cumbersome for online applications", so Base-size models; tuning only the last two layers; one multilingual model to cut serving cost. No latency numbers — [PLM-NR](https://ar5iv.labs.arxiv.org/html/2104.07413)
- SpeedyFeed claims more than 100x training acceleration by reusing encodings and dropping non-informative data **[snippet]** — [SpeedyFeed](https://arxiv.org/abs/2102.09268v2)
- Tiny-NewsRec uses self-supervised post-training and two-stage knowledge distillation **[snippet]** — [Tiny-NewsRec](https://arxiv.org/abs/2112.00944v2)
- ONCE freezes lower LLaMA layers and tunes the top 2 of 32, about 6% of original cost — [ONCE](https://ar5iv.labs.arxiv.org/html/2305.06566)
- Images: MM-Rec combines visiolinguistic and crossmodal attention **[snippet]** ([MM-Rec](https://arxiv.org/pdf/2104.07407)); IMRec adds visual impression ([IMRec](https://ar5iv.arxiv.org/html/2109.12651) **[snippet]**).
- Multilingual: InfoXLM beats single-market MUSE in every market, e.g. EBNR EN-US 62.08→64.29; KO-KR 63.53→65.58 — [PLM-NR](https://ar5iv.labs.arxiv.org/html/2104.07413)
- xMIND (14 languages machine-translated with NLLB): nDCG@10 drops about 3.8–8.1% when English-trained models meet target languages; up to 9.85% in bilingual histories with Mandarin — [xMIND](https://ar5iv.labs.arxiv.org/html/2403.17876)
- xMIND best languages include Vietnamese, Indonesian, Romanian, Finnish; worst are Georgian, Haitian Creole, Guarani. Few-shot helps low-resource languages most, but if the target language is under about 30–40% of training news, results fall below zero-shot — [xMIND](https://ar5iv.labs.arxiv.org/html/2403.17876)
- The 2025 LLM survey criticises xMIND's translation as compromising "credibility and originality" — [Wang et al.](https://arxiv.org/html/2502.09797)
- Content-free alternative: Google News was content-agnostic and so language-independent **[snippet]** — [Das et al.](https://www.www2007.cpsc.ucalgary.ca/papers/paper570.pdf)

### Inferences
- Vietnamese is relatively well served by massively multilingual PLMs in xMIND, but this rests on translated MIND content rather than native Vietnamese news behaviour.
- PLM gain sizes overlap the cold/heavy user gap, so better encoders alone do not close the short-history problem.

### Gaps
- No standalone Vietnamese news recommendation benchmark was found.
- No measured PLM vs lightweight latency for news inference.
- MM-Rec and IMRec numbers were not retrieved.

## User modelling: multiple interests, long vs short term, drift, sequence

### Takeaway
Evidence from MIND suggests next-click order carries little signal: adjacent clicks are no more topically similar than random pairs. Current best practice uses multi-interest or candidate-aware encoders with explicit recent-vs-global separation.

### Cited Findings
- Only 7.2% of adjacently clicked news share a topic, against 7.9% for random click pairs; 0.04% share entities vs 0.11% for random pairs — [Wu et al., "Is News Recommendation a Sequential Recommendation Task?"](https://ar5iv.labs.arxiv.org/html/2108.08984)
- Shuffling or reversing click sequences made no notable difference; position embeddings did not help; causal masking was worse (MIND NRMS+CM 67.67 vs NRMS 68.22) — [Wu et al.](https://ar5iv.labs.arxiv.org/html/2108.08984)
- TempRec score y = y_g − max(w,0)·y_r; learned w 0.075 (MIND) and 0.083 (News); K=3 recent clicks best. Very recent clicks are slightly negatively relevant — [Wu et al.](https://ar5iv.labs.arxiv.org/html/2108.08984)
- Its arXiv page lists no venue; the SIGIR 2022 attribution in the assignment was not confirmed there — [arXiv](https://arxiv.org/abs/2108.08984)
- Long vs short term: two models or one with time decay, with hybrids best (Huy et al.); Ahn et al. short-term profile of the last 20 articles; Liu et al. removes community bias and uses past-hour community behaviour — [Karimi et al.](https://web-ainf.aau.at/pub/jannach/files/Journal_IPM_2018.pdf)
- Multi-interest: MINER uses poly attention with disagreement regularisation on MIND **[snippet]** ([MINER](https://aclweb.org/anthology/2022.findings-acl.29.pdf)); HieRec uses a three-level interest tree **[snippet]** ([HieRec](https://preview.aclanthology.org/setup/2021.acl-long.423))
- Candidate-aware: CAUM uses candidate-aware self-attention and CNN **[snippet]** ([CAUM](https://www.microsoft.com/en-us/research/?p=853134)); LSTUR, NRMS, NAML, FIM are named in [Wu et al.](https://ar5iv.labs.arxiv.org/html/2106.08934)
- Interest drift: stage-wise temporal subgraphs with LSTM and self-attention branches, plus a global graph — [Cheng et al., WWW 2026](https://arxiv.org/abs/2603.10471) (abstract gives no numbers)
- User-topic lifetime personalises when a topic goes stale per user — [LIME](https://arxiv.org/html/2508.13064)
- Readers want different or ongoing stories rather than repeats, unlike music — [Raza & Ding](https://arxiv.org/pdf/2009.04964)
- RecSys 2024 second place used hierarchical long-term vs short-term interest modelling on top of GBDT — [Kruse et al.](https://arxiv.org/html/2409.20483v1)

### Inferences
- The non-sequentiality result is about adjacency and topic overlap at click-log granularity. It does not rule out sequence effects within a developing story, which are not visible with topic labels alone.
- Position embeddings not helping on MIND suggests that recency in history is better treated as a separate recent-interest channel than as a generic position signal, though other data may differ.

### Gaps
- No direct test of TempRec-style negative recency on Adressa or EB-NeRD was found.
- Quantified benefit of multi-interest over single-vector models across datasets was not retrieved.

## Popularity bias, time-aware popularity, breaking news, location and context

### Takeaway
Popularity is highly skewed and hard to beat, and it is time-dependent. Hybrid time-aware popularity gives large gains, while location and breaking-news handling has a thin public evidence base.

### Cited Findings
- Article popularity Gini: 0.952 (G1), 0.969 (Adressa) — [CHAMELEON](https://ar5iv.labs.arxiv.org/html/1904.10367)
- PP-Rec: recency embedding from hours since publish, content-specific gate between content popularity and recency popularity, plus near-real-time CTR from clicks in the recent hour — [PP-Rec](https://ar5iv.labs.arxiv.org/html/2106.01300)
- PP-Rec AUC: 71.05 vs 66.69 (LSTUR) on MSN; 72.11 vs 68.10 (NRMS) on Feeds. It does not use MIND — [PP-Rec](https://ar5iv.labs.arxiv.org/html/2106.01300)
- Solely optimising accuracy might yield mostly non-personalised recommendations — [Karimi et al.](https://web-ainf.aau.at/pub/jannach/files/Journal_IPM_2018.pdf)
- Recency-importance trade-off in non-personalised selection: Chakraborty et al. future-impact approach — [Raza & Ding](https://arxiv.org/pdf/2009.04964)
- Beyond accuracy, similar AUCs yield different outcomes: first place coverage 63.2% vs second place 32.0% in RecSys 2024 — [Kruse et al.](https://arxiv.org/html/2409.20483v1)
- Daily patterns: more requests in daytime and fewer at night — [Kille & Albayrak](https://ceur-ws.org/Vol-1922/paper2.pdf); more visitors on working days — [Raza & Ding](https://arxiv.org/pdf/2009.04964)
- Location: Montes-García et al. geographic proximity and source credibility; Liu et al. includes location; Asikin & Wörndl — [Karimi et al.](https://web-ainf.aau.at/pub/jannach/files/Journal_IPM_2018.pdf); [Raza & Ding](https://arxiv.org/pdf/2009.04964)
- Local-news readers do not exclusively consume local content, so a hybrid of local and global preference is suggested **[snippet]** — [DePaul local news](https://arxiv.org/html/2508.19539v1); [local context](https://ar5iv.labs.arxiv.org/html/2205.12408)
- Hyperlocal: batch-retrained models updated every few hours or days do not meet real-time needs **[snippet]** — [Hyperlocal framework](https://arxiv.org/pdf/1712.01264)
- Breaking-news detection through social context is a future direction, so not a solved component — [Wu et al.](https://ar5iv.labs.arxiv.org/html/2106.08934)
- Impression-level context and layout are addressed through IMRec and PP-Rec; EB-NeRD's in-view articles per impression are heavily skewed toward small counts — [EB-NeRD](https://ar5iv.labs.arxiv.org/html/2410.03432)

### Inferences
- Gini near 0.95–0.97 is why most-popular baselines stay competitive and why popularity must be conditioned on age to avoid stale winners.
- PP-Rec's gains are on proprietary Microsoft data, so external generalisation is unverified.

### Gaps
- No dedicated peer-reviewed study of breaking-news detection within recommendation was found.
- No news-specific time-of-day effect size.

## Duplicate and near-duplicate stories, story chains, event evolution

### Takeaway
Duplication is widely acknowledged but thinly measured for recommenders. Dedup of syndicated copies is tractable, whereas separating "same story again" from "real development" remains open.

### Cited Findings
- Duplication appears at multiple URLs from different sources, affects ranking, and bores readers — [Raza & Ding](https://arxiv.org/pdf/2009.04964)
- Repeated exposure diminishes satisfaction; articles cluster around events and users follow evolving stories, so systems must balance continuity and redundancy — [Real-world RS survey, 2025](https://arxiv.org/pdf/2509.06002)
- Near-duplicates in evolving news: goal is to show only meaningfully different versions; syndicated items are the hard case; near-duplication is not transitive — [Alonso, Microsoft](https://www.microsoft.com/en-us/research/wp-content/uploads/2013/05/paper-1.pdf) **[snippet]**
- Story chains can be clustered: agglomerative hierarchical clustering with SentenceBERT detects fragmentation better than earlier approaches — [Polimeno et al., 2023](https://arxiv.org/abs/2309.06192). The target is a normative fragmentation metric, not ranking.
- Story-chain recommendation exists as an approach arguing that earlier work ignored story development **[snippet]** — [Springer paper via proxy](https://springerlink.bibliotecabuap.elogim.com/content/pdf/10.1007/s00521-015-1932-x.pdf)
- Industry pipeline: embedding similarity, Levenshtein refinement, parent chosen by credibility and timestamp, flagged above cosine 0.95; dedup is distinguished from clustering — [Newscatcher docs](https://www.newscatcherapi.com/docs/news-api/guides-and-concepts/articles-deduplication) (vendor)
- GNR motivates narrative fusion to reduce reading "redundant long articles", but does not quantify it — [GNR, WWW 2024](https://arxiv.org/html/2403.03424v1)
- Wu et al. name a "temporal diversity" effect in behaviour, consistent with avoiding near-repeats — [Wu et al.](https://ar5iv.labs.arxiv.org/html/2108.08984)

### Inferences
- A story-level ID layer could serve double duty: dedup for redundancy and continuity features for users following an event. I found no public benchmark that evaluates this inside a recommender.

### Gaps
- No published measure of the share of near-duplicate items in MIND, Adressa or EB-NeRD.
- No controlled study of satisfaction loss per repeat exposure in news; the 2025 survey statement is a citation of Kruse et al., and I did not locate quantified support.

## LLM-era problems

### Takeaway
LLMs are used for prompt-based prediction, data augmentation and generated narratives. Reported gains are real but modest and mostly on MIND, while hallucination is rarely measured and cost is reported in only a few places. A 2026 benchmark suggests retrieval, not reranking, is the current bottleneck for cold-start.

### Cited Findings
Prompting and augmentation:
- Prompt4NR recasts click prediction as a cloze-style mask task with discrete, continuous and hybrid templates plus ensembling, on MIND — [Zhang & Wang](https://arxiv.org/abs/2304.05263)
- GENRE uses GPT-3.5 as content summariser, user profiler and synthetic-history generator — [ONCE](https://ar5iv.labs.arxiv.org/html/2305.06566)
- ONCE on MIND: relative AUC gain 11.13% (NAML), 11.39% (NRMS), 10.55% (Fastformer), 7.89% (MINER) over originals; 4.71–7.27% over BERT-12L. The text mixes relative and absolute claims — [ONCE](https://ar5iv.labs.arxiv.org/html/2305.06566)
- GPT-4 category descriptions (270 MIND categories, about 50 words each) give up to 5.8% AUC gain — [Category description paper](https://ar5iv.labs.arxiv.org/html/2405.13007)
- RecPrompt self-tuning prompts: +3.36% AUC and +10.49% MRR over deep neural baselines **[snippet]** — [RecPrompt, CIKM 2024](https://arxiv.org/abs/2312.10463)

Cost:
- ONCE API costs in USD: content summariser about $60, user profiler about $120, content generator about $40, chain about $85; dataset size behind these is not stated — [ONCE](https://ar5iv.labs.arxiv.org/html/2305.06566)
- GNR used eight 80GB A800 GPUs for LLaMA experiments — [GNR](https://arxiv.org/html/2403.03424v1)
- Due to time and compute limits, the 2025 survey tested GLLM models only on MIND — [Wang et al.](https://arxiv.org/html/2502.09797)

Hallucination and factuality:
- GNR: weakly related references can produce "hallucination generation"; only a ChatGPT-judged consistency rate of about 96.5% is reported, on politics only (5,145 articles) — [GNR](https://arxiv.org/html/2403.03424v1)
- GPT-4 "occasionally fails to generate accurate descriptions", e.g. the "tunedin" category — [Category description paper](https://ar5iv.labs.arxiv.org/html/2405.13007)
- ONCE reports no hallucination measurement or human evaluation of generated content — [ONCE](https://ar5iv.labs.arxiv.org/html/2305.06566)
- Personalised headlines treat personalisation and factuality as a trade-off: CAP-LLM FactCC 87.50 vs BART 86.67 on PENS **[snippet]** ([CAP-LLM](https://arxiv.org/html/2508.03935v1)); FPG **[snippet]** ([FPG](https://arxiv.org/pdf/2501.11828))
- Multilingual fine-grained headline hallucination dataset of over 11,000 pairs in 5 languages **[snippet]** — [Shen et al., EMNLP 2024](https://arxiv.org/html/2407.15975v1)

Cold-start and architecture:
- With the true item guaranteed in the list, calibrated LLM rerankers do not consistently beat strong baselines, and Qwen3-8B to 32B narrows but does not close the gap; retrieval is the larger problem, and prompt-level LLM reranking often degrades a fused pool — [Dong et al., 2026](https://arxiv.org/abs/2606.29947)
- Generative recommenders degrade sharply under item cold-start and only moderately under user cold-start **[snippet]** — [Reproducibility study, 2026](https://arxiv.org/html/2603.29845v1)
- DLLMs are "constrained by their limited pre-trained knowledge", which hurts cold-start — [Wang et al.](https://arxiv.org/html/2502.09797)
- General generative-RS surveys flag latency-scalability trade-offs and objective mismatch between language modelling and relevance **[snippet]** — [Generative recommendation survey](https://arxiv.org/html/2510.27157v2); [LLM agents survey](https://aclanthology.org/2025.findings-emnlp.620.pdf)

### Inferences
- The combination of gains over old baselines and no hallucination measurement means current LLM-news results establish usefulness as feature enrichment more than as a trustworthy generative layer.
- ONCE's chain cost is small for a research dataset, but per-article generation has to be rerun for a continual stream, so cost scales with news arrival rate rather than with a static catalogue.
- LLM knowledge cutoff is a structural problem for breaking news, yet I found no paper testing it on news.

### Gaps
- No news-specific study of LLM knowledge cutoff or post-cutoff events.
- No direct measurement of hallucination rates in LLM news recommenders.
- No per-request production cost for LLM news recommendation.
- The news-specific breakdown of the 2026 retrieval benchmark was not available on the abstract page, although a search summary said MIND was among the domains **[snippet]**.
