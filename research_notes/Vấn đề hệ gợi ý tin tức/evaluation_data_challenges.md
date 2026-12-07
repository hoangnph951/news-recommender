# Evaluation, dataset and reproducibility problems of news recommender systems

Evidence levels used below. Unmarked claims were read in the primary source (HTML, or PDF text extraction). "[snippet]" means seen only in a search-result excerpt. "[secondary]" means reported by a source other than the original. Tables extracted from PDFs lost their column alignment, so any reconstructed row is flagged.

## Offline vs online gap

### Takeaway
The strongest news-specific evidence (swissinfo.ch, RecSys 2014) shows the offline ranking of algorithms can invert online: most-popular was best offline and worst online. No public study reports a correlation between offline AUC on MIND and online CTR, so MIND gains should be read as offline-only.

### Cited Findings
**Problem: offline accuracy rewards popularity and logged behaviour rather than causal effect.**
- Garcin et al. (RecSys 2014): recommending most-popular stories performed best offline but worst live on swissinfo.ch. Context-tree recommenders raised CTR by up to 35% and visit length by a factor of 2.5 [snippet of abstract] — [EPFL record](https://infoscience.epfl.ch/record/210409).
- Maksai, Garcin & Faltings (RecSys 2015): "Ordering algorithms with respect to their offline accuracy can result in the exact inverse of ordering them with respect to the online click-through rate" — [PDF](https://www.epfl.ch/labs/lia/wp-content/uploads/2023/01/p179.pdf).
- Maksai et al. attribute this to popular items being easy to predict, and fit regressions from offline metrics (serendipity, accuracy, coverage, diversity) to CTR on Swissinfo (3 weeks; 227k offline clicks; 168k online clicks split across three algorithms), Yahoo! Front Page (15 days) and LePoint (3.5 days; 4.6M clicks) — [PDF](https://www.epfl.ch/labs/lia/wp-content/uploads/2023/01/p179.pdf).
- Their Table 2 reports CTR prediction errors (RMSE x 10^4) that differ across feature sets and across datasets. Prediction quality was not uniform across sites — [PDF](https://www.epfl.ch/labs/lia/wp-content/uploads/2023/01/p179.pdf).
- A NewsREEL participant report states that recommenders "behave differently in offline and online evaluations, both in terms of absolute and relative performance", and suggests different datasets as a possible cause [snippet] — [CORE PDF](https://core.ac.uk/download/46164912.pdf).

**Evidence from living labs.**
- CLEF NewsREEL ran NewsREEL Live (real plista traffic) and NewsREEL Replay (offline stream simulation). Its stated aim is to bridge data-driven offline evaluation and live user experience — [NewsREEL 2017 overview](https://ceur-ws.org/Vol-1866/invited_paper_17.pdf).
- NewsREEL 2017 Live: 87 registrants, 27 deployed services, 19 systems active from 23 April to 7 May 2017. Logging failed on 28 April. CTRs ranged from 0.57% to 2.70%, with most systems between 1% and 2%. Impressions per system ranged from 349 to 81,245 because uptime differed — [NewsREEL 2017 overview](https://ceur-ws.org/Vol-1866/invited_paper_17.pdf).
- NewsREEL 2016 compared functional and non-functional criteria offline and online, reporting qualitative "potentials" rather than a correlation [snippet] — [DAI-Labor record](https://dai-labor.de/?p=7561).

**Evidence from industry A/B tests.**
- Microsoft News (PLM-NR, SIGIR 2021): online flights gained 8.53% clicks and 2.63% pageviews in English markets, and 10.68% clicks and 6.04% pageviews across 43 other markets [snippet of abstract] — [arXiv 2104.07413](https://arxiv.org/pdf/2104.07413).
- A COLING 2022 paper on PREC reports an online A/B gain of 2.4% in overall CTR [snippet] — [ACL PDF](https://preview.aclanthology.org/author-url/2022.coling-1.249.pdf).
- Higley, Burke, Ekstrand & Knijnenburg (POPROX, 2025): most news-recommendation evaluation is offline, and online evaluation, A/B tests and user studies are "comparatively rare" (Sec. 3.3) — [arXiv 2509.12361 via alphaXiv](https://www.alphaxiv.org/abs/2509.12361.md).

**Validated offline methods and validation-vs-test warning.**
- Li, Chu, Langford & Wang (WSDM 2011): replay of randomized Yahoo! Front Page logs gives provably unbiased evaluation, and reported agreement with online bucket tests [snippet] — [arXiv 1003.5956](https://arxiv.org/pdf/1003.5956).
- MIND competition, "Bag of Tricks" (2nd place): two-stage XGBoost re-ranking improved validation AUC by over 10% relative to the NRMS baseline but had "significantly worse" test performance. Reconstructed from the table: validation 0.7733, test 0.6486, vs NRMS 0.6856 / 0.6826 — [technical report](https://msnews.github.io/assets/doc/3.pdf).
- The same report: popularity added on top of the model improved validation (next-day prediction) but failed on test (next-week prediction). Reconstructed: 0.6877 validation, 0.6814 test — [technical report](https://msnews.github.io/assets/doc/3.pdf).

**Recommended practice (sourced).**
- State explicitly that offline results are only a proxy for online performance — [Hidasi & Czapp 2023](https://ar5iv.labs.arxiv.org/html/2307.14951).
- Use several metric families jointly rather than accuracy alone to predict online performance — [Maksai et al. 2015](https://www.epfl.ch/labs/lia/wp-content/uploads/2023/01/p179.pdf).

### Inferences
- The MIND validation day directly follows training, while the test week is further away. Evidence from the Bag of Tricks report suggests time-decayed signals look better on the dev day than they will on a later window. A project evaluating only on MIND dev cannot detect this.
- A random or unsampled logging policy is needed for unbiased replay, and MIND does not document one. Replay-style evaluation is therefore not available on MIND.

### Gaps
- No public study found that correlates offline AUC/nDCG on MIND with online CTR. PLM-NR gives online gains but no offline-to-online mapping.
- No quantitative offline/online correlation found for plista/NewsREEL or Adressa. The NewsREEL 2016 full text was not readable in this session.
- Yahoo Japan's embedding-based deployment (Okura et al.) was not verified.

## Data leakage and temporal splits; sampled metrics

### Takeaway
Leakage is measurable and large in news: in RecSys Challenge 2024, removing future-derived features cost the winner 11.65 AUC points. Global-timeline splits are the accepted standard, and sampled-negative metrics should be avoided because only AUC survives sampling consistently.

### Cited Findings
**Problem: future information in training or features.**
- Ji, Sun, Zhang & Li: splits ignoring the global timeline let models learn from interactions unavailable at prediction time. All four tested models (BPR, NeuMF, SASRec, LightGCN) recommended items not yet available at test time. Relative model ordering becomes unpredictable as the amount of leaked data changes. They propose timeline-based evaluation — [arXiv 2010.11060](https://arxiv.org/abs/2010.11060).
- Ji et al. tested four datasets, none of them news (MovieLens-25M, Yelp, Amazon-music, Amazon-electronic), with leave-last-one-out — [arXiv 2010.11060](https://arxiv.org/abs/2010.11060).
- RecSys Challenge 2024 (EB-NeRD): organizers permitted features containing future information, such as how popular an article would become, and required results with and without them. All top-5 teams lost AUC without them: :D 88.64 to 76.99 (−11.65), BlackPearl −5.95, Tom3TK −7.5, axi2017 −6.77, hrec −2.03, FeatureSalad −2.12 — [challenge paper](https://arxiv.org/html/2409.20483v1).
- That paper's "all features" AUCs (e.g. :D 88.64, hrec 82.94) differ from its main leaderboard table (89.24, 86.67) without explanation — [challenge paper](https://arxiv.org/html/2409.20483v1).
- Contextual-features study on MIND/Adressa: offline CTR must use only records before time t, and the authors parameterize CTR and popularity to avoid current or future records — [arXiv 2112.14370](https://ar5iv.labs.arxiv.org/html/2112.14370).
- EB-NeRD article metadata includes 7-day in-view, pageview and read-time totals — [EB-NeRD paper](https://arxiv.org/html/2410.03432v1).

**Problem: random and leave-one-out splits.**
- Hidasi & Czapp (RecSys 2023): leave-one-out splits overlap in time so train and test share concept drift, evaluating models on "a somewhat easier problem than what they would face in a production system". They recommend strict time-based separation — [ar5iv](https://ar5iv.labs.arxiv.org/html/2307.14951).
- Their poster states at least one of four flaws appears in about 50% of examined papers, and about 25% contain all four [snippet] — [poster](https://hidasib.github.io/assets/pdf/eval_flaws_recsys23_poster.pdf).
- MIND is split by time by design: last week test, fifth week train, last day of fifth week validation. Click history comes from the first four weeks for training and first five for test — [MIND paper](https://msnews.github.io/assets/doc/ACL2020_MIND.pdf).
- Iana et al. used the validation portion for testing and split training into the first four days and the last day, because test labels are unreleased — [SIGIR 2023 paper](https://arxiv.org/pdf/2304.03112).
- Time-aware popularity matters: Ji et al. report popularity baselines improve by 70% or more on MovieLens if popularity is computed at interaction time; they propose RecentPop and DecayPop [snippet] — [arXiv 2005.13829](https://arxiv.org/abs/2005.13829).

**Problem: sampled metrics.**
- Krichene & Rendle (KDD 2020 best paper [snippet]): sampled metrics do not preserve relative comparisons between recommenders even in expectation. A beating B on a sampled metric does not imply A beats B on the exact metric — [IJCAI 2021 extended abstract](https://www.ijcai.org/proceedings/2021/0651.pdf).
- Only AUC is consistent between sampled and exact computation. With small samples, metrics collapse towards AUC, which is problematic because ranking metrics are meant to focus on top positions — [IJCAI 2021 extended abstract](https://www.ijcai.org/proceedings/2021/0651.pdf).
- Recommended: avoid sampling for metric calculation; if unavoidable, use their corrections — [IJCAI 2021 extended abstract](https://www.ijcai.org/proceedings/2021/0651.pdf).
- Globo and Adressa have no impressions, so studies sample negatives from other users' clicks in a 10-minute window, which the authors flag as possibly inaccurate — [arXiv 2112.14370](https://ar5iv.labs.arxiv.org/html/2112.14370).

### Inferences
- The sampled-metric critique applies to Adressa/Globo protocols built on sampled negatives. It applies less to MIND/EB-NeRD evaluation on real impressions, though those lists are themselves small and biased (see the exposure section).
- MIND histories are frozen by period (first four weeks for all training samples), so clicks earlier in the training week do not appear in History. Features built on training-week clicks, such as item co-click or recent popularity, must be cut off at each impression's timestamp, or they leak future behaviour within the week.
- For this project's item-based CF and recent-popularity baselines, the leakage check should be explicit: every count feature for an impression at time t uses only events before t.

### Gaps
- No published measurement found of leakage magnitude specific to MIND co-click or popularity features.
- The Krichene & Rendle KDD full text was not opened; the extended abstract was used.

## Exposure, selection and position bias; counterfactual evaluation

### Takeaway
Impression logs show only what the production system chose to show, and MIND exposes no position field and shuffles impression order. Debiasing work exists in news but cannot be validated on MIND for position; EB-NeRD gives more signal but also no position field in the listing read.

### Cited Findings
- MIND impression order is shuffled: "The order of news within each impression has been shuffled" (per the official description) — [introduction.md](https://raw.githubusercontent.com/msnews/msnews.github.io/master/assets/doc/introduction.md).
- MIND behaviors.tsv has five columns (impression ID, user ID, time, history, impressions), with no position field — [Azure Open Datasets documentation](https://learn.microsoft.com/en-us/azure/open-datasets/dataset-microsoft-news).
- MIND covers front-page events only, per the EB-NeRD authors' comparison — [EB-NeRD paper](https://arxiv.org/html/2410.03432v1).
- EB-NeRD in-view article IDs are shuffled, and logs include front page vs article page context — [EB-NeRD paper](https://arxiv.org/html/2410.03432v1).
- DebiasGAN (Wu et al.) targets position bias with bias-aware and bias-invariant click models using random candidate positions, plus adversarial learning [snippet] — [arXiv 2106.06258](https://arxiv.org/abs/2106.06258).
- DebiasRec decomposes click score into user preference and a news-bias term capturing effects such as higher position and larger display size [snippet] — [DebiasedRec summary](https://arxiv.deeppaper.ai/papers/2104.07360v1?locale=en).
- PA-TimeMF combines inverse propensity scoring for position bias with temporal weighting, evaluated on EB-NeRD [snippet] — [IIETA PDF](https://www.iieta.org/download/file/fid/196552).
- Li et al. (WSDM 2011): replay evaluation keeps only events where the evaluated policy agrees with the logged choice, on randomly served Yahoo! data [snippet] — [arXiv 1003.5956](https://arxiv.org/pdf/1003.5956).
- Top-of-page placement more than doubled CTR vs bottom at swissinfo.ch [secondary, reading notes] — [notes](https://lukkiddd.github.io//notes/Offline-and-online-evaluation-of-news-recommender-systems-at-swissinfo).
- A 2024 WWW Companion short paper argues that evaluating on impression logs consisting only of hard negatives is not beneficial for precise evaluation [snippet] — [DOI record](https://unpaywall.org/10.1145%2F3589335.3651527).

**Recommended practice (sourced).**
- Use bias-aware click models or IPS when position is logged — [PA-TimeMF](https://www.iieta.org/download/file/fid/196552).
- Prefer randomized logging for off-policy evaluation of bandits — [Li et al.](https://arxiv.org/pdf/1003.5956).

### Inferences
- Shuffling removes position from MIND, so a model cannot learn position, but the production ranker's exposure policy remains in the candidate set, so offline results are conditional on that policy.
- Impression-level negatives in MIND are items the production ranker judged good enough to show, which makes the task harder and differently distributed than ranking the whole recent catalogue. Scores on MIND do not estimate full-pool retrieval quality.

### Gaps
- No news-specific study found that quantifies position bias from MIND itself. The source of the DebiasGAN second dataset was not examined.
- No published off-policy evaluation on MIND found, and no documented logging propensities.
- EB-NeRD position logging was not confirmed beyond the fields listed in the paper read.

## Reproducibility and simple baselines in news

### Takeaway
The general reproducibility crisis applies to news, with direct evidence: a parameterless late-fusion user model matches complex user encoders on MIND, naive CTR beat NRMS on a MIND subset, and on EB-NeRD popularity is within about 1.5 AUC points of NRMS. Comparability is further damaged by inconsistent splits.

### Cited Findings
**General.**
- Ferrari Dacrema, Cremonesi & Jannach (RecSys 2019): of 18 top-n neural algorithms, only 7 could be reproduced with reasonable effort, and 6 of those were often beaten by simple heuristics. The seventh did not consistently beat a tuned linear method — [arXiv 1907.06902](https://arxiv.org/abs/1907.06902).
- Said & Bellogin (July 2026) analysed 51 accepted RecSys Reproducibility Track papers (2020–2025). The track broadened beyond replication but uses a narrow set of datasets, algorithms and protocols — [arXiv 2607.26074](https://arxiv.org/abs/2607.26074).

**News-specific.**
- NewsRecLib (EMNLP 2023 demo) identifies non-reproducible research and lack of standard splits and protocols as main shortcomings of neural news recommendation; reported results average 5 runs on MINDsmall and Adressa 1-week [snippet] — [arXiv 2310.01146](https://arxiv.org/pdf/2310.01146).
- Iana, Glavaš & Paulheim (SIGIR 2023) use 5 runs with different seeds across MINDsmall and MINDlarge, 25 epochs and 10 epochs respectively. Late fusion, a parameterless mean of dot products, brings average MRR gains of 5.58 (MINDsmall) and 4.63 (MINDlarge) points, averaged over objectives — [SIGIR 2023 paper](https://arxiv.org/pdf/2304.03112).
- Iana et al.: differences between news encoders become less consequential under late fusion, and the AUC gap in favour of CAUM "alone could mislead" towards concluding complex candidate-aware modelling is needed — [SIGIR 2023 paper](https://arxiv.org/pdf/2304.03112).
- Iana et al. Table 2, selected MINDlarge AUC (reconstructed row labels): CAUM early fusion with cross-entropy 67.1±0.8, CAUM late fusion with cross-entropy 53.1±0.3, MINS late fusion with contrastive loss 66.7±0.8 — [SIGIR 2023 paper](https://arxiv.org/pdf/2304.03112).
- Contrastive loss raises AUC by 8.26 (MINDsmall) and 12.14 (MINDlarge) points but lowers MRR by 1.54 and 1.78 points, so loss choice alone can reverse the apparent winner depending on metric — [SIGIR 2023 paper](https://arxiv.org/pdf/2304.03112).
- Contextual-features study on 5K-user subsets (nDCG@10): Naive-CTR 0.4023 vs NRMS 0.3712 on MIND. Gradient boosting on context features 0.4034 on MIND and 0.4281 on Adressa vs NRMS 0.3467 on Adressa — [arXiv 2112.14370](https://ar5iv.labs.arxiv.org/html/2112.14370).
- Adding a small context MLP on full data raised NRMS on MIND from 0.6636 to 0.7086 AUC and nDCG@10 from 0.4020 to 0.4439 — [arXiv 2112.14370](https://ar5iv.labs.arxiv.org/html/2112.14370).
- Zhao et al. (2025) find larger language models do not consistently improve news recommendation on MIND-small, in contrast to prior work [snippet] — [PDF](https://staff.fnwi.uva.nl/m.derijke/wp-content/papercite-data/pdf/zhao-2025-revisiting.pdf).
- Bag of Tricks: an NRMS-only ensemble reached 2nd place of over 200 teams, within 0.4% relative AUC of first — [technical report](https://msnews.github.io/assets/doc/3.pdf).
- EB-NeRD baselines (AUC): Random 49.98, read-time popularity 59.40, clicks popularity 59.70, in-view popularity 54.50, NRMS 61.03, DIN 71.53, best model 88.64 (with future features) — [EB-NeRD paper](https://arxiv.org/html/2410.03432v1).
- Another paper reports a "fairly simple" model scoring well above 68% AUC on MIND, within 2 points of published state of the art [snippet; which paper could not be attributed with certainty] — [arXiv 2409.17711](https://arxiv.org/pdf/2409.17711).

**Recommended practice (sourced).**
- Use common libraries and report standard splits: NewsRecLib provides models, training methods, benchmarks and beyond-accuracy metrics, MIT-licensed — [arXiv 2310.01146](https://arxiv.org/pdf/2310.01146).
- Include non-neural context baselines (CTR, freshness) alongside content models — [arXiv 2112.14370](https://ar5iv.labs.arxiv.org/html/2112.14370).

### Inferences
- The Dacrema pattern appears to hold in news in a modified form: simple content and context baselines come very close to, or beat, complex user encoders, but no study replicates the Dacrema protocol directly on news.
- Published "MIND AUC" numbers are not comparable across papers without checking whether they use MIND-small or large, dev or test, and what history cap and seeds. The 67.76 NRMS AUC in the MIND paper (MIND test, 10 runs) cannot be compared with Iana's numbers, where NRMS sits at about 53–64 in AUC on dev (reconstructed row labels).

### Gaps
- No clean, standalone most-popular AUC on MIND found (Bag of Tricks reports popularity combined with a model, and arXiv 2112.14370 reports nDCG only).
- No formal Dacrema-style re-implementation audit found specific to news models; NewsRecLib is a library rather than an audit.

## MIND specifics and other datasets

### Takeaway
MIND covers six weeks (12 October to 22 November 2019) with a click-history construction that hides recency within the prediction window, and it lacks publish time, dwell time, position, device and location. EB-NeRD is the richer alternative; no public Vietnamese click log was found.

### Cited Findings
**Size and time span.**
- MIND: 1,000,000 users sampled among those with at least 5 clicks during 6 weeks from 12 October to 22 November 2019; 161,013 news; 15,777,377 impressions; 24,155,470 clicks; 20 categories; 3,299,687 entities; average title 11.52 words — [MIND paper](https://msnews.github.io/assets/doc/ACL2020_MIND.pdf).
- Split sizes: 2,186,683 train, 365,200 validation, 2,341,619 test — [MIND paper](https://msnews.github.io/assets/doc/ACL2020_MIND.pdf).
- MIND-small: 50,000 randomly sampled users and their behaviour logs, training and validation only, no test set — [msnews.github.io](https://msnews.github.io/). As reported in Iana's table: 153,727 train and 70,938 dev impressions; 49,108 and 48,593 users — [Iana et al.](https://arxiv.org/pdf/2304.03112).
- 84.5% of MIND articles survive under two days — [MIND paper](https://msnews.github.io/assets/doc/ACL2020_MIND.pdf).

**History construction.**
- ClickHist is the list of articles previously clicked sorted by click time. Training samples use weeks 1–4, test samples weeks 1–5. "We only kept the samples with non-empty news click history" — [MIND paper](https://msnews.github.io/assets/doc/ACL2020_MIND.pdf).
- About 1.2% of impression data in the MIND test set is cold-start per Bag of Tricks — [technical report](https://msnews.github.io/assets/doc/3.pdf).
- Cold users defined as ≤5 historical clicks are 11.08% of MIND users; average history length 36.72 — [Are Big Recommendation Models Fair to Cold Users?](https://ar5iv.labs.arxiv.org/html/2202.13607).

**What MIND lacks.**
- Publish timestamps: "lacks publish timestamps of news articles, freshness can't be computed" — [arXiv 2112.14370](https://ar5iv.labs.arxiv.org/html/2112.14370).
- Article bodies are not released (licensing); URLs are provided with a crawler and some have expired — [Azure documentation](https://learn.microsoft.com/en-us/azure/open-datasets/dataset-microsoft-news).
- The EB-NeRD authors characterise public MIND as having only user ID, article ID and event time, tracking only front-page events, without read-time, location, subscription, age or gender — [EB-NeRD paper](https://arxiv.org/html/2410.03432v1).
- English only: 160k English news articles — [ACL abstract](https://aclanthology.org/2020.acl-main.331/).
- Entity embeddings are missing for a few entities — [introduction.md](https://raw.githubusercontent.com/msnews/msnews.github.io/master/assets/doc/introduction.md).

**Experimental details of the MIND paper.**
- Trained on a random half of users, tested on all, repeated 10 times; other sections sampled 100k samples. NRMS: AUC 67.76, MRR 33.05, nDCG@5 35.94, nDCG@10 41.63 (overall, reconstructed). AUC overlap users 68.23, unseen 67.41 (reconstructed) — [MIND paper](https://msnews.github.io/assets/doc/ACL2020_MIND.pdf).

**Leaderboard and competition.**
- MIND competition: registration from 20 July, test data from 21 August, deadline 4 September UTC; $10,000 grand prize — [Microsoft Research page](https://www.microsoft.com/en-us/research/academic-program/mind-news-recommendation-challenge/).
- Final top-5: chenghuige 0.7131 AUC, oahciy 0.7096, Ravox 0.7048, Qinne 0.7032, gcc microsoft 0.6979; over 200 teams — [technical report](https://msnews.github.io/assets/doc/3.pdf).
- Public leaderboard AUC was computed on 10% of test data with limited submissions — [technical report](https://msnews.github.io/assets/doc/3.pdf).
- The ongoing leaderboard at msnews.github.io lists 464 entries, top "dingjian" AUC 0.7530, MRR 0.4070, nDCG@5 0.4462, nDCG@10 0.4979. The page shows some submission dates in 2026; entries are not audited — [msnews.github.io](https://msnews.github.io/).
- Test labels remain unreleased, so papers often report on validation — [Iana et al.](https://arxiv.org/pdf/2304.03112).

**Reported issues.** Some URLs are expired, and full bodies cannot be downloaded — [Azure documentation](https://learn.microsoft.com/en-us/azure/open-datasets/dataset-microsoft-news). Issues #2153 and #2155 in recommenders-team/recommenders concern MIND tests and a fix for MIND large and small, content not read [snippet] — [issue listing](https://issues.ecosyste.ms/hosts/GitHub/repositories/recommenders-team%2Frecommenders/issues).

**Other datasets.**
| Dataset | Source and language | Scale | Notable | Source |
|---|---|---|---|---|
| plista | 13 German news portals | 70,353 news, 1,095,323 clicks | RecSys'13 challenge; basis of NewsREEL | [MIND paper](https://msnews.github.io/assets/doc/ACL2020_MIND.pdf); [DAI-Labor](https://dai-labor.de/?p=7212) |
| Adressa | Adresseavisen, Norwegian | 48,486 articles, 3,083,438 users, 27,223,576 clicks | No impressions; light version exists | [MIND paper](https://msnews.github.io/assets/doc/ACL2020_MIND.pdf) |
| Globo | Globo.com, Portuguese | ~314,000 users, 46,000 articles, 3M clicks | No impressions, word embeddings only | [MIND paper](https://msnews.github.io/assets/doc/ACL2020_MIND.pdf); [survey, snippet](https://arxiv.org/pdf/2502.09797) |
| EB-NeRD | Ekstra Bladet, Danish | 1,103,602 users, 125,541 articles, 37,966,985 impressions | 27 April–8 June 2023; read-time, scroll, device, SSO, subscription, gender, postcode, age, publish time; NP ratio 10.5 | [EB-NeRD paper](https://arxiv.org/html/2410.03432v1) |
| xMIND | MIND machine-translated to 14 languages, including Vietnamese | Title and abstract of 130,379 articles via NLLB 3.3B | Not real Vietnamese reading behaviour | [xMIND paper](https://ar5iv.labs.arxiv.org/html/2403.17876) |

- EB-NeRD active users had 5–1,000 clicks during 18 May–8 June 2023. Its hidden test includes 200,000 synthesised impressions built from 250 newly published articles for beyond-accuracy evaluation only — [EB-NeRD paper](https://arxiv.org/html/2410.03432v1).
- Discrepancies in EB-NeRD: the conclusion says "over 11 million users", while statistics report about 1.1 million, and Table 1 labels 37,966,985 as "# Clicks", while Section 2.3.2 calls it impression logs — [EB-NeRD paper](https://arxiv.org/html/2410.03432v1). A participant paper cites over 2.3 million users [snippet] — [arXiv 2409.20483 listing](https://aitopics.org/doc/arxivorg:495471E3).
- Adressa coverage conflicts: 10 weeks per the MIND paper, vs "1 January to 31 March 2017" with about 2 million users and 13,000 articles in a TU Berlin / NTNU-related description [snippet] — [MIND paper](https://msnews.github.io/assets/doc/ACL2020_MIND.pdf); [NTNU page](https://ntnu.no/wiki/x/5xcTB).
- POPROX authors state Globo and Yahoo! Webscope are no longer available; public options include MIND, EB-NeRD, Adressa, plista, NPR and IDEA [alphaXiv summary of Sec. 3.1] — [arXiv 2509.12361](https://www.alphaxiv.org/abs/2509.12361.md).

**Vietnamese.**
- No public Vietnamese news click/impression log was found. Closest public items are content or non-news: ViClickbait-2025 (3,414 labelled headlines) [snippet] — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC12557553); BKAI News Corpus, about 32M articles, text only [snippet] — [Hugging Face](https://huggingface.co/datasets/bkai-foundation-models/BKAINewsCorpus/blob/main/README.md?code=true); ViEcomRec (e-commerce, 369,099 interactions) [snippet] — [DCU PDF](https://doras.dcu.ie/29693/1/viecomrec.pdf).

### Inferences
- From the paper's week structure (6 weeks starting 12 October), the fifth week is 9–15 November and test week 16–22 November. A secondary paper uses 9–14 November train and 15 November validation, consistent with this ([arXiv 2306.07506](https://arxiv.org/pdf/2306.07506)). The paper states no exact dates for splits, so this is a derivation.
- Because the public files keep History as of the split start, a user's clicks during the fifth week are not in their History column, so a model cannot exploit recency at the level of the same week without further processing. Short-term interest evaluation on MIND is structurally limited to pre-week clicks.
- Given random sampling of users from the same logs, MIND-small dev should be a user-based subset of MIND-large dev. No document confirms this directly.
- xMIND's Vietnamese is useful for language transfer tests only, since the click behaviour remains English-market.

### Gaps
- Whether MIND-small dev is an exact impression subset of MIND-large dev could not be confirmed. Comparing impression IDs in the two files would settle it; files were not downloaded (requires user permission).
- Exact share of empty histories in the public files is unverified. The paper's "non-empty" statement should be checked against `df.history.isna().mean()`. From memory only, and unverified: public row counts may be higher than the filtered counts in the paper, which would mean a few percent of rows have empty History.
- GitHub issues on msnews/MIND and the Codalab forum could not be fetched (timeouts and connection refused).
- Current availability of MIND's blob storage downloads was not tested.
- A specific public Vietnamese click dataset could still exist unindexed; absence here means not found.

## Beyond-accuracy evaluation

### Takeaway
Beyond-accuracy metrics are now standard to report but remain weakly standardised, and solutions with similar AUC can differ widely in coverage and content mix. Long-term effects and satisfaction are rarely measured, and clicks are a poor proxy for satisfaction.

### Cited Findings
- RecSys Challenge 2024: 145 teams, 774 submissions. Solutions with similar AUC differed in coverage (:D 63.2% vs BlackPearl 32.0%) and in news flow (:D about 42% news and 5% entertainment; BlackPearl about 4% news and 36% entertainment) — [challenge paper](https://arxiv.org/html/2409.20483v1).
- Beyond-accuracy is scored on top-5 of 250 candidates for 200,000 synthetic impressions — [challenge paper](https://arxiv.org/html/2409.20483v1).
- EB-NeRD reports intra-list diversity, novelty, serendipity and coverage, ranges including diversity 0.791 to 0.588, coverage 0.152 to 0.884 and novelty 11.956 to 3.368. Authors call these preliminary, and the static candidate list cannot capture long-term effects — [EB-NeRD paper](https://arxiv.org/html/2410.03432v1).
- RADio (Vrijenhoek et al., RecSys 2022) introduces a rank-aware Jensen–Shannon divergence framework for normative diversity, evaluated on MIND across six algorithms and five normative concepts [snippet] — [arXiv 2209.13520](https://arxiv.org/pdf/2209.13520v2.pdf).
- Kaminskas & Bridge (TiiS 2017) survey diversity, serendipity, novelty and coverage and report rating-based diversity correlates positively with novelty, and novelty improves coverage [snippet] — [UCC record](https://research.ucc.ie/en/publications/diversity-serendipity-novelty-and-coverage-a-survey-and-empirical/).
- Maksai et al. show serendipity, accuracy and diversity enter the model predicting online CTR, and that such metrics have to be jointly considered — [PDF](https://www.epfl.ch/labs/lia/wp-content/uploads/2023/01/p179.pdf); order of entry reported by [Liner summary, secondary](https://liner.com/review/predicting-online-performance-news-recommender-systems-through-richer-evaluation-metrics).
- Freshness: MIND has no publish time so freshness cannot be computed; Adressa Naive-freshness nDCG@10 is 0.3107 vs NRMS 0.3467 — [arXiv 2112.14370](https://ar5iv.labs.arxiv.org/html/2112.14370).
- Satisfaction: Lu et al. (SIGIR 2018), a lab study of mobile news reading, found clicks do not align with preference. Users often click then find content is not what they wanted. Viewport time, dwell time and read speed reflect preference at different phases, and replacing binary clicks in click-based metrics with predicted preference improved estimates of satisfaction [snippet] — [Webis anthology](https://ir.webis.de/anthology/2018.sigirconf_conference-2018.46).
- POPROX supplements behavioural data with weekly surveys because many readers only skim headlines, and notes few offline accuracy metrics capture fidelity to explicit preferences; little research exists on how long interventions take to take effect — [alphaXiv version](https://www.alphaxiv.org/abs/2509.12361.md).
- Long-term: a 2025 longitudinal study (Kasangu, Starke & Trattner) uses two data-collection phases and states its two-timepoint design does not capture long-term dynamics [snippet] — [UvA record](https://dare.uva.nl/id/fba116ce-302c-4469-858c-01acfbd1366c).
- A CEUR field study notes longitudinal assessments are rare in news [snippet] — [CEUR PDF](https://ceur-ws.org/Vol-4056/full1.pdf).

**Recommended practice (sourced).**
- Report accuracy together with coverage and diversity, as the RecSys Challenge did — [challenge paper](https://arxiv.org/html/2409.20483v1).
- Combine behavioural evaluation with surveys when possible — [POPROX](https://www.alphaxiv.org/abs/2509.12361.md).

### Inferences
- On MIND, without publish time, a proxy for freshness (first appearance in impressions, which the MIND paper uses for survival time) is the only option, and it should be disclosed as a proxy.

### Gaps
- Whether RADio treats calibration and fragmentation as named concepts was not confirmed from the excerpts read.
- No large public dataset found that links news recommendation exposure to long-term user satisfaction.

## Statistical testing and seeds

### Takeaway
Significance testing is underused in RecSys and seeds are often not reported; five or more seeds are the common recommendation. No news-specific guidance on impression-level testing was found, and the appropriate unit of analysis is the user rather than the impression.

### Cited Findings
- About 59% of RecSys papers from a prior two-year window used no statistical testing [secondary, citing Ihemelandu & Ekstrand] — [arXiv 2211.01261](https://arxiv.org/pdf/2211.01261v1.pdf); original — [arXiv 2109.06424](https://arxiv.org/pdf/2109.06424).
- Ihemelandu's dissertation reports Wilcoxon and sign tests have higher-than-expected Type I error at large sample sizes and recommends against them for recommender experiments [snippet] — [Boise State](https://scholarworks.boisestate.edu/td/2238/).
- With large evaluation sets, effect size should be used to determine practical significance [snippet] — [arXiv 2305.02461](https://arxiv.org/pdf/2305.02461.pdf).
- Variance sources include data split, random initialisation, hyperparameter selection and sample-level uncertainty, and testing only the first split could find spurious differences [snippet] — [arXiv 2211.01261](https://arxiv.org/pdf/2211.01261).
- Dagstuhl-linked best-practice write-up: repeat at least 5 times with different seeds for split and initialisation, report seeds. Performance of the same algorithm varied by up to 12% across splits, and seed-averaged repetition reduced spread to about 4% [snippet] — [Beel blog](https://isg.beel.org/blog/2024/10/08/a-call-for-evidence-based-best-practices-for-recommender-systems-evaluations/).
- News practice: MIND paper 10 repetitions; Iana et al. 5 runs; NewsRecLib averaged 5 runs — [MIND](https://msnews.github.io/assets/doc/ACL2020_MIND.pdf); [Iana](https://arxiv.org/pdf/2304.03112); [NewsRecLib](https://arxiv.org/pdf/2310.01146).
- EB-NeRD comparisons ran each method once with different pipelines, so are not controlled — [EB-NeRD paper](https://arxiv.org/html/2410.03432v1).
- MIND competition public leaderboard used 10% of test data — [technical report](https://msnews.github.io/assets/doc/3.pdf).

### Inferences
- Impressions from one user are not independent, so per-impression paired tests over millions of rows understate variance. A user-clustered bootstrap or per-user aggregation before testing is safer. This applies to the bootstrap comparison in this project's `newsrec/analysis.py` if it resamples impressions rather than users.
- At MIND scale, nearly any difference is significant, so reporting effect sizes and confidence intervals matters more than p-values.

### Gaps
- No news-specific methodological paper found on impression-level significance testing.
- No study found directly comparing user-level paired tests against seed-level variance on MIND.

## Metric issues for AUC/MRR/nDCG on impressions; group-level reporting

### Takeaway
Per-impression AUC, MRR and nDCG can disagree sharply, and AUC is the least position-aware; on MIND, AUC gains may not translate to top-of-list quality. Reporting by user group shows cold users score clearly lower, about 6 AUC points.

### Cited Findings
- AUC is the least position-aware metric, placing linear decay on rank — [IJCAI 2021 extended abstract](https://www.ijcai.org/proceedings/2021/0651.pdf).
- RecSys Challenge 2024: AUC, MRR and nDCG@K computed per impression, then averaged — [challenge paper](https://arxiv.org/html/2409.20483v1).
- Stacked AUC vs Group AUC: libraries compute these differently, and handle edge cases differently [snippet] — [arXiv 2206.12858](https://arxiv.org/pdf/2206.12858). Elliot's GAUC is user-wise and requires full-length recommendations [snippet] — [Elliot docs](https://elliot.readthedocs.io/en/latest/_modules/elliot/evaluation/metrics/accuracy/AUC/gauc.html).
- AUC and ranking metrics diverge in practice: contrastive training increases AUC by 8–12 points while decreasing MRR. Several models in Iana's Table 2 report exactly 50.0 AUC while nDCG@10 is about 29–39, unexplained in the text — [Iana et al.](https://arxiv.org/pdf/2304.03112). xMIND also reports MANNeR at 50.00 AUC — [xMIND](https://ar5iv.labs.arxiv.org/html/2403.17876).
- Cold-user reporting: on MIND, cold users (≤5 clicks) get AUC 63.29 vs heavy users 69.64 for NRMS, and 65.32 vs 71.23 for UniLM-based PLM-NR. Optimizing overall performance can reduce cold-user AUC ("unfairness" 0.05 small models, 0.32 big) — [ar5iv 2202.13607](https://ar5iv.labs.arxiv.org/html/2202.13607).
- MIND paper reports overlap vs unseen users separately (NRMS AUC 68.23 vs 67.41, reconstructed) and notes no significant difference on MRR and nDCG — [MIND paper](https://msnews.github.io/assets/doc/ACL2020_MIND.pdf).
- Bag of Tricks notes popularity is used as cold-start treatment but it performed worse on the test week — [technical report](https://msnews.github.io/assets/doc/3.pdf).

**Recommended practice (sourced).**
- Report AUC together with MRR and nDCG@K, per impression then averaged, as MIND and the RecSys Challenge do — [challenge paper](https://arxiv.org/html/2409.20483v1); [MIND paper](https://msnews.github.io/assets/doc/ACL2020_MIND.pdf).
- Report cold and heavy groups separately and check checkpoints selected for overall performance against cold-user performance — [ar5iv 2202.13607](https://ar5iv.labs.arxiv.org/html/2202.13607).

### Inferences
- An exact 50.0 AUC alongside nDCG@10 of about 38 is worth treating as a warning sign of a metric or score-tie issue in any pipeline. If a project gets this result, it should investigate before interpreting.
- Metric scale reporting differs (0.xx vs percent), and short impression lists mechanically raise MRR and nDCG, so absolute values are not comparable across datasets such as MIND and EB-NeRD with different negative ratios.

### Gaps
- No source found quantifying how impression length distribution affects per-impression metrics on MIND.
- The impression-length distribution of MIND was not found in a verifiable source.
