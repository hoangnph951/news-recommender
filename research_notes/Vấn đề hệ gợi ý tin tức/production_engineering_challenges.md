# Production and engineering challenges of real news recommender systems

Verification tags used below. No tag: I read the source text itself (paper, PDF, engineering post or full article). **[snippet]**: I saw only a search-tool extract of the page, because the page was not opened or the fetch failed. **[secondary]**: a third party's account of a primary source I could not open. Treat [snippet] and [secondary] items as lower confidence. Researched on 2026-11-09.

## Architecture: multi-stage funnels, ANN retrieval, and when they become necessary

### Takeaway
Funnels and ANN are driven by the size of the *active* candidate set, and most single publishers never reach the size that needs them. A publisher's pool is hundreds to tens of thousands of articles, often pre-filtered by editors. Aggregators and social platforms reach millions to hundreds of millions of items and do need multi-stage retrieval. No source I found gives a measured catalogue-size threshold specific to news.

### Cited Findings
**Active catalogue size and funnel shape, smallest to largest**
- NYT: over 250 stories published daily, with only 50 to 60 on the home page at once. Its pipeline has three steps: pooling (editors or a newsroom-defined query), ranking (mainly a contextual bandit), and finishing (guardrails and business rules) — [Nieman Lab 2024](https://www.niemanlab.org/2024/10/how-the-new-york-times-incorporates-editorial-judgment-in-algorithms-to-curate-its-home-page/)
- Aftenposten (Schibsted): the 34-day A/B dataset held 1,621 articles after cleaning. Editors set the eligible pool manually, and a weighted-score ranker orders it. No ANN or separate candidate-generation stage is described — [Aftenposten case study 2025](https://arxiv.org/html/2510.09136v1)
- Die Presse: candidates are articles from the last 48 hours plus editor-added older pieces, matched by cosine similarity on 25-dimensional LDA vectors. 17,372 articles were read over the two-week study — [Lacic et al.](https://www.know-center.at/filemaker/pdf_publikationen/2022ecir_news.pdf)
- Cốc Cốc Newsfeed (Vietnam): over 200 sources, more than 10K articles per day, and a candidate pool of about 50K articles over several days. Ranked lists are precomputed into Redis — [Cốc Cốc engineering blog 2021](https://careers.coccoc.com/blogs/newsfeed-recommendation-engine-building-up-its-tech-stack-from-scratch)
- Microsoft News: "tens of thousands" of new articles per day. The production log used for training held 1,202,576 articles over about 3 months. Recall@50 was measured by retrieving from the full production index with HNSW — [SpeedyFeed](https://ar5iv.labs.arxiv.org/html/2102.09268)
- Outbrain: inventory of "millions of content items", tens of billions of recommendations per day, target of several tens of milliseconds per request. Item embeddings are indexed in a distributed search engine and the user embedding is the query. Inner-product scoring runs over inverted indexes and business-rule filters use the engine's query language. The paper never mentions ANN — [Outbrain 2019](https://ar5iv.labs.arxiv.org/html/1907.03336)
- Google News 2007: over 4,500 sources and several million stories per month. It already used LSH (MinHash) for sublinear user near-neighbour search, because pairwise similarity was infeasible both online and offline. The frontend can supply candidates by edition, language and freshness, or candidates can be the union of cluster-clicked and covisited stories — [Das et al. 2007](https://archives.iw3c2.org/www2007/papers/paper570.pdf)
- Twitter (2023): 1,500 Tweets are extracted from a pool of hundreds of millions per request — [X engineering blog](https://blog.x.com/engineering/en_us/topics/open-source/2023/twitter-recommendation-algorithm) **[snippet; direct fetch returned 403]**
- LinkedIn 2019: a candidate generator selects a pool from "tens of thousands" of updates before final ranking — [LinkedIn engineering 2019](https://engineering.linkedin.com/blog/2019/06/community-focused-feed-optimization) **[snippet]**
- LinkedIn 2026: the multi-source retrieval architecture was replaced by one LLM-embedding retrieval system, reported at under 50 ms across millions of posts — [PPC Land summary of LinkedIn's post of 12 Mar 2026](https://ppc.land/linkedin-rebuilds-its-feed-from-scratch-with-llms-and-gpu-powered-ranking/) **[secondary; LinkedIn's post could not be fetched]**
- SmartNews job descriptions name candidate generation, ranking and post-ranking stages across For You, Search and Push — [job posting](https://apply.workable.com/smartnews/jobs/view/4EB4D79938.md) **[snippet; the extract did not make clear which of several SmartNews listings this came from]**

**Generic index-selection guidance (not news-specific)**
- Faiss suggests: below 1M vectors use IVF with K between 4√N and 16√N; 1M to 10M use `IVF65536_HNSW32`; 10M to 100M use `IVF262144_HNSW32`. Flat search suits small search volumes (about 1,000 to 10,000 searches) or exact-result needs. HNSW memory is about (d×4 + M×2×4) bytes per vector — [Faiss wiki](https://github.com/facebookresearch/faiss/wiki/Guidelines-to-choose-an-index)

**Engineering hazard: embedding/index version skew**
- Outbrain runs embedding recomputation at a different cadence from index builds, so an orchestrator polls for new embedding versions. Indexes are either rebuilt in shadow and swapped, or updated incrementally by mini-batches or a change queue. Items without a matching-version embedding fall back to a separate scoring path — [Outbrain 2019](https://ar5iv.labs.arxiv.org/html/1907.03336)

### Inferences
- My arithmetic, not a measurement: a 50K-article pool at 768 dimensions is about 154 MB as 32-bit floats (50,000×768×4 bytes). A brute-force dot product over it is about 38M multiply-adds per request. That suggests exact search is plausible for a single publisher and that ANN is optional until the pool or the per-request budget changes. It should be benchmarked before being relied on.
- The evidence supports treating editorial pooling and a 48-hour or similar time filter as the first "retrieval stage" for publishers. They cut the candidate set by orders of magnitude at near-zero compute.

### Gaps
- No published news-specific catalogue-size threshold for moving from exact search to ANN, or from one stage to many.
- The X, LinkedIn and SmartNews figures could not be confirmed from the primary pages. Light-ranker details for X (feature count, output size) appeared only in unofficial write-ups that disagree, so I excluded them.

## Freshness pipelines: time to recommendable, streaming counters, incremental updates, retraining cadence, drift

### Takeaway
Published cadences range from seconds (user state, bandit learner) through minutes (counters, model pushes) to hours (retraining). The strongest argument for fast updates is the MSN result: a one-day-old policy earned only 73% of a fresh policy's CTR on the next day and 46% on the day after. Almost nobody publishes a measured "publish to recommendable" latency.

### Cited Findings
**Published update cadences**

| System | Component | Cadence | Source |
|---|---|---|---|
| MSN Decision Service | Reward to deployed policy, measured with batching and caching removed | 7.3 s average | [Decision Service](https://ar5iv.arxiv.org/html/1606.03966) |
| MSN Decision Service | New model pushed to client library | Every 5 min | same |
| MSN Decision Service | Reward join window | 10 min | same |
| Gunosy | User vector | On each click (Kinesis, Lambda, DynamoDB) | [Gunosy](https://ar5iv.labs.arxiv.org/html/1909.01005) |
| Gunosy | Per-cluster CTR | Every 10 min | same |
| Gunosy | User clustering | Daily batch | same |
| Monolith (ByteDance) | Sparse embeddings to serving | Minute-level, incremental | [Monolith](https://ar5iv.labs.arxiv.org/html/2209.07663) |
| Monolith (ByteDance) | Dense parameters | Daily, at low traffic | same |
| Monolith (ByteDance) | Training parameter-server snapshot | Daily | same |
| Globo | Near-real-time ingest | Models "run in minutes" | [Globo 2022](https://ceur-ws.org/Vol-3228/abstract2.pdf) |
| Aftenposten | Matrix-factorization retrain | Every 3 hours, on 21 days of subscriber data | [Aftenposten](https://arxiv.org/html/2510.09136v1) |
| Google News 2007 | Click counters | Real time; each click can change scores | [Das et al.](https://archives.iw3c2.org/www2007/papers/paper570.pdf) |
| Google News 2007 | User clustering | Periodic offline MapReduce over a few months of clicks | same |
| Yahoo Today Module | Editor-curated article pool | Hourly refresh | [LinUCB](https://arxiv.org/html/1003.0146) |

**Item churn and staleness**
- Google News: the item set churns every few minutes, and the stories of interest are those from the last couple of hours, so "any model older than a few hours" may be of no use. Its response was to keep offline user clusters and update time-decayed story counters per cluster in real time — [Das et al.](https://archives.iw3c2.org/www2007/papers/paper570.pdf)
- MSN: a day-1 policy achieved 73% of the same-day policy's CTR on day 2 and 46% on day 3. The learning rate is reset daily to favour recent data — [Decision Service](https://ar5iv.arxiv.org/html/1606.03966)
- Globo reports that recommendation quality is strongly affected by the short lifetime of new items, and this motivated its near-real-time ingest — [Globo 2022](https://ceur-ws.org/Vol-3228/abstract2.pdf)

**Article age handling**
- Gunosy applies time decay after 1 hour since publication (TDF), or after 4 hours relative to the user's last access (UTDF). The user-relative variant won its A/B test: CTR 1.0318 and clicks/session 1.0576 against a control of 1.0, versus 1.0106 and 1.0332 for plain decay — [Gunosy](https://ar5iv.labs.arxiv.org/html/1909.01005)
- Cốc Cốc's ranking score uses hours since publication and blends a 6-hour short-term interest window with a two-week long-term window — [Cốc Cốc](https://careers.coccoc.com/blogs/newsfeed-recommendation-engine-building-up-its-tech-stack-from-scratch)
- Aftenposten enforces section-specific article lifetimes as a business rule — [Aftenposten](https://arxiv.org/html/2510.09136v1)

**Content embedding speed**
- SpeedyFeed's authors state that online encoding is not a bottleneck for Microsoft News, since only tens of thousands of new articles appear daily and can be encoded and cached cheaply — [SpeedyFeed](https://ar5iv.labs.arxiv.org/html/2102.09268)
- LinkedIn reportedly runs three independent nearline pipelines (prompt generation, embedding inference, index update). New posts are embedded "in near-real time", and posts gaining engagement are refreshed — [PPC Land](https://ppc.land/linkedin-rebuilds-its-feed-from-scratch-with-llms-and-gpu-powered-ranking/) **[secondary]**. Updates are batched in configurable windows, which trades GPU efficiency against freshness — [ZenML summary](https://www.zenml.io/llmops-database/next-generation-feed-ranking-with-llms-and-sequential-transformers) **[snippet, secondary]**
- NYT's content log: published content is appended to Kafka and consumers read from the log. A search consumer can tolerate "a minute or two" of delay after publication — [Confluent/NYT](https://www.confluent.io/es-mx/blog/publishing-apache-kafka-new-york-times/) **[snippet]**

**Online training mechanics (ByteDance Monolith)**
- User actions and features travel in separate Kafka queues and are joined by a Flink job on a unique request key, because arrival order is not guaranteed. Features wait in an in-memory cache and spill to an on-disk key-value store when delayed. Negative sampling is corrected by log-odds at serving time — [Monolith](https://ar5iv.labs.arxiv.org/html/2209.07663)
- Memory growth is limited by expiring inactive IDs and by frequency filtering. The sparse sync example is 100,000 updated IDs per minute at dimension 1024, about 400 MB per minute — [Monolith](https://ar5iv.labs.arxiv.org/html/2209.07663)
- Simulated on Criteo, online AUC was 79.66, 79.78 and 79.80 for 5 h, 1 h and 30 min sync, against batch AUC of about 79.4. On live ads traffic, online training beat batch by 14.03% to 18.08% in AUC over 7 days. Those live numbers are ads, not news, and are unusually large for an AUC comparison, so read them with care — [Monolith](https://ar5iv.labs.arxiv.org/html/2209.07663)

**Streaming infrastructure elsewhere**
- Flipboard converts real-time usage events from Kafka, S3 and MySQL into article features that are incrementally averaged into domain-level features, with continuous retraining — [Flipboard](https://engineering.flipboard.com/2017/04/domainranking)
- SmartNews: an older deck cites short article lifetimes as the reason for stream processing with Kinesis — [SlideShare](https://www.slideshare.net/mobile/smartnews/smartnews-141060700) **[snippet]**. A job ad cites millions of URLs analysed daily for near-real-time ranking — [TokyoDev listing](https://www.tokyodev.com/companies/smartnews/jobs/applied-machine-learning) **[snippet; the extract did not make clear which of several SmartNews listings this came from]**

### Inferences
- The pattern across Google News, Gunosy and Aftenposten is a two-speed design. Slow-moving user structure (clusters, latent factors) is computed in batch, and fast-moving item popularity or per-cluster CTR is updated in minutes. This is much cheaper than full online training and is the most replicable pattern for a small team.
- Monolith's minute-level sync is evidence for large platforms with very large ID spaces. It does not show that minute-level sync is necessary at publisher scale.

### Gaps
- I found no published measured latency from article publication to first recommendation at any named publisher.
- No news-specific measurements of feature-store latency. Vendor glossary claims such as "sub-10 ms" were excluded as non-primary.
- No primary figure for Toutiao's retraining latency. The "minutes" claim could not be confirmed.

## Serving latency and cost: language models, GPUs, precomputation, caching

### Takeaway
News requests are usually served within tens to hundreds of milliseconds by precomputing article embeddings and keeping the online step cheap. Pretrained language models hurt mostly at training time. Costs for news organisations are almost never published in currency terms.

### Cited Findings
**Latency budgets**
- Google News 2007: pages are generated within about a second, leaving "a few hundred milliseconds" for the recommender. Bigtable reads and writes must take on the order of a few milliseconds — [Das et al.](https://archives.iw3c2.org/www2007/papers/paper570.pdf)
- Gunosy: average list generation under 25 ms — [Gunosy](https://ar5iv.labs.arxiv.org/html/1909.01005)
- Outbrain: several tens of milliseconds per request — [Outbrain](https://ar5iv.labs.arxiv.org/html/1907.03336)
- MSN Decision Service: `ChooseAction` averages 0.2 ms, and CPU per request rose 4.9%, judged acceptable — [Decision Service](https://ar5iv.arxiv.org/html/1606.03966)
- Bloomberg NSTM: sub-second latency for thousands of requests daily, with finished overviews cached — [NSTM](https://ar5iv.labs.arxiv.org/html/2006.01117) **[snippet of paper text]**
- X/Twitter 2023: under 1.5 s on average end to end, about 5 billion executions a day, 220 s of CPU time per execution — [X engineering blog](https://blog.x.com/engineering/en_us/topics/open-source/2023/twitter-recommendation-algorithm) **[snippet]**
- LinkedIn 2026: sub-50 ms retrieval, with the service target thousands of QPS at sub-second latency — [PPC Land](https://ppc.land/linkedin-rebuilds-its-feed-from-scratch-with-llms-and-gpu-powered-ranking/) **[secondary]**

**Language-model and GPU cost**
- SpeedyFeed on Microsoft News data (4,720,192 users, 41,481,252 impressions): 4× V100 GPUs, 19.4 h for training with the framework against an estimated 2,497.5 h under a conventional workflow, a 128.7× speedup. The 2,497.5 h figure is extrapolated from average step time. Without tricks only about 30% of tokens are non-padding, and that rises above 70% with the proposed techniques — [SpeedyFeed](https://ar5iv.labs.arxiv.org/html/2102.09268)
- SpeedyFeed cost reductions: news text is capped at about 96 tokens across 3 segments, and news embeddings are cached in host memory with an expiry of 20 training steps. Caching pays off because the top 1% of articles take about 59.5% of clicks — [SpeedyFeed](https://ar5iv.labs.arxiv.org/html/2102.09268)
- LinkedIn 2026: 8 H100 GPUs for training, GPU serving, and a custom attention variant giving a 2× speedup — [PPC Land](https://ppc.land/linkedin-rebuilds-its-feed-from-scratch-with-llms-and-gpu-powered-ranking/) **[secondary]**. LLMs are reserved for candidate generation and post-ranking, to protect the real-time ranking loop — [InfoQ 2025](https://infoq.com/news/2025/09/linkedin-edge-recommendations) **[snippet; the search result did not make clear which of two InfoQ pages this came from]**
- Google News estimated a single-machine PLSI model at about 80 GB for 10M users, 10M items and 1,000 latent classes, which pushed it to MapReduce sharding — [Das et al.](https://archives.iw3c2.org/www2007/papers/paper570.pdf)

**Precomputation and caching trade-offs**
- Cốc Cốc serves ranked lists from Redis Cluster. Its author lists the high CPU load of recomputing lists for millions of users as an open problem. Redis memory and keyspace are tracked as operational metrics — [Cốc Cốc](https://careers.coccoc.com/blogs/newsfeed-recommendation-engine-building-up-its-tech-stack-from-scratch)
- Google News locally caches statistics on the serving nodes with an expiry window and may buffer writes. Splitting statistics servers from personalization servers lets serving continue on stale statistics if updates fail — [Das et al.](https://archives.iw3c2.org/www2007/papers/paper570.pdf)
- SmartNews' ad retrieval on Milvus cites a P99 target under 10 ms — [Zilliz case study](https://zilliz.com/blog/transforming-ad-recommendations-smartnews-journey-with-milvus.md) **[snippet, vendor, ads rather than news]**

### Inferences
- Per-user precomputation is simple but its cost scales with users × refresh rate and it can go stale during breaking news, as Cốc Cốc's open problem shows. Request-time scoring over a small cached candidate list scales with traffic instead. For small pools the second option is likely to fit within tens of milliseconds, based on Gunosy's result.
- Encoding news with a pretrained model at publish time is a low-volume batch job (thousands to tens of thousands of items per day), so GPU inference cost should be small compared with training or per-request LLM use.

### Gaps
- No news organisation disclosed monthly infrastructure or GPU costs. POPROX's paper on running a small research news recommender may contain such details, but its 15-page PDF was unreadable with my tools — [POPROX lessons](https://ceur-ws.org/Vol-4063/paper1.pdf) **[not read]**.

## Feedback loops, exploration vs exploitation, bandits, and initial exposure for fresh items

### Takeaway
Real deployments use bandits (Yahoo, MSN, NYT) or explicit exposure floors, because unexposed articles have no CTR estimate. The commonest practical solutions are an editorial or content-derived prior plus a guaranteed minimum exposure. Exploration data also needs correct logging, and MSN's experience shows that editor overrides can corrupt it.

### Cited Findings
**Bandit deployments**
- Yahoo Today Module (Li et al. 2010): LinUCB reported a 12.5% click lift over a context-free bandit. Table 1 shows disjoint LinUCB at 12.5% lift in the deployment bucket and 24.2% in the learning bucket over ε-greedy on full evaluation data. Evaluation used randomly served traffic from May 2009: about 4.7M events for tuning and 36M for a week of evaluation. Traffic is split into a small learning bucket and a usually larger deployment bucket — [LinUCB](https://arxiv.org/html/1003.0146)
- New arms start from an identity matrix and zero vector, and hybrid models share features across articles. The paper also mentions a warm start from offline CTR estimates. Editors add and remove articles from the pool — [LinUCB](https://arxiv.org/html/1003.0146)
- MSN Decision Service: more than 25% CTR improvement on the Slate segment over two weeks, and 5.3% on the Panel, which gets about 10× more traffic. Daily lift ranged from 18% to 55%. It uses default ε-greedy exploration at ε = 33%. A trained policy passed editorial ranking after about 65K interactions, about 1 minute at 1,000 requests/s — [Decision Service](https://ar5iv.arxiv.org/html/1606.03966)
- NYT: frequently uses a contextual bandit on home-page modules, tailoring by reader history or location — [Nieman Lab 2024](https://www.niemanlab.org/2024/10/how-the-new-york-times-incorporates-editorial-judgment-in-algorithms-to-curate-its-home-page/). A Times data scientist notes that bandits tend to optimise CTR, so candidate lists are tailored per placement — [Coenen Q&A](https://roundtable.ailovesdata.com/?p=837) **[snippet]**

**Initial exposure for fresh items**
- NYT exposure minimum: each story gets a minimum number of impressions before the algorithm takes over. Higher minimums boost exposure but can reduce engagement, and the value is set with newsroom partners and A/B tests. Boosted stories start at the top and fall at an editor-set rate until they re-enter the bandit — [Nieman Lab 2024](https://www.niemanlab.org/2024/10/how-the-new-york-times-incorporates-editorial-judgment-in-algorithms-to-curate-its-home-page/)
- Toutiao: a new story gets an initial recommendation value from quality and potential readership. Likes, comments and shares raise it, while dislikes and short reads lower it, and it decays over time — [TechNode 2019](https://technode.com/2019/10/23/how-does-the-bytedance-algorithm-work/)
- Aftenposten's recency score uses an editorial "initial news value" plus publication time — [Aftenposten](https://arxiv.org/html/2510.09136v1)
- Cốc Cốc: for newly crawled articles with no Newsfeed clicks, it uses visits to the news site recorded by the Cốc Cốc browser as the click signal — [Cốc Cốc](https://careers.coccoc.com/blogs/newsfeed-recommendation-engine-building-up-its-tech-stack-from-scratch)
- Gunosy: articles never displayed get no CTR score, and the paper leaves a bandit or CTR-prediction fix out of scope. This is an openly stated gap in a production system — [Gunosy](https://ar5iv.labs.arxiv.org/html/1909.01005)
- Aftenposten's matrix-factorization model only trains on articles with at least 100 clicks in 21 days. Newer articles rely on the non-personalized scores, though the paper does not spell out how they are treated — [Aftenposten](https://arxiv.org/html/2510.09136v1)
- Pinterest (adjacent domain): cold-start work increased fresh-content engagement by 10% without hurting overall engagement — [arXiv 2512.17277](https://arxiv.org/abs/2512.17277v1) **[snippet]**

**Feedback-loop handling**
- Flipboard deliberately excludes popularity as a quality signal because feed position creates a feedback loop, and uses follow-up actions after reading instead — [Flipboard](https://engineering.flipboard.com/2017/04/domainranking)
- MSN found that editorial locking can override the chosen action, so the logged action no longer matches its recorded probability. In simulation on MSN data, this caused a 3.0× train/test discrepancy. Using the decision itself as a feature caused 8.7× — [Decision Service](https://ar5iv.arxiv.org/html/1606.03966)
- Google News used interleaving with rotating lead position to remove position bias when comparing algorithms — [Das et al.](https://archives.iw3c2.org/www2007/papers/paper570.pdf)
- Aftenposten's personalized arm reduced popularity concentration (whole-period ARP 421.4 to 353.5) and raised daily click coverage (0.902 to 0.938) — [Aftenposten](https://arxiv.org/html/2510.09136v1)

### Inferences
- A workable minimum for a small system is a prior from content or editors, a capped exposure floor, and logging of the propensity actually served, including editorial overrides. All three parts come from production reports (NYT, Toutiao, MSN).
- Bandit results reported as lift over ε-greedy (Yahoo) and over editorial ranking (MSN) use different baselines and should not be compared directly.

### Gaps
- No published data on the typical size of NYT's exposure minimums or Toutiao's initial traffic pool. Values are described as tuned but not disclosed.
- No SmartNews paper on cold-start exploration was found. Two 2025 industry papers on allocating impressions to fresh items surfaced, but I could not confirm their affiliation — [arXiv 2505.09033](https://arxiv.org/abs/2505.09033) **[snippet]**.

## Multi-objective ranking, editorial control, breaking news, deduplication, content safety

### Takeaway
Pure engagement ranking is uncommon at legacy publishers: engagement is one score mixed under editorial caps, as at Aftenposten and NYT. Deduplication is a large-scale step of its own at aggregators, where about 80% of incoming articles can be duplicates. Breaking news is a measurable failure case for personalization.

### Cited Findings
**Objectives beyond clicks**
- Yahoo homepage stream: dwell time was found to complement or even replace click signals, needing normalisation across devices and contexts. Optimising for dwell time raised both dwell time and CTR — [Yi et al. 2014 metadata](https://bibtex.github.io/RecSys-2014-YiHZLR.html), [press summary](https://martech.org/yahoo-scientists-measure-dwell-time-alternative-click-rate) **[snippet; full text not read]**
- Yahoo! JAPAN embedding-based recommender: live A/B showed CTR +23% and total duration +10% over a word-based method, serving over ten million unique users per day — [Okura et al. 2017](https://research.lycorp.co.jp/en/publications/233) **[abstract only]**
- Flipboard's quality features include a "quickback": a view with under 10% completion, a possible sign of pop-ups or low quality — [Flipboard](https://engineering.flipboard.com/2017/04/domainranking)
- Aftenposten's A/B reported CTR 0.524 to 0.601 (+14.6%, p<0.001) with no change in Canceled Click Rate (0.015 in both groups) and near-flat reading percentage (48.9 vs 48.8) and duration (103.4 s vs 105.1 s). Impressions per user fell (22.46 to 19.83) — [Aftenposten](https://arxiv.org/html/2510.09136v1)
- Financial Times: AI-personalised paywall messaging raised conversion by almost 300% (about 280% as stated by the speaker) and lifetime value by 7%. This is a paywall result, not a ranking result, and is self-reported at a trade panel — [Press Gazette, 29 Sep 2025](https://pressgazette.co.uk/publishers/digital-journalism/ft-says-ai-personalised-paywall-messaging-has-tripled-conversion-rate/)
- Washington Post's "Clavis" combined content-based personalization with collaborative popularity — [Knight Lab 2015](https://knightlab.northwestern.edu/2015/06/03/how-the-washington-posts-clavis-tool-helps-to-make-news-personal/) **[snippet]**. An aggregator credits it with a 95% CTR increase — [bestpractice.ai](https://bestpractice.ai/ai-use-cases/case-studies/media-entertainment/washington-post-helps-improve-click-through-rate-by-95-on-its-story-recommendations-using-machine-learning) **[snippet, unverified aggregator]**

**Editorial control mechanisms (Aftenposten, NYT)**
- Aftenposten: editors place the first four front-page slots and three to four others, and up to 90% of remaining slots are algorithmic. Editors set the pool, including a minimum number of opinion pieces. The score is a weighted average of popularity, recency and past front-page performance, set at 0.50/0.25/0.25 at baseline. The personalized variant is 0.40/0.20/0.20 plus a 0.20 personalization term, with weights set manually by a cross-functional team — [Aftenposten](https://arxiv.org/html/2510.09136v1)
- NYT: nearly half the home page is programmed with algorithmic help. Editors can pin stories or assign importance, and importance can be inferred from time spent in prominent positions and blended with bandit output — [Nieman Lab 2024](https://www.niemanlab.org/2024/10/how-the-new-york-times-incorporates-editorial-judgment-in-algorithms-to-curate-its-home-page/)
- NYT repetition controls: already-read and already-seen filters. "Smart refreshing" counts impressions within an editor-set interval as one, so frequent visitors do not see constant churn. After the features module went algorithmic, daily editor updates to it fell by about a third — same source
- Toutiao's lead engineer stressed that the team continuously directs and monitors models instead of leaving all decisions to machines — [TechNode 2018](https://technode.com/2018/01/12/toutiao-algorithm/)

**Breaking news as a failure mode**
- Die Presse: on the COVID-19 lockdown announcement, mobile and tablet recommendations were seen more often but CTR dropped, mostly among anonymous users, who wanted popular event articles that content-based recommendations did not supply. Popularity concentration peaked for both anonymous users and subscribers during major events — [Lacic et al.](https://www.know-center.at/filemaker/pdf_publikationen/2022ecir_news.pdf)
- Google News: a personalized blend beat recent-popularity by 38% on average over 5 to 6 months, but Popular occasionally won on irresistible celebrity stories — [Das et al.](https://archives.iw3c2.org/www2007/papers/paper570.pdf)
- NYT lets editors add secondary breaking coverage through self-service algorithmic modules — [Nieman Lab 2024](https://www.niemanlab.org/2024/10/how-the-new-york-times-incorporates-editorial-judgment-in-algorithms-to-curate-its-home-page/)
- Aftenposten's authors warn that heavy personalization could push very recent news down for some readers — [Aftenposten](https://arxiv.org/html/2510.09136v1)

**Story deduplication**
- Feedly: "hundreds of thousands" of articles per day (about 20 per second), about 80% of which duplicate another article. It uses exact lookups plus LSH at over 80% similarity. Density-based clustering is quadratic, and batch clustering of 20k articles takes 15 to 20 minutes, so it propagates story assignments from known duplicates through a stream and clusters new articles against a week of history — [Feedly engineering](https://feedly.com/engineering/posts/reducing-clustering-latency)
- Google News treats a "story" as a cluster of articles from many publishers, and recommends at story level — [Das et al.](https://archives.iw3c2.org/www2007/papers/paper570.pdf)
- Bloomberg NSTM performs online clustering of incoming stories using cosine similarity between NVDM embeddings. The ingestion side handles millions of stories per day — [NSTM](https://ar5iv.labs.arxiv.org/html/2006.01117) **[snippet of paper text]**
- Cốc Cốc deduplicates crawled articles before use — [Cốc Cốc](https://careers.coccoc.com/blogs/newsfeed-recommendation-engine-building-up-its-tech-stack-from-scratch)
- Near-duplication is not transitive (a≈b and b≈c do not imply a≈c), so chaining links can merge unrelated stories — [Microsoft Research paper](https://www.microsoft.com/en-us/research/wp-content/uploads/2013/05/paper-1.pdf) **[snippet]**. Paywalled and aggregated feeds are the subject of a 2025 industry paper — [NAACL Industry 2025](https://aclanthology.org/2025.naacl-industry.73/) **[snippet]**

**Content safety and quality**
- Toutiao: AI screens poor-quality and sexually explicit material. It announced hiring 2,000 content review editors after regulators penalised it, and suspended several news verticals for 24 hours — [TechNode 2018](https://technode.com/2018/01/12/toutiao-algorithm/)
- Flipboard labelled under 1% of millions of domains (thousands of spam and thousands of trusted partner domains) and trained a classifier to predict editorial judgement. Its best stack reached accuracy 0.875 and specificity 0.601 in 5-fold CV. It retrains continuously because spammers adapt — [Flipboard](https://engineering.flipboard.com/2017/04/domainranking)
- Flipboard is reported to feature up to 300,000 articles per day with 20 human curators — [eMarketer](https://www.emarketer.com/content/publishers-use-ai-for-content-recommendations-and-ad-targeting) **[snippet]**
- Google News drops clicks from users with abnormally high click rates. The top 1,000 users were excluded from its evaluation data as suspected bots — [Das et al.](https://archives.iw3c2.org/www2007/papers/paper570.pdf)
- Aftenposten filters bots by event rate, very short rapid-action sessions, and repeated clicks on articles over 10 days old — [Aftenposten](https://arxiv.org/html/2510.09136v1)

### Inferences
- Reserving editorial slots and capping the personalization weight (Aftenposten: 20%) is a cheap way to deliver editorial values, and it preserves a place for breaking news without a dedicated system.
- Running deduplication before ranking reduces both clustering cost (Feedly) and redundant slates, so it should sit at ingest rather than in re-ranking.
- A breaking-news mode that raises the popularity weight when a traffic spike is detected is suggested by the Die Presse result. No source directly reports such a switch.

### Gaps
- No reliable published details of how large platforms detect breaking news automatically.
- No published numbers linking recommender changes to subscription retention at a named publisher. Paywall studies generally do not isolate the ranking effect.
- Vendor deduplication figures (for example, roughly 5% false-negative rates) were excluded because I could not attribute them to a specific page with confidence.

## Monitoring, A/B testing infrastructure, guardrails, rollback

### Takeaway
The most detailed account is MSN's Decision Service, whose lesson is that logging correctness and reproducibility catch more problems than model metrics. Publishers commonly add newsroom-facing tooling as well. Explicit automated rollback for news recommenders is almost undocumented.

### Cited Findings
- MSN Decision Service logs (context, action, probability) at decision time and joins rewards later through a Redis-based multi-tenant Join Service. It gives real-time counterfactual estimates of alternative policies against the editorial baseline at about 10 s lag. Alerts on those estimates were planned but not yet live when the paper was written — [Decision Service](https://ar5iv.arxiv.org/html/1606.03966)
- Simulated failures on MSN data increased train/test discrepancy by: incorrect logged probability 3.0×, decision-as-feature 8.7×, deleted feature 2.4×, modified feature 1.2×, reward-delay bias 1.3× (1.7× with a constant learning rate). A real Vowpal Wabbit bug was found through offline reproducibility — [Decision Service](https://ar5iv.arxiv.org/html/1606.03966)
- Learner throughput falls with slate size: 2,778, 1,666 and 1,149 events/s for 10, 20 and 30 articles per decision — [Decision Service](https://ar5iv.arxiv.org/html/1606.03966)
- NYT tooling: a browser extension shows active algorithmic modules, previews A/B variants and lists eligible stories. Automated alerts flag pool additions and headline or summary changes, and a near-real-time dashboard tracks algorithmically programmed stories — [Nieman Lab 2024](https://www.niemanlab.org/2024/10/how-the-new-york-times-incorporates-editorial-judgment-in-algorithms-to-curate-its-home-page/)
- Aftenposten ran a randomized 34-day A/B test with about 58,000 subscribers. It tracked canceled clicks, reading percentage, duration, popularity concentration and section Gini (impressions 0.650 to 0.615) as secondary metrics, with ongoing newsroom review — [Aftenposten](https://arxiv.org/html/2510.09136v1)
- Globo evaluates per-portal strategies in an "experimentation culture", with metrics tracked along with stakeholders — [Globo 2022](https://ceur-ws.org/Vol-3228/abstract2.pdf)
- Cốc Cốc's dashboards cover DAU, CTR, impressions, clicks and Redis memory and keyspace — [Cốc Cốc](https://careers.coccoc.com/blogs/newsfeed-recommendation-engine-building-up-its-tech-stack-from-scratch)
- Page load time is a standard guardrail at sites like MSN and Bing. A deck drawing on Kohavi's material reports a test with an 8.32% page-load-time increase on msn.com — [UNC lecture deck](https://ils.unc.edu/courses/2018_spring/inls509_001/lectures/14-AB-Testing.pdf) **[snippet, teaching material]**
- A/B metrics gathered during the transition to a new steady state are biased indicators of long-term performance when retention changes. This is a theoretical model and not news-specific — [Ma 2024](https://arxiv.org/abs/2402.13959)
- Fallback designs: Google News can keep serving on stale statistics if statistics servers fail — [Das et al.](https://archives.iw3c2.org/www2007/papers/paper570.pdf). Monolith snapshots training parameter servers daily, and its authors report almost no quality loss from that interval under an assumed 0.01% daily failure rate — [Monolith](https://ar5iv.labs.arxiv.org/html/2209.07663)

### Inferences
- A one-month CTR-positive test such as Aftenposten's can miss retention effects (Ma 2024). For publishers, a long-running holdout may be the more appropriate design, but none of these sources reports one.
- The MSN multipliers suggest a checklist of logging tests should have higher priority than model tuning in a new system.

### Gaps
- I found no published account of automated rollback triggered by guardrails at a news recommender.
- No published long-term holdout results from news publishers linking personalization to churn.

## Case studies

### Takeaway
The richest public engineering record comes from MSN, Google News, Yahoo, Gunosy, Aftenposten, NYT and ByteDance. Vietnamese public engineering information is limited to Cốc Cốc. I found no technical disclosure from Báo Mới, VnExpress or Zing.

### Cited Findings
Details for most organisations appear in the sections above. Distinctive points and remaining coverage:
- **Microsoft News/MSN**: Decision Service became the production default for logged-in users in early 2016, serving tens of millions of users and thousands of requests per second — [Decision Service](https://ar5iv.arxiv.org/html/1606.03966). SpeedyFeed's abstract and Microsoft's summary mention improvements in an online A/B test — [search extract](https://www.arxiv-vanity.com/papers/2102.09268/) **[snippet]**, while the full text I read reports only offline results, so the A/B claim has no published numbers — [SpeedyFeed](https://ar5iv.labs.arxiv.org/html/2102.09268)
- **Google News**: Liu et al. 2010 deployed a Bayesian interest model built from click logs combined with existing collaborative filtering. Google's page reports better quality and more frequent visits on live traffic, but gives no numbers — [Google Research](https://research.google/pubs/personalized-news-recommendation-based-on-click-behavior/). I could not verify the commonly quoted "30.9%" figure.
- **ByteDance/Toutiao**: Monolith's paper reports integration into BytePlus Recommend and ads A/B tests, but does not state deployment in Toutiao — [Monolith](https://ar5iv.labs.arxiv.org/html/2209.07663). Reported scale of Toutiao: about 115M DAU and almost 1.5M publishers; the system was reportedly based initially on Wide & Deep, per one unnamed source — [TechNode 2019](https://technode.com/2019/10/23/how-does-the-bytedance-algorithm-work/)
- **Gunosy (Japan)**: serverless user modelling on AWS, deployed on Gunosy, NewsPass and LUCRA, described as "million-scale" — [Gunosy](https://ar5iv.labs.arxiv.org/html/1909.01005)
- **Globo (Brazil)**: portals reach 100M unique daily users and publish thousands of articles and videos a day — [Globo 2022](https://ceur-ws.org/Vol-3228/abstract2.pdf). Its academic CHAMELEON work used Globo data — [Moreira et al.](https://arxiv.org/pdf/1808.00076v3.pdf) **[snippet]**
- **Schibsted**: Aftenposten is owned by Schibsted and the system credits Schibsted's "Curate" team. Aftenposten reaches about 700,000 daily users — [Aftenposten](https://arxiv.org/html/2510.09136v1)
- **Bloomberg**: the closest public system is NSTM, a query-driven news overview used by hundreds of thousands of readers, built on a customised Solr. It is not a personalized recommender — [NSTM](https://ar5iv.labs.arxiv.org/html/2006.01117) **[snippet]**
- **Flipboard**: covered above. Indexed hundreds of millions of articles in the year before the 2017 post — [Flipboard](https://engineering.flipboard.com/2017/04/domainranking)
- **BBC**: public-service values are hard to translate into metrics, so there is no clearly defined objective function — [Knight Columbia](https://knightcolumbia.org/content/recommenders-with-values-developing-recommendation-engines-in-a-public-service-organization) **[snippet]**. Broadcast-era production workflows left metadata gaps for recommendation — [BBC Design + Engineering 2019](https://medium.com/bbc-design-engineering/developing-personalised-recommender-systems-at-the-bbc-e26c5e0c4216) **[snippet; direct fetch returned 403]**
- **DPG Media**: job ads describe APIs powering all news brands and (near) real-time data pipelines, serving millions of recommendations per day for products including HLN.be and nu.nl — [job posting](https://magnet.me/en/opportunity/989318/machine-learning-engineer) **[snippet; the employer is inferred, not named in the extract]**
- **Cốc Cốc (Vietnam)**: about 600 to 700K daily Newsfeed users. Stack: ClickHouse, Kafka, Redis Cluster, Kubernetes. Models: a 14-class category classifier trained on 316K articles and a 150-topic model on 6M articles, plus CF and GraphSAGE in the matching layer. Ranking in the first version is a score formula; tree or GNN models were listed as future work needing more GPU — [Cốc Cốc](https://careers.coccoc.com/blogs/newsfeed-recommendation-engine-building-up-its-tech-stack-from-scratch)
- **Báo Mới**: a Crunchbase profile says it automatically aggregates, classifies and shows about 6,500 items per day from nearly 200 sources, arranged by reader preference (company-written, not technical) — [Crunchbase](https://www.crunchbase.com/organization/baomoi) **[snippet]**. VNG acquired it in 2012 — [Wikipedia](https://en.wikipedia.org/wiki/B%C3%A1o_M%E1%BB%9Bi) **[snippet]**
- **Vietnamese academic prototypes**: Cần Thơ University's NewsRES uses content-based recommendation because it lacks enough users for CF — [CTU Journal](https://ctujsvn.ctu.edu.vn/index.php/ctujsvn/article/view/1920) **[snippet]**

### Inferences
- Cốc Cốc is the most relevant template for a Vietnamese deployment: comparable language and news ecosystem, simple score-based ranking, Redis serving, and a browser-derived click prior for cold start.

### Gaps
- I found no technical disclosures from VnExpress, Zing/Znews or Báo Mới about recommender architecture, latency or freshness.
- I found no primary engineering write-ups on recommenders at Bloomberg or the Washington Post beyond the sources above, and no DPG Media-authored engineering post.
- NYT's engineering talk "Architecting for news recommendations" was found only as a conference listing with no technical content available — [O'Reilly 2019](https://conferences.oreilly.com/software-architecture/sa-ny-2019/public/schedule/detail/71941.html) **[snippet]**.
- SmartNews' engineering post on large-scale deep learning failed to load on two attempts. Details about moving offline tasks to Flink and caching in key-value storage are only from a search extract — [SmartNews Medium](https://medium.com/smartnews-inc/large-scale-deep-learning-model-engineering-at-smartnews-e3cb8dd0fbf3) **[snippet]**.

## Non-logged-in users, cross-device identity, cookie loss, consent

### Takeaway
Most news traffic can be anonymous (89% in the one publisher study with a figure), yet many of the best-documented systems personalize only logged-in or subscribed users. Session-only profiles are the normal solution for anonymous readers. Browser storage limits make long-term anonymous identity unreliable.

### Cited Findings
- Die Presse: about 89% of traffic in a two-week study was anonymous, and 77.3% of anonymous traffic was on mobile. Anonymous profiles use only articles read in the current session, while subscribers use their entire history. Subscribers read a far narrower set (about 18.7% of the 17,372 articles) — [Lacic et al.](https://www.know-center.at/filemaker/pdf_publikationen/2022ecir_news.pdf)
- A Globo-linked paper states that most news users are not logged in, and that short-term interest must be estimated from a few interactions — [Moreira et al.](https://ar5iv.labs.arxiv.org/html/1904.10367) **[snippet]**
- Aftenposten: the personalized model trains only on subscriber data and ignores anonymous clicks. The A/B test was limited to paying subscribers on mobile — [Aftenposten](https://arxiv.org/html/2510.09136v1)
- MSN: logged-in users have demographics and topics of previously clicked stories, while anonymous users have location only — [Decision Service](https://ar5iv.arxiv.org/html/1606.03966)
- Google News 2007: personalization was limited to signed-in users who opted in to Search History. New users relied on covisitation from limited history — [Das et al.](https://archives.iw3c2.org/www2007/papers/paper570.pdf)
- LA Times: a 2024 paper addresses unregistered users arriving directly on article pages, using LLM-based item-to-item "More to Read"; TF-IDF and GTE performed similarly and beat a popularity baseline — [ACM record](https://unpaywall.org/10.1145%2F3640457.3688031) **[snippet]**
- Safari: third-party cookies are blocked by default since March 2020. Script-writable storage is deleted after seven days of Safari use without user interaction with the site, matching the limit on client-side cookies — [WebKit](https://webkit.org/blog/10218/full-third-party-cookie-blocking-and-more/)
- Chrome: Google announced on 22 April 2025 it would keep its current third-party cookie choice approach instead of adding a standalone prompt — [TechRepublic](https://www.techrepublic.com/article/new-google-chrome-privacy-sandbox-third-party-ads/) **[snippet]**
- Consent-or-pay: The Independent charges £4 per month for an ad-free site where users opt out of personalisation or tracking — [Press Gazette 2025](https://pressgazette.co.uk/publishers/digital-journalism/ft-says-ai-personalised-paywall-messaging-has-tripled-conversion-rate/)

### Inferences
- Cross-device identity effectively requires login, because none of the sources describes a non-login method for news personalization. Probabilistic matching is discussed only in advertising commentary.
- A first-party cookie plus server-side session state is likely to be adequate for session-based recommendation, since the systems above need only recent history. The 7-day Safari limit primarily threatens long-term anonymous profiles, not session ones.

### Gaps
- Only one publisher-level figure for anonymous traffic share was found. I found no cross-publisher benchmark.
- I found no published share of readers who decline personalization consent at a named publisher. A search extract says the FT's AI paywall applies only to about 30 to 40% of its audience who consented to tracking, but the Press Gazette article does not contain this, and I could not confirm which page it came from.
- I found no public engineering write-up of cross-device identity resolution for news recommendation.

## Multi-tenant, multi-language, multi-region considerations

### Takeaway
Public evidence is thin. Multi-brand operation is mostly described at the level of "one team, many brands, different stakeholders". Research shows English-trained text models degrade across languages, which is directly relevant to Vietnamese. I found no primary source on multi-region serving for news recommenders.

### Cited Findings
**Multi-tenant and multi-brand**
- Globo: each portal has its own domain stakeholder, strategies combine different algorithm families per domain, and observed metrics vary by portal — [Globo 2022](https://ceur-ws.org/Vol-3228/abstract2.pdf)
- Schibsted's Curate recommendation system is used across several large news brands — [podcast description](https://poddtoppen.se/podcast/1801014651/insight-shapes-news/14-algorithms-vs-editors-who-decides-what-you-read-at-scale-christoph-schmitz-at-schibsted) **[snippet]**. Aftenposten's implementation keeps rules such as section lifetimes editor-set — [Aftenposten](https://arxiv.org/html/2510.09136v1)
- MSN's Join Service is multi-tenant, and MSN has deployed the system "a half dozen ways" — [Decision Service](https://ar5iv.arxiv.org/html/1606.03966)
- Gunosy deploys one system across three apps — [Gunosy](https://ar5iv.labs.arxiv.org/html/1909.01005)

**Multi-language**
- Google News argued that a content-agnostic CF approach is easily adapted to other languages, and its frontend generates candidates by edition and language — [Das et al.](https://archives.iw3c2.org/www2007/papers/paper570.pdf)
- xMIND machine-translates MIND into 14 languages. Existing recommenders degrade significantly in cross-lingual evaluation, with low-resource languages weakly aligned to English — [xMIND](https://arxiv.org/html/2403.17876v1) **[snippet]**
- A news-adapted encoder over frozen multilingual embeddings was proposed with late click-behaviour fusion, reporting nDCG@10 up to 39.01% in cross-lingual tests — [NaSE](https://arxiv.org/html/2406.12634v2) **[snippet]**

### Inferences
- Content-agnostic signals (covisitation, popularity) transfer across languages at no cost, while text encoders need per-language validation. For Vietnamese, a local topic or category model (as in Cốc Cốc) or a validated multilingual encoder would be a safer starting point than an English-trained news encoder.

### Gaps
- No primary source on how MSN, Google News or SmartNews operate across markets (for example, per-market models, data residency).
- No published engineering details on multi-region serving, cross-region consistency of counters, or data-residency effects for news recommenders.
