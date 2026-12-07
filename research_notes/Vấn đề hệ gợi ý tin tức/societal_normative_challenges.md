# Societal, normative, ethical and legal challenges of news recommender systems

Verification note, applying to the whole file. Paper claims marked "abstract" were read from the abstract text retrieved through the OpenAlex, Europe PMC or arXiv APIs, not from the full paper. Links point to the DOI or publisher page. EUR-Lex did not return content to automated fetching (empty response), so EU statutory text was read from third-party mirrors of the final text (eu-digital-services-act.com, streamlex.eu, gdpr-info.eu); check it against the Official Journal before quoting it as law. Vietnamese law was read partly from an English translation of Decree 356 hosted on a Vietnamese government-linked site, and otherwise from law-firm and press summaries. Anything not confirmed appears under Gaps.

## 1. Filter bubbles and echo chambers: what does the empirical evidence say, and is the effect as large as claimed?

### Takeaway
For the average user, the strong filter-bubble claim is not supported: audits of news aggregators and search mostly find homogeneity and source concentration, and user choice outweighs ranking. The effect is not zero, though. Segregation is real at the tails and on Facebook-type platforms, and the 2026 X experiment shows a feed algorithm can shift political opinions. Most evidence concerns platforms in the US, not publisher-owned news recommenders.

### Cited Findings

**Audits of news and search: mostly no personalisation bubble, but homogenisation**
- Haim, Graefe and Brosius tested implicit and explicit personalisation on Google News. Apart from small implicit-personalisation effects on content diversity they found no support for the filter-bubble hypothesis, but they did find Google News over-represents some outlets and under-represents other highly frequented ones (abstract) — [Haim et al. 2018, Digital Journalism](https://doi.org/10.1080/21670811.2017.1338145)
- Nechushtai and Lewis had 168 participants search Google News from their own accounts. Users of differing politics and locations "were recommended very similar news", and five outlets accounted for 49% of 1,653 recommended items (read through secondary record; check exact figures in the paper) — [Nechushtai & Lewis 2019, CHB](https://doi.org/10.1016/j.chb.2018.07.043); [SSRC MediaWell record](https://mediawell.ssrc.org/news-items/what-kind-of-news-gatekeepers-do-we-want-machines-to-be-filter-bubbles-fragmentation-and-the-normative-dimensions-of-algorithmic-recommendations-computers-in-human-behavior/?pdf=48557)
- The cross-platform follow-up (N = 1,598; Google, Google News, Facebook, YouTube, Twitter) concludes that "rather than creating filter bubbles", platform sorting "strongly homogenize[s]" exposure, at least in top results (abstract) — [Nechushtai, Zamith & Lewis 2023](https://doi.org/10.1080/15205436.2023.2173609)
- Apple News audit: minimal personalisation in algorithmic Trending Stories and no location-based adaptation. Human-curated Top Stories beat algorithmic curation on source diversity, concentration and evenness; the algorithmic section carried more celebrity and entertainment "soft news" (abstract) — [Bandy & Diakopoulos 2020, ICWSM](https://doi.org/10.1609/icwsm.v14i1.7277)
- Google Search in the 2018 and 2020 US elections: participants' own engagement contained more identity-congruent and unreliable sources than their search results exposed them to, so choice rather than curation is the primary driver (abstract) — [Robertson et al. 2023, Nature](https://doi.org/10.1038/s41586-023-06078-5)
- Survey data from four countries: people who find news through search use more sources and have more balanced repertoires, which the authors call "automated serendipity" (abstract; self-report) — [Fletcher & Nielsen 2018](https://doi.org/10.1080/21670811.2018.1502045)

**Publisher-style recommenders**
- Simulated recommendations on a Dutch broadsheet (21,973 articles, 500 users): all logics tested gave fairly diverse sets, on par with human editors, and history-based recommendation can substantially increase topic diversity (abstract; simulation, not behaviour) — [Möller et al. 2018](https://doi.org/10.1080/1369118X.2018.1444076)
- Two online studies (over 1,200 users, 1.5 months): the recommender gave more diverse reading and higher article coverage than non-personalised editorial rankings (abstract) — [Beyond Optimizing for Clicks, arXiv 2004.09980](https://arxiv.org/abs/2004.09980)
- A/B test at a major Norwegian legacy publisher: modest "controlled personalization" raised CTR, increased diversity and catalogue coverage, and reduced popularity bias (abstract; industry-authored) — [arXiv 2510.09136](https://arxiv.org/abs/2510.09136)

**Prevalence and media diets**
- US browsing data: most people have moderate media diets; Democrat-Republican overlap was nearly 65% in 2015 and about 50% in 2016. "If online 'echo chambers' exist, they are a reality for relatively few people" who may have disproportionate influence (abstract) — [Guess 2021, AJPS](https://doi.org/10.1111/ajps.12589)
- UK survey (N = 2,000): the politically interested and those with diverse media diets tend to avoid echo chambers — [Dubois & Blank 2018](https://www.rcmediafreedom.eu/Resources/Academic-sources/The-echo-chamber-is-overstated-the-moderating-effect-of-political-interest-and-diverse-media). The authors' own summary puts those at risk at about 8% of online adults in Britain — [OII summary](https://www.oii.ox.ac.uk/the-myth-of-the-echo-chamber/)
- Reuters Institute review: 6–8% of the UK public is in a partisan news echo chamber; the US is the outlier, the only one of seven countries where more than 10% relied only on partisan news; no support for the filter-bubble hypothesis; search and social generally lead to slightly more diverse use; most research is US-based and may not generalise — [Ross Arguedas et al. 2022](https://reutersinstitute.politics.ox.ac.uk/echo-chambers-filter-bubbles-and-polarisation-literature-review)
- Bruns argues the concept was never properly defined, that the evidence is weak outside ideological extremes, that the debate resembles a moral panic built on technological determinism, and that the more useful question is why groups read the same information so differently — [Bruns 2019, Internet Policy Review](https://policyreview.info/concepts/filter-bubble)

**Evidence pointing the other way, or complicating the picture**
- Facebook, 208 million US users, 2020: ideological segregation is high and rises from potential exposure to actual exposure to engagement, with an asymmetric conservative corner holding most fact-checker-flagged misinformation (abstract). This shows curation adds segregation, against a pure "no effect" reading — [González-Bailón et al. 2023, Science](https://doi.org/10.1126/science.ade7138)
- Like-minded sources make up the majority of what US Facebook users see, although political content is a small share — [Nyhan et al. 2023, Nature](https://doi.org/10.1038/s41586-023-06297-w)
- Facebook's algorithm was less likely to supply posts from counter-attitudinal outlets even when users subscribed to them (abstract) — [Levy 2021, AER](https://doi.org/10.1257/aer.20191777)
- Comparative analysis of over 100 million items: homophilic clusters dominate Facebook and Twitter, and Facebook news consumption is more segregated than Reddit's (abstract) — [Cinelli et al. 2021, PNAS](https://doi.org/10.1073/pnas.2023301118)
- Earlier platform-authored work found individual choices limited cross-cutting exposure more than ranking did (abstract; authors were Facebook staff) — [Bakshy et al. 2015, Science](https://doi.org/10.1126/science.aaa1160)

**Causal experiments on attitudes: conflicting results that depend on direction and intervention**
- Facebook and Instagram, 3 months in 2020: moving to a chronological feed cut time on platform, increased political and untrustworthy content, and did not significantly change polarisation or knowledge (abstract) — [Guess et al. 2023, Science](https://doi.org/10.1126/science.abp9364)
- Cutting like-minded exposure by about one-third (N = 23,377) had no measurable effect on eight preregistered attitudes (abstract) — [Nyhan et al. 2023](https://doi.org/10.1038/s41586-023-06297-w)
- X, 7 weeks in 2023: switching from chronological to algorithmic feed increased engagement and moved opinion in a conservative direction; switching the algorithm off had no comparable effect; neither direction changed affective polarisation. The proposed mechanism is persistent follows of conservative activist accounts, which would explain why "off" experiments such as Meta's can miss effects (abstract) — [Gauthier et al. 2026, Nature](https://doi.org/10.1038/s41586-026-10098-2)
- X, 10 days, 1,256 users: LLM re-ranking of antidemocratic and partisan-animosity posts shifted out-party feeling by more than 2 points on a 100-point scale in either direction (abstract) — [Piccardi et al. 2025, Science](https://doi.org/10.1126/science.adu5584)
- YouTube counterfactual bots: following only the recommender yields less partisan consumption than users' real behaviour, and the sidebar "forgets" partisan preference in about 30 videos (abstract; applies since the 2019 algorithm changes) — [Hosseinmardi et al. 2024, PNAS](https://doi.org/10.1073/pnas.2313377121)

### Inferences
- "Filter bubble" bundles at least three separable claims: personalised content differs (weak evidence in news audits), exposure is ideologically segregated (strong on some social platforms), and this changes attitudes (mixed). A report should keep them apart.
- Homogenisation and source concentration may be the larger measured problem for news aggregators, which turns the debate towards pluralism and provider fairness (section 4).
- Null results from turning an algorithm off do not show that algorithms have no effect, given the asymmetry in Gauthier et al.

### Gaps
- Almost no long-term causal evidence exists for publisher-owned news recommenders; the field experiments are on social platforms.
- I read abstracts rather than full texts for most papers. Dubois & Blank was read through repository and author summaries.
- I found no empirical filter-bubble study on Vietnamese news platforms.

## 2. Diversity: normative versus intra-list diversity, RADio, Recommenders with a Mission, Helberger's models, re-ranking

### Takeaway
Intra-list topical distance does not capture what democratic theory means by diversity. The DART and RADio metrics operationalise that gap, but the target depends on which democratic model an organisation adopts, and practitioners do not agree on one. Offline results are plentiful and field evidence on effects is scarce.

### Cited Findings
- Helberger offers a conceptual framework and a typology of "democratic recommenders" — [Helberger 2019, Digital Journalism](https://doi.org/10.1080/21670811.2019.1623700). RADio applies four models: liberal, participatory, deliberative and critical — [RADio full text](https://ar5iv.labs.arxiv.org/html/2209.13520)
- "Exposure diversity" as a design principle combines democratic theory, computer science and law — [Helberger, Karppinen & D'Acunto, online 2016](https://doi.org/10.1080/1369118X.2016.1271900)
- Systematic review (1999–2018): fields use incompatible vocabularies and measures, with little link between concept and measurement — [Loecherbach et al. 2020](https://doi.org/10.1080/21670811.2020.1764374)
- Recommenders with a Mission argues that click and short-term engagement evaluation misses users' longer-term interest in diverse and important information; it is the origin of the DART metrics (abstract) — [Vrijenhoek et al. 2021, CHIIR](https://doi.org/10.1145/3406522.3446019)
- RADio contrasts traditional diversity (distance between topics, categories or word models) with normative diversity, and uses rank-aware Jensen-Shannon divergence to account for attention decay and full distributions (abstract) — [Vrijenhoek et al. 2022, RecSys](https://doi.org/10.1145/3523227.3546780)
- The five RADio concepts: Calibration (recommendations against reading history), Fragmentation (between users), Activation (absolute sentiment against the pool; called Affect Intensity in earlier work), Representation (political actors against the pool), Alternative Voices (minority against majority voices, with "minority" proxied by having no Wikipedia page) — [RADio full text](https://ar5iv.labs.arxiv.org/html/2209.13520)
- RADio on MIND: random selection has the highest divergence on every metric but NDCG 0.29, and the authors stress higher divergence is not automatically better. LSTUR, NAML, NPA and NRMS score alike. Stated caveats: the metadata pipeline lacks ground truth, and MIND is mostly soft news while DART was designed for hard news — [RADio full text](https://ar5iv.labs.arxiv.org/html/2209.13520)
- Interviews at three Dutch public service organisations: diversity conceptualisations vary greatly and a standard one is unlikely, so teams should state what diversity means in each system (abstract) — [Vrijenhoek et al. 2024, FAccT](https://doi.org/10.1145/3630106.3658926)
- Review of 183 papers found 40 values in five groups, with most value-aware work being algorithmic (abstract) — [Bauer et al. 2024, TORS](https://doi.org/10.1145/3654805)
- The Dagstuhl manifesto says diversity differs across disciplines and recommends interdisciplinary work, a "safe harbor" for academic use of industry data, stronger public values, a governance framework and a joint lab — [Bernstein et al. 2021](https://drops.dagstuhl.de/entities/document/10.4230/DagMan.9.1.43); workshop report: [Dagstuhl Reports 9(11)](https://drops.dagstuhl.de/entities/document/10.4230/DagRep.9.11.117)

**Effects and methods**
- User study: diversity-optimised recommendations matched preference-optimised ones on utility and were related to higher tolerance for opposing views, especially among conservatives (abstract; custom app) — [Heitz et al. 2022](https://doi.org/10.1080/21670811.2021.2021804)
- Against simple cross-cutting exposure: Republicans paid to follow a liberal bot became substantially more conservative; Democrats' shift was not significant (abstract) — [Bail et al. 2018, PNAS](https://doi.org/10.1073/pnas.1804840115). Stray notes exposure diversity can worsen polarisation under some conditions and suggests pairing it with civility metrics (abstract) — [Stray 2022](https://doi.org/10.5210/fm.v27i5.12604). In contrast, a Facebook field experiment found counter-attitudinal news reduced negative attitudes toward the other party (abstract) — [Levy 2021](https://doi.org/10.1257/aer.20191777)
- D-RDW: a random-walk algorithm and re-ranker with editable target distributions over article properties, reported to do better on sentiment and party-mention diversity than neural models (abstract; offline) — [Li et al. 2025, RecSys](https://doi.org/10.1145/3705328.3748016)
- Media-frame re-ranking raises viewpoint diversity offline — [arXiv 2509.02266](https://arxiv.org/html/2509.02266v1)
- Dynamism steered by re-ranking without an accuracy loss in a live study (abstract) — [Beyond Optimizing for Clicks](https://arxiv.org/abs/2004.09980)
- Informfully Recommenders provides a Cornac-based framework with re-rankers and diversity metrics, evaluated offline; its authors note that empirical normative research remains rare — [arXiv 2508.13019](https://www.arxiv.org/pdf/2508.13019)

### Inferences
- RADio metrics are distances to a chosen target, not scores to maximise. Any use needs a stated democratic model and target distribution first.
- Alternative Voices depends on Wikipedia as a proxy, which would need rethinking for Vietnamese-language content.

### Gaps
- I did not verify the full mapping of liberal and deliberative models to metrics, because that table was unreadable in the extracted text.
- MMR, xQuAD and DPP are widely cited re-rankers, but I did not verify news-specific evaluations of them, so they are not claimed as findings here.
- I found no 2024–2025 field experiment on political-viewpoint nudges in news recommenders. A UK field study from late 2023 is referenced in the Informfully material; I did not read its results.

## 3. Misinformation, low-credibility sources, clickbait, polarisation, and sentiment bias

### Takeaway
Average exposure to outright false news is low and concentrated in a motivated fringe, so popular claims are overstated. The sharper problems are harm in the tails, misleading-but-true content, and the fact that optimising clicks rewards negative and hostile material. Generative AI is a new pressure, with evidence so far from simulations and trade reporting.

### Cited Findings

**Misinformation prevalence: smaller and more concentrated than commonly claimed**
- Three misperceptions are identified: high average exposure, algorithms as largely responsible, and social media as a primary cause of problems such as polarisation. Exposure is low and concentrated among a motivated fringe; accountability should focus on the tails; data outside the US and Western Europe is scant and harms may be more severe (abstract) — [Budak et al. 2024, Nature](https://doi.org/10.1038/s41586-024-07417-w)
- On Twitter in 2016, 1% of individuals accounted for 80% of fake-news-source exposures, and 0.1% for nearly 80% of shares (abstract) — [Grinberg et al. 2019, Science](https://doi.org/10.1126/science.aau2706)
- Untrustworthy sites were a small share of average diets, consumed mostly by those with strong pro-attitudinal preferences (abstract) — [Guess, Nyhan & Reifler 2020](https://doi.org/10.1038/s41562-020-0833-x)
- Six misconceptions, including that falsehoods always spread faster and that engagement implies belief (abstract) — [Altay et al. 2023](https://doi.org/10.1177/20563051221150412)
- Flagged misinformation had an estimated impact on vaccination intent 46 times smaller than unflagged vaccine-sceptical content, because flagged content had limited reach; accurate but misleading stories about rare deaths were among the most viewed (abstract) — [Allen, Watts & Rand 2024, Science](https://doi.org/10.1126/science.adk3451)

**Ranking and engagement effects**
- Twitter's engagement ranking amplifies emotionally charged, out-group-hostile content, and users do not prefer the political tweets it selects. Ranking on stated preference reduces such content but may reinforce pro-attitudinal content (abstract) — [Milli et al. 2025, PNAS Nexus](https://doi.org/10.1093/pnasnexus/pgaf062)
- Platform-run experiment with almost 2 million accounts in the control group: the mainstream right was amplified more than the left in six of seven countries and right-leaning US news sources were favoured, but there was no evidence that far-left or far-right groups were amplified over moderates, contrary to public belief (abstract) — [Huszár et al. 2022, PNAS](https://doi.org/10.1073/pnas.2025334119)
- Kleinberg, Mullainathan and Raghavan formalise why revealed preference misleads when users have inconsistent preferences (abstract) — [Management Science 2023](https://doi.org/10.1287/mnsc.2022.03683)

**Clickbait and negativity**
- Upworthy tests (about 105,000 headline variants, 370 million impressions): each additional negative word in an average-length headline increased CTR by 2.3%, while positive words decreased it (abstract; Upworthy is a specific viral-content context) — [Robertson et al. 2023, Nature Human Behaviour](https://doi.org/10.1038/s41562-023-01538-4)
- CTR models trained on clicks "cheated" by titles create a Matthew effect for attractive low-quality items; the proposed fix is counterfactual recommendation (abstract; general recommendation) — [Wang et al. 2021, SIGIR](https://doi.org/10.1145/3404835.3462962)
- Provider-side vulnerability: in the LANCE rewriting attack, negative and neutral rewrites outperformed positive ones in raising rank — [Zhao et al. 2025](https://staff.fnwi.uva.nl/m.derijke/wp-content/papercite-data/pdf/zhao-2025-lance.pdf)

**Sentiment methods, and a replication warning**
- SentiRec adds a sentiment-aware encoder and a regulariser penalising sentiment similarity to browsing history, and reports better sentiment diversity without accuracy loss — [Wu et al. 2020, AACL](https://aclanthology.org/2020.aacl-main.6)
- A reproduction on MIND found no improvement in effectiveness or sentiment diversity when using a pre-trained sentiment analyser, and poor generalisation to other data — [Sertkan et al. 2022](https://ceur-ws.org/Vol-3228/paper3.pdf)

**Misinformation and polarisation mitigations (named)**
- Audience political diversity as a quality signal: added to collaborative filtering, it raises the trustworthiness of suggested sites, especially for heavy misinformation consumers, while staying relevant (abstract) — [Bhadani et al. 2022](https://doi.org/10.1038/s41562-021-01276-5)
- Crowdsourced source trust: laypeople are on average good at separating lower- and higher-quality sources (abstract) — [Pennycook & Rand 2019, PNAS](https://doi.org/10.1073/pnas.1806781116)
- Rec4Mit recommends corrective true news to users who read fake news on an event (offline, authors' claims) — [Macquarie University summary](https://lighthouse.mq.edu.au/article/april-2022/New-system-uses-AI-to-beat-fake-news)
- Trust Nudging uses news relationship graphs and history to raise quality gradually (simulation) — [Horne & Gruppi, arXiv 1911.05825](https://arxiv.org/pdf/1911.05825)
- Bridging-based ranking is proposed to increase mutual understanding across divides (working paper) — [Ovadya & Thorburn 2023](https://doi.org/10.48550/arxiv.2301.09976)
- Depolarisation can act at moderation, ranking or interface level (abstract) — [Stray 2022](https://doi.org/10.5210/fm.v27i5.12604)

**Generative AI pressures, 2025–2026**
- Simulation with about 56,000 generated items: "truth decay", in which real news loses ranking advantage against LLM-generated fake news in neural recommenders (abstract; simulation) — [Hu et al., arXiv 2504.20013](https://arxiv.org/abs/2504.20013)
- Press Gazette reported fake, likely AI-written stories ranking near the top of UK Google Discover, one reaching about 2.95 million people; Google promised a "fix" and says its systems stop most spam — [Press Gazette](https://pressgazette.co.uk/platforms/google-promises-discover-fix-as-more-fake-ai-stories-top-rankings/)
- EBU/BBC study of 22 public media organisations in 18 countries: 45% of AI assistant news answers had at least one significant issue and 31% had serious sourcing problems — [EBU](https://www.ebu.ch/news/2025/10/ai-s-systemic-distortion-of-news-is-consistent-across-languages-and-territories-international-study-by-public-service-broadcaste)

### Inferences
- A veracity filter addresses only part of the problem; Allen et al. suggest that misleading framing of true stories can matter more.
- Sentiment diversity results should be treated as provisional until reproduced, given the SentiRec replication failure.
- Since negative words raise CTR, a recommender trained on clicks has a plausible path to amplifying negativity. No study I found measured this inside a deployed news recommender.

### Gaps
- I found no production measurement of negativity amplification in a news recommender. A paper arguing this — [Humanities & Social Sciences Communications 2022](https://www.nature.com/articles/s41599-022-01473-1) — was reported as conceptual in search results and I did not read it.
- Budak et al. notes that evidence outside the US and Western Europe is scant; I found none for Vietnam.
- Reuters Institute news-avoidance figures for 2025–2026 were not retrieved.

## 4. Fairness: provider, publisher, political and minority exposure, local news, gender

### Takeaway
Source concentration and national-over-local dominance are measured in audits. Fairness methods for news mostly address two narrower problems: provider bias in click data and leakage of users' sensitive attributes. Evidence on gender bias specific to news recommendation is thin.

### Cited Findings
- Google News, 12.29 million results across US counties: national outlets dominated except for locally specific topics, and local supply and demographics did not predict local outlet presence — [Fischer, Jaidka & Lelkes 2020](https://ideas.repec.org/a/nat/nathum/v4y2020i12d10.1038_s41562-020-00954-0.html). The top pick was national almost 74% of the time according to an op-ed by the authors — [HeraldNet reprint](https://www.heraldnet.com/?p=719114). The finding was disputed and the authors replied — [Reply in Nature Human Behaviour, PubMed](https://www.pubmed.gov/35953595/)
- Concentration: five outlets took 49% of Google News recommendations — [Nechushtai & Lewis 2019](https://doi.org/10.1016/j.chb.2018.07.043). Google News over-represented certain outlets — [Haim et al. 2018](https://doi.org/10.1080/21670811.2017.1338145)
- X's algorithm demoted traditional media posts and promoted conservative content (abstract) — [Gauthier et al. 2026](https://doi.org/10.1038/s41586-026-10098-2)
- Provider fairness: ProFairRec learns provider-fair representations from biased data, motivated by harm to minority providers (abstract) — [ProFairRec, SIGIR 2022](https://arxiv.org/abs/2204.04724)
- News providers exist at both journalist and venue level, so the fairness unit must be defined — [Ekstrand et al., Fairness in Information Access Systems](https://arxiv.org/pdf/2105.05779)
- Re-ranking to reach target exposure for minority provider groups (general recommendation, not news) — [Regulating Group Exposure for Item Providers, SIGIR 2022](https://arxiv.org/abs/2204.11243)
- User-side fairness: FairRec uses decomposed adversarial learning and orthogonality regularisation to separate bias-aware from bias-free user embeddings, motivated by patterns such as sports news always shown to male users (abstract) — [Wu et al. 2020/2021](https://doi.org/10.48550/arxiv.2006.16742)
- Alternative Voices and Representation in RADio are direct measures of minority and political exposure, with the proxy limitation noted above — [RADio full text](https://ar5iv.labs.arxiv.org/html/2209.13520)
- Upstream supply bias: in COVID coverage men were quoted three times more than women, with a larger gap in conservative media — [ISI record](https://www.isi.edu/results/publications/16452/gender-and-prestige-bias-in-coronavirus-news-reporting)
- A 2026 YouTube study frames gendered differences as structural in how political exposure is conditioned (preprint; video platform) — [arXiv 2604.27479](https://arxiv.org/pdf/2604.27479)

### Inferences
- Fairness has several targets: publishers, journalists, depicted people and readers. Methods from one do not transfer to another.
- Calibrating by gender can entrench stereotypes, while ignoring it can miss real interests. FairRec's approach assumes that the attribute-linked component should be removed, a normative choice.

### Gaps
- I found no large audit directly measuring whether news recommenders serve different sources or topics by reader gender.
- I found no audit of local-news exposure outside the US, and none for Vietnam.

## 5. Editorial values and public-service media: how editors and algorithms interact

### Takeaway
News organisations rarely hand the front page to an algorithm. The pattern is hybrid control with editors setting pools, pins, exposure minimums and rules, while the translation of values into metrics remains immature and click-through rate still persists in live systems.

### Cited Findings

**NYT**
- Editors curate or set rules for story pools; pinning overrides the bandit for all readers; exposure boosting and exposure minimums are softer controls. Nearly half of the home page is programmed with algorithmic assistance, and higher minimums can reduce overall engagement — [Nieman Lab 2024](https://www.niemanlab.org/2024/10/how-the-new-york-times-incorporates-editorial-judgment-in-algorithms-to-curate-its-home-page/)

**BBC and public service media**
- BBC staff treat recommendations as editorial decisions at scale. Practices include business rules (filters and weights), cross-functional decision logs, an editor scoring tool, stress-test lists for political, legal or distressing content, acceptance thresholds before launch, and inverse propensity scoring for popularity bias. Live systems still rely on click-through rate, which the authors call naive — [Piscopo et al. 2024, Knight Institute](https://knightcolumbia.org/content/recommenders-with-values-developing-recommendation-engines-in-a-public-service-organization)
- Rather than maximising engagement, public service media want to broaden reach to more diverse audiences, and they face competitive pressure to adopt recommenders. The report recommends more transparency, user control and participation — [Ada Lovelace Institute 2022](https://www.adalovelaceinstitute.org/wp-content/uploads/2022/11/Ada-Lovelace-Institute-Inform-Educate-Entertain...and-Recommend-Nov-2022.pdf)
- ZDF translates its public service remit into public value metrics alongside clicks and viewing minutes, and notes values cannot be measured directly (abstract; ZDFmediathek video rather than news) — [Grün & Neufeld 2022, RecSys](https://doi.org/10.1145/3523227.3547380)
- RTBF defined public service values before building its news recommender, but limits hindered full realisation — [SAGE 2024](https://journals.sagepub.com/doi/10.1177/27523543241290976)

**Schibsted, DPG and other European publishers**
- Interviews with all 19 Scandinavian national newspapers: most use recommenders in some form, but use is limited by concerns over the shared news sphere and reluctance to transfer editorial control (abstract) — [Møller 2022](https://doi.org/10.1080/1461670x.2022.2034522)
- Sixteen interviews at European quality media: the focus is less on short-term engagement and more on other goals, with conflicting objectives (abstract; truncated in my retrieval) — [Bodó 2019](https://doi.org/10.1080/21670811.2019.1624185)
- Fifteen interviews across nine organisations (including DPG Media and Schibsted): personalisation is not always desirable, because of tracking, editorial control and resources; explainability is rarely prioritised; some use internal dashboards for newsrooms (abstract; 2026 preprint) — [arXiv 2609.21547](https://arxiv.org/abs/2609.21547)
- Aftenposten's INMA 2025 entry describes 3 editor teasers and 97 personalised ones on the front page, with a 23.5% CTR gain for the algorithmic part (publisher's own figures) — [INMA slides](https://s3.amazonaws.com/inma-awards-uploads/B6A4BB22C98C4457C9038ED974B3D031.pdf)
- As of 2021 DPG Media, Mediahuis and VRT were not personalising large sections of their news — [Hendrickx, Smets & Ballon 2021](https://www.mdpi.com/2673-5172/2/3/31)

**Editor versus algorithm performance, and audience attitudes**
- In a field experiment, algorithms beat human curation on clicks on average, while the editor did relatively better with little personal data and greater preference variation; a combination was best (abstract) — [Peukert, Sen & Claussen 2023](https://doi.org/10.1287/mnsc.2023.4954)
- 26-country survey (N = 53,314): audiences collectively rate history-based algorithmic selection above editorial curation (abstract) — [Thurman et al. 2019](https://doi.org/10.1080/21670811.2018.1493936)
- Reuters Institute 2023: users still slightly preferred algorithmic selection over editors (27% for editors), and approval of both rose with trust in news — [Digital News Report 2023](https://reutersinstitute.politics.ox.ac.uk/digital-news-report/2023/attitudes-towards-algorithms-impact-news)
- Five-country survey (n = 5,079): higher perceived recommender use by an outlet is associated with lower trust in it, moderated by perceived benefits and concerns (abstract) — [Blassnig et al. 2024](https://doi.org/10.1080/1461670x.2024.2364628)

### Inferences
- The audience preference for algorithms and the negative link between perceived recommender use and trust are not contradictory: one concerns general selection, the other a specific outlet. Both should be reported together.
- Controls such as exposure minimums have a measurable cost in engagement, so editorial values are a real trade-off rather than a free add-on.

### Gaps
- NPR: I found only an opinion piece by NPR One's managing editor, [Nieman Lab](https://niemanlab.org/2017/12/we-get-serious-about-algorithms), not a study.
- Globo and G1: I found no study of how editors and algorithms share control. The closest is a Globo-authored abstract on multi-domain recommenders, which notes each portal has its own stakeholders and reaches 100 million daily unique users across Globo's portals — [Lucas et al., CEUR Vol-3228](https://ceur-ws.org/Vol-3228/abstract2.pdf).
- Schibsted's VG has a paper on recommendations supporting editorial curation, which I located but did not read for findings — [Klimashevskaia et al., CEUR Vol-3929](https://ceur-ws.org/Vol-3929/short1.pdf).
- ZDF evidence concerns video-on-demand, not news.

## 6. Transparency, explainability, user control, autonomy

### Takeaway
Users say they want transparency and control, but explanations have uneven effects, often improving understanding without improving trust, and controls can be ineffective. Source- and benefit-oriented explanations look more useful than technical ones, on limited evidence.

### Cited Findings
- Five-nation survey (N = 5,079): desire for transparency and control depends on individual characteristics such as concerns and algorithmic awareness, and differs across countries (abstract) — [Mitova et al. 2023](https://doi.org/10.1177/14648849231222099)
- DER SPIEGEL study: source-transparency and user-benefit explanations raised satisfaction, while technical explanations about data or model had no measurable effect, per search summary; full results not read — [DOI 10.1145/3774935.3806163](https://doi.org/10.1145/3774935.3806163)
- Five-country work: explanations improved objective understanding but not consistently perceived understanding, trust or attitudes, per search summary — [ResearchGate record](https://www.researchgate.net/publication/381971787_User_Perceptions_of_News_Recommender_Systems_and_Trust_in_Media_Outlets_A_Five-Country_Study)
- Commentary: explanation and interface interventions can shift intentions and behaviour, but live evaluation is lacking and most studies are short-term prototypes (abstract) — [Tintarev, Knijnenburg & Willemsen 2024](https://doi.org/10.1002/aaai.12171)
- Mozilla (over 20,000 participants, YouTube): controls prevent less than half of unwanted recommendations, with the best control at about 43% per a reproduction of Mozilla's summary; 39.3% of those surveyed felt controls had no effect — [Mozilla](https://www.mozillafoundation.org/en/research/library/user-controls/); [Slashdot excerpt](https://news.slashdot.org/story/22/09/21/2115208/mozilla-youtubes-dislike-button-largely-fails-to-stop-unwanted-recommendations?sdsrc=next)
- Inconsistent preferences mean behaviour may not reflect what users want, which is a core autonomy issue (abstract) — [Kleinberg et al. 2023](https://doi.org/10.1287/mnsc.2022.03683)
- Ranking on stated preferences is one autonomy-respecting alternative, with the risk of more pro-attitudinal content (abstract) — [Milli et al. 2025](https://doi.org/10.1093/pnasnexus/pgaf062)
- Piccardi et al. offers a platform-independent reranking method, which points to middleware-style user control (abstract) — [Piccardi et al. 2025](https://doi.org/10.1126/science.adu5584)
- Engineers rarely prioritise explainability and recommend starting with internal dashboards (abstract) — [arXiv 2609.21547](https://arxiv.org/abs/2609.21547)

### Inferences
- Disclosure alone is a weak mitigation. The DSA's Article 27 logic (main parameters plus controls) would need evaluation of whether the controls actually change outcomes.
- Diversity nudging conflicts with autonomy if undisclosed, which argues for openly stated goals.

### Gaps
- I could not verify the SPIEGEL and five-country explanation results beyond search summaries.
- Harambam et al. (2019, user control in news recommenders) and Mattis et al. (nudging towards diversity) could not be retrieved, so nothing is claimed from them.

## 7. Privacy: reading history as sensitive data, federated learning, differential privacy, anonymity limits

### Takeaway
Reading history can reveal protected characteristics and is hard to anonymise. Federated news recommendation is a mature research line, but it is not automatically private: it needs secure aggregation or DP, DP costs accuracy, and FL opens new attack surfaces.

### Cited Findings
- GDPR Article 9 covers data "revealing" political opinions, religious beliefs, health and sex life — [GDPR Art. 9 (mirror)](https://gdpr-info.eu/art-9-gdpr/)
- In C-252/21 Meta v Bundeskartellamt, visits to websites or apps with embedded buttons can involve Article 9 data, and a mere visit does not make such data "manifestly public" — [FRA case record](https://fra.europa.eu/en/node/44533); [DLA Piper analysis](https://dlapiper.com/insights/publications/2023/07/cjeus-landmark-decision-in-meta-vs-bundeskartellamt)
- Su, Shukla, Goel and Narayanan linked de-identified browsing histories to social media accounts using public data, correctly identifying more than 70% of nearly 400 volunteers; the sample was not representative — [Princeton summary](https://www.princeton.edu/index%2Ephp/news/2017/01/23/your-anonymized-web-browsing-history-may-not-be-anonymous); [paper](https://www.cs.princeton.edu/~arvindn/publications/browsing-history-deanonymization.pdf)
- Tracking concerns limit personalisation adoption at news organisations (abstract) — [arXiv 2609.21547](https://arxiv.org/abs/2609.21547)

**Named privacy methods**
- FedRec keeps behaviour on-device and aggregates local gradients (abstract) — [Qi et al. 2020](https://arxiv.org/abs/2003.09592)
- Efficient-FedRec splits a large server news model from a lightweight shared user model to reduce client cost, and uses secure aggregation (abstract and search summary) — [Yi et al. 2021, EMNLP](https://aclanthology.org/2021.emnlp-main.223)
- Uni-FedRec covers both recall and ranking with data held locally (abstract) and applies local DP per secondary summaries — [Qi et al. 2021, arXiv](https://arxiv.org/abs/2109.05236)
- PrivateRec: naive DP gives a poor trade-off because gradients and hidden representations are high-dimensional, so it decomposes user embeddings over public basis vectors and adds random behaviour padding (abstract). Reported AUC at ε = 10 was 61.05 versus 54.84 for DP-FedRec (authors' numbers, via search summary) — [arXiv 2204.08146](https://arxiv.org/abs/2204.08146)

### Inferences
- A news recommender that processes politically or health-revealing reading histories should assume Article 9 applies unless it can show otherwise. This is my reading of the case law's direction, not a ruling about news recommenders.
- Federated learning moves the problem rather than ending it, since UA-FedRec (section 9) shows federated training creates attack paths.

### Gaps
- I could not retrieve C-184/20 (OT): gdprhub refused automated access and search results did not state the holding. Its commonly described effect on indirectly revealing data is therefore unverified.
- I found no reconstruction attack targeting federated news recommenders specifically.
- I did not find a study measuring political inference from news reading histories.

## 8. Regulation: EU and Vietnam

### Takeaway
The EU regime is layered: GDPR for data, DSA Articles 27 and 38 for transparency and non-profiling options, with stronger duties for very large platforms, and EMFA for media privilege. A publisher's own recommender is usually outside the VLOP tier. Vietnam moved in 2026 to a statute-based regime whose Decree 356 lists behaviour-tracking data as sensitive and requires explanation of algorithms and opt-out, which is unusually direct for news recommenders.

### Cited Findings

**EU: GDPR**
- Art. 22 gives a right not to be subject to solely automated decisions with legal or similarly significant effects — [GDPR Art. 22 (mirror)](https://gdpr-info.eu/art-22-gdpr/)
- Art. 21 gives a right to object to profiling based on Art. 6(1)(e) or (f), and an absolute right for direct marketing — [GDPR Art. 21 (mirror)](https://gdpr-info.eu/art-21-gdpr/)
- Art. 85 requires Member States to reconcile data protection with journalism via exemptions and derogations — [GDPR Art. 85 (mirror)](https://gdpr-info.eu/art-85-gdpr/)

**EU: Digital Services Act (Regulation 2022/2065)**
- Art. 27 applies to online platforms using recommenders: main parameters in plain terms in the T&Cs, why content is suggested, the most significant criteria and reasons for their weight, and where options exist, an easily accessible function to select and modify the option — [DSA Art. 27 (mirror)](https://www.eu-digital-services-act.com/Digital_Services_Act_Article_27.html)
- Art. 38 requires VLOPs and VLOSEs to offer at least one option for each recommender not based on profiling under GDPR Art. 4(4) — [DSA Art. 38 (mirror)](https://www.eu-digital-services-act.com/Digital_Services_Act_Article_38.html)
- Art. 34 requires assessment of systemic risks, including effects on freedom and pluralism of media, civic discourse and electoral processes, and must consider recommender design — [DSA Art. 34 (mirror)](https://www.eu-digital-services-act.com/Digital_Services_Act_Article_34.html)
- Art. 35(1)(d) lists "testing and adapting" recommender systems as mitigation — [DSA Art. 35 (mirror)](https://www.eu-digital-services-act.com/Digital_Services_Act_Article_35.html)

**DSA enforcement to date**
- First non-compliance decision: X was fined €120 million on 5 December 2025 for blue-check design, ad repository and researcher access, not its recommender — [European Commission](https://digital-strategy.ec.europa.eu/en/news/commission-fines-x-eu120-million-under-digital-services-act). X is contesting it, per a Commission briefing in September 2026 — [EC audiovisual](https://audiovisual.ec.europa.eu/en/media/video/I-295060)
- TikTok preliminary findings, 6 February 2026: the Commission named the "highly personalised recommender system" among addictive features and suggested adapting it. These are preliminary and do not prejudge the outcome — [European Commission](https://digital-strategy.ec.europa.eu/en/news/commission-preliminarily-finds-tiktoks-addictive-design-breach-digital-services-act)

**EU: European Media Freedom Act (Regulation 2024/1083)**
- Art. 3 gives recipients a right to a plurality of editorially independent media content — [EMFA Art. 3 (mirror)](https://streamlex.eu/articles/emfa-en-art-3/)
- Art. 18: VLOPs must provide a media self-declaration function, and before suspending or restricting visibility of declared media must give a statement of reasons and an opportunity to reply — [EMFA Art. 18 (mirror)](https://streamlex.eu/articles/emfa-en-art-18/)
- Art. 20 gives users a right to easily change device and interface configuration, including defaults, to customise their media offering. It does not mention recommender systems — [EMFA Art. 20 (mirror)](https://streamlex.eu/articles/emfa-en-art-20/). ARTICLE 19 had criticised the draft for leaving recommenders untouched — [ARTICLE 19](https://article19.org/resources/eu-media-freedom-act-deal-with-journalism-on-social-media/)
- Applies from 8 August 2025, with Art. 3 from 8 November 2024 and Art. 20 from 8 May 2027 — [EMFA Art. 29 (mirror)](https://streamlex.eu/articles/emfa-en-art-29/)

**Vietnam: data protection**
- Law 91/2025/QH15 entered into force on 1 January 2026 and replaced Decree 13/2023's role as the de facto regime — [FPF Issue Brief, January 2026](https://fpf.org/wp-content/uploads/2026/01/January-2026-FPF-Issue-Brief-Making-Sense-of-Vietnams-Latest-Data-Protection-and-Governance-Regime-1.pdf). Decree 356/2025/ND-CP Article 42 sets entry into force on 1 January 2026 and ends Decree 13/2023 — [Decree 356, English translation](https://www.qtsc.com.vn/uploads/files/2026/02/02/356_2025_ND-CP_689146.pdf)
- Decree 356 Article 4 lists as sensitive: opinions on politics, religion and belief, health status, private life, and "data monitoring behavior and activities related to the use of telecommunications services, social networks, online communication services, and other services in cyberspace" — [Decree 356](https://www.qtsc.com.vn/uploads/files/2026/02/02/356_2025_ND-CP_689146.pdf)
- FPF: Vietnam's list goes beyond GDPR Art. 9 by covering financial, location, telecoms and cyberspace activity data — [FPF](https://fpf.org/wp-content/uploads/2026/01/January-2026-FPF-Issue-Brief-Making-Sense-of-Vietnams-Latest-Data-Protection-and-Governance-Regime-1.pdf)
- Decree 356 Art. 10(3): controllers must notify subjects of automated processing, explain the operating principles of the algorithms and their impacts, and provide opt-out options. Art. 10(2) applies protection measures to AI inference results that can identify or help identify an individual. Art. 10(6) gives a right to modify, anonymise and delete "identification profiles", including where platforms store behavioural history; the article covers both AI and the metaverse, and it is unclear whether this clause reaches ordinary recommender profiles — [Decree 356](https://www.qtsc.com.vn/uploads/files/2026/02/02/356_2025_ND-CP_689146.pdf)
- Art. 9 defines big-data processing to include continuous large-scale processing capable of analysing behaviour or classifying users — [Decree 356](https://www.qtsc.com.vn/uploads/files/2026/02/02/356_2025_ND-CP_689146.pdf)
- PDPL Art. 28 (advertising): consent is needed to collect data by monitoring website or app use for targeted advertising. Art. 29 (social networks and online communication): opt-out for cookies and tracking, with monitoring only by consent. Art. 30: emerging technologies only where necessary — [FPF](https://fpf.org/wp-content/uploads/2026/01/January-2026-FPF-Issue-Brief-Making-Sense-of-Vietnams-Latest-Data-Protection-and-Governance-Regime-1.pdf)
- Fines: up to VND 3 billion for most violations and up to 5% of prior-year turnover for cross-border violations — [FPF](https://fpf.org/wp-content/uploads/2026/01/January-2026-FPF-Issue-Brief-Making-Sense-of-Vietnams-Latest-Data-Protection-and-Governance-Regime-1.pdf)
- Decree 356 introduces licensing for "personal data processing services", which FPF describes as broadly defined. The service list includes predicting user behaviour and optimising services — [FPF](https://fpf.org/wp-content/uploads/2026/01/January-2026-FPF-Issue-Brief-Making-Sense-of-Vietnams-Latest-Data-Protection-and-Governance-Regime-1.pdf); [Decree 356](https://www.qtsc.com.vn/uploads/files/2026/02/02/356_2025_ND-CP_689146.pdf)
- Small enterprises and start-ups may opt out of some duties for 5 years, not covering firms processing sensitive data — [EY Legal Alert](https://www.ey.com/en_vn/technical/tax/tax-and-law-updates/legal-alert-march-2026-decree-no-356-2025-nd-cp-providing-detailed-guidance-for-implementation-of-personal-data-protection-law)

**Vietnam: cybersecurity, press, internet, AI**
- Cybersecurity Law 116/2025/QH15, effective 1 July 2026, repeals the 2015 and 2018 laws. In-scope providers must remove illegal content, verify accounts, identify IP addresses, and store relevant data in Vietnam, with details left to decrees — [Allen & Gledhill](https://www.allenandgledhill.com/vn/publication/articles/32083/s-new-cybersecurity-law-to-come-into-effect-1-july-2026)
- Press Law 2025 took effect on 1 July 2026, with guidance in Decree 237/2026/ND-CP — [LuatVietnam](https://luatvietnam.vn/tin-van-ban-moi/chinh-thuc-hinh-thanh-nen-tang-so-bao-chi-quoc-gia-tu-01-7-2026-186-109861-article.html). The law number is given as 126/2025/QH15 by a search summary only.
- Decree 237 Art. 11 (national digital press platform): arranging and displaying press information must rest on defined criteria that can be checked, monitored and explained, and data must not be used to steer display contrary to press law. Art. 10 bars discrimination among press agencies and abuse of the platform operator's position. The ministry is to set transparency criteria. Scope is the national platform, not all recommenders (non-official legal database) — [Art. 10](https://hethongphapluat.com/nghi-dinh-237-2026-nd-cp-huong-dan-luat-bao-chi/dieu-10); [Art. 11](https://hethongphapluat.com/nghi-dinh-237-2026-nd-cp-huong-dan-luat-bao-chi/dieu-11)
- AI-assisted press content must be verified, with the press agency responsible, and labelling is mentioned but not fully specified — [Thanh Niên](https://thanhnien.vn/luat-bao-chi-moi-nhan-dien-rui-ro-tu-nen-tang-so-den-su-dung-ai-185260909133849156.htm)
- Decree 147/2024, effective 25 December 2024: covers internet services and social networks. Offshore providers are regulated at 100,000 monthly Vietnamese visits over six months or with leased local storage — [Tilleke & Gibbins](https://www.tilleke.com/insights/vietnam-issues-new-decree-governing-internet-services-and-online-information/)
- General information sites may syndicate by agreement, with author, source, publication time and link, and syndicated content not earlier than one hour after original publication (per legal press; not checked against the decree) — [Lsvn](https://lsvn.vn/trang-thong-tin-dien-tu-tong-hop-duoc-phep-lien-ket-de-san-xuat-noi-dung-a150303.html). Social network channel owners face a 24-hour removal duty on request — [VietNamNet](https://vietnamnet.vn/nguoi-dung-mang-xa-hoi-phai-khoa-go-bo-thong-tin-vi-pham-khi-co-yeu-cau-2346475.html)
- AI Law 134/2025/QH15 took effect 1 March 2026 with high, medium and low risk tiers, and transparency duties for systems interacting with humans or generating content — [Allen & Gledhill](https://www.allenandgledhill.com/sg/publication/articles/32667/s-new-law-on-artificial-intelligence-risk-based-regulatory-framework-in-force-1-march-2026)

### Inferences
- Art. 22 GDPR probably rarely applies to ordinary news ranking, since a suggestion seldom has a legal or similarly significant effect. I found no authority on this, so it should be presented as analysis.
- A Vietnamese news service tracking reading behaviour plausibly processes sensitive data under Decree 356's cyberspace-activity category, and Art. 10(3) appears to reach automated recommenders. This is my reading of a translation, not a legal opinion.
- A student or demo project using the public MIND dataset differs from a production service; none of the sources address research exemptions in that context.

### Gaps
- Official EUR-Lex text could not be fetched; mirrors were used.
- I found no official-gazette text of Law 91/2025 in full. Articles 28–30 rely on FPF's summary.
- It is unconfirmed whether recommenders are high-risk under Vietnam's AI Law or Decree 142/2026; sources did not address this.
- A reported sanctions decree (330/2026/ND-CP) could not be independently confirmed, so current penalty amounts should be checked.
- I did not confirm Press Law provisions on commercial aggregators' algorithms. Decree 147's aggregator rules were checked only through press summaries, and a 2026 amendment draft was mentioned in search results.
- AI Act treatment of news recommenders was not researched.

## 9. Security: manipulation, click fraud, adversarial and shilling attacks

### Takeaway
There is direct evidence of bot-driven engagement manipulation on a news portal, and LLMs now enable provider-side rewriting attacks. Defences specific to news recommenders are immature, and most results are from simulated attacks.

### Cited Findings
- A documented bot-assisted fake engagement operation on a high-traffic news portal disproportionately increased public attention to political news, political keywords and the manipulator's preferred sentiment (no effect sizes on the abstract page) — [Lee et al. 2024, MIS Quarterly](https://aisel.aisnet.org/misq/vol48/iss3/1/)
- LANCE is a two-stage LLM framework that rewrites articles to gain rank while staying close to the original, and transfers to unseen recommenders — [Zhao et al. 2025](https://staff.fnwi.uva.nl/m.derijke/wp-content/papercite-data/pdf/zhao-2025-lance.pdf)
- Small text edits can attack LLM-based recommendation without touching model training; a rewriting defence helps only partly (not news-specific) — [arXiv 2402.14836](https://arxiv.org/html/2402.14836v1)
- UA-FedRec degrades federated news recommendation with a small share of malicious clients, using news-similarity and user-model perturbation (abstract) — [Yi et al. 2023, KDD](https://doi.org/10.1145/3580305.3599923)
- Pollution attacks inject information into users' profiles, shown on YouTube, Amazon and Google (abstract; general personalisation, not news) — [Xing et al. 2013, OpenAlex record](https://api.openalex.org/works?search=Take%20this%20personally%20pollution%20attacks%20on%20personalized%20services)
- Survey of poisoning attacks and countermeasures, noting attacks and defences are not yet systematically linked (abstract) — [Nguyen et al. 2024, ACM CSUR](https://doi.org/10.1145/3677328)
- HUMAN Security's "Pushpaganda" used AI content in Discover to drive notification scams, with 240 million bid requests in a peak week (vendor claim, via secondary reporting) — [PYMNTS](https://www.pymnts.com/fraud-attack/2026/ai-fake-news-found-its-perfect-home-in-google-discover/)
- Lapsed domains may be reused to launch spam into Discover (one consultant's view) — [Press Gazette](https://pressgazette.co.uk/platforms/google-promises-discover-fix-as-more-fake-ai-stories-top-rankings/)
- NewsGuard reported the Pravda network's "LLM grooming", with 10 chatbots repeating its claims about a third of the time. This concerns chatbots, not recommenders — [Axios](https://www.axios.com/2025/03/06/exclusive-russian-disinfo-floods-ai-chatbots-study-finds)
- Click-fraud detection is surveyed in the advertising context — [Computers 2021, via Crossref](https://api.crossref.org/works/10.3390%2FCOMPUTERS10120164)

### Inferences
- Popularity and CTR features are direct manipulation targets for news recommenders because freshness leaves little time for detection.
- Content-based neural recommenders may be more exposed to rewriting attacks than ID-based ones, since text is the attack surface. No study I read compares them directly.

### Gaps
- I found no news-recommender-specific click-fraud defence and no field measurement of click fraud's effect on a news recommender's model.
- Most attack results are offline or simulated.
