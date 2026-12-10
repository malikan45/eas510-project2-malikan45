This is copied and pasted from the doc onto an md file.
## Abstract
I tested whether a movie&#39;s genre can be predicted from its plot
description alone, and whether a model trained on one website&#39;s
descriptions still works on another&#39;s. The data came from two IMDb
datasets and one Rotten Tomatoes (RT) dataset. After cleaning I kept
133,595 movies that matched exactly one of six genres: action, comedy,
drama, horror, romance or sci-fi. I turned the text into TF-IDF features
and compared a majority-class model and an untuned Naive Bayes baseline
against tuned Naive Bayes, Logistic Regression and Random Forest.
Settings were chosen on a validation split, and the test split was scored
once. Splits were grouped by movie so the same film never appeared in two
of them. The main metric was macro-F1, with paired bootstrap confidence
intervals. Tuned Logistic Regression was picked on validation every time.
It reached 0.582 on IMDb (baseline 0.339) and 0.508 on RT (baseline
0.168). Trained on IMDb and tested on RT it scored 0.475, tied with tuned
Naive Bayes. Trained on RT and tested on IMDb it scored 0.444. Most of
that last drop comes from rare genres: the RT training set has only 37
romance movies, and the RT model almost never predicts romance on IMDb.
The biggest limitation is the RT test set, which has 1,247 movies and
only 4 romance films, so every RT score has wide error bars.
## 1. Introduction
Streaming services and movie databases tag films by genre, and those tags
drive search and recommendations. Most of the time a person assigns them
by hand. A plot description is one of the few pieces of text almost every
movie has, so it is a natural input for an automatic tagger. My question
had two parts: Which simple text classifier predicts a movie&#39;s genre best
from its plot description? And does it keep working when the descriptions
come from a different website? The second part matters because a model is
only useful if it works on text it was not trained on. IMDb and Rotten
Tomatoes write their summaries differently, so they make a reasonable
test. I kept the scope narrow on purpose: six genres, one label per
movie, and three classical models. I did not use neural networks. They
would likely score higher but would not fit the five minute CPU limit for
the sample run.
## 2. Background and related work
Text classifiers need numbers, not words. TF-IDF (term frequency, inverse
document frequency) is a standard way to get them (Salton &amp; Buckley,
1988). A word gets a high score when it appears often in one description
but rarely across all of them. Multinomial Naive Bayes assumes words
appear independently given the genre. That is not true, but the model is
fast and often does well on text (McCallum &amp; Nigam, 1998). Logistic
Regression learns a weight for every word and genre without assuming
independence. Random Forest builds many decision trees on random subsets
of the data and lets them vote (Breiman, 2001). It often struggles with

tens of thousands of sparse features. All three are implemented in
scikit-learn (Pedregosa et al., 2011). Earlier work has predicted genre
from plot summaries, usually as a multi-label problem with neural models
(Hoang, 2018). I use a single label and simple models, and I test across
two websites instead of within one dataset.
## 3. Data
I used three public datasets, downloaded with `data/download.py`. The
first is `jquigl/imdb-genres` on Hugging Face, which stores title and
year in one field, a short description, and a list of genres. The second
is the Kaggle &quot;Genre Classification Dataset IMDb&quot; (`hijest/genre-
classification-dataset-imdb`), with one genre per movie and longer
descriptions. The third is the Kaggle &quot;Rotten Tomatoes movies and critic
reviews dataset&quot; (`stefanoleone992/rotten-tomatoes-movies-and-critic-
reviews-dataset`), which gives a title, release date, plot summary and
genre list. The RT data is released under CC0. The license for the Kaggle
IMDb data is unclear, so none of it is in the bundled sample. I use all
three for non-commercial coursework with attribution. One row is one
movie. The description is the only input to the model and the genre is
the target. Title and year are not features, but I combine them into a
movie key to match the same film across sources. To build it, I lowercase
the title, drop a leading &quot;the&quot;, &quot;a&quot; or &quot;an&quot;, keep only letters and
digits, and attach the year. &quot;The Matrix&quot; from 1999 becomes `matrix_1999`
on every site. The genre fields use different words on each site, so
`config.py` maps them to six targets. Most mappings are direct. RT
combines some genres, so I mapped &quot;action &amp; adventure&quot; to action and
&quot;science fiction &amp; fantasy&quot; to sci-fi. Other genres were ignored. A movie
tagged &quot;Action, Drama, Music&quot; maps to two targets, action and drama. I
kept only movies with exactly one target genre, because a film tagged
both comedy and romance has no single right answer. This was the biggest
cut in the pipeline, taking the data from 302,920 movies to 139,250.
Every source lost about half, either because a movie had two target
genres or because its only genre, like documentary or thriller, was
outside the six. The cost is that the task is easier than the real
problem, since romantic comedies and other mixed films are gone. The rest
of cleaning removed rows with no real description, including placeholders
like &quot;Add a plot&quot;, and kept one row per movie in each source. The text
was lowercased and reduced to letters only, with IMDb&#39;s &quot;See full
summary&quot; note, links and anything in parentheses removed, since RT puts
actor names there. Descriptions under five words were dropped. If a movie
was in both IMDb sources I kept the Hugging Face copy, and I dropped
exact repeated descriptions. The counts come from
`results/full/data_counts.csv`.
| Step | IMDb (HF) | IMDb (Kaggle) | RT | Total |
|---|---:|---:|---:|---:|
| Raw rows | 297,821 | 108,414 | 17,712 | 423,947 |
| Has a real description | 297,821 | 108,414 | 17,391 | 423,626 |
| One row per movie per source | 182,960 | 102,576 | 17,384 | 302,920 |
| Exactly one target genre | 83,021 | 48,173 | 8,056 | 139,250 |
| At least five words | 82,832 | 48,173 | 8,056 | 139,061 |
| One row per movie across IMDb sources | 82,832 | 43,243 | 8,056 |
134,131 |

| No repeated text | 82,482 | 43,058 | 8,055 | 133,595 |
The final data has 125,540 IMDb movies and only 8,055 RT movies, about 15
to 1. I also checked how well the sources agree on movies they share
(`genre_consistency.csv`). Hugging Face IMDb and RT share 8,050 movies
and listed the exact same set of target genres for only 48% of them,
though 96% shared at least one genre, so most disagreement is one site
listing extra genres. For the 2,333 shared movies where both list a
single target genre, they agreed 91% of the time. Kaggle IMDb and RT
agreed 97%, and the two IMDb sources 98%. The genres are very unbalanced.
Drama is 44% of the IMDb test set and 54% of the RT test set. Romance and
sci-fi are rare: 897 and 734 movies in the IMDb test set, but only 4 and
27 in the RT test set. The RT training set has only 37 romance movies and
149 sci-fi movies out of 5,632. This matters a lot later. The repository
also includes a sample in `data/sample/sample_movies.csv` so the pipeline
runs without downloading anything. It has 350 movies per genre from
Hugging Face IMDb and 200 per genre from RT, plus 150 extra rows the
cleaner should drop. The sample is balanced and the full data is not, so
sample scores should not be compared to the full results. The datasets
are mostly English-language and probably lean toward popular films, so
the results may not hold for older or non-English movies.
## 4. Methodology
I split the data into 70% training, 15% validation and 15% test, grouped
by movie key. Every copy of a movie, including the same film on both IMDb
and RT, lands in exactly one split. Without grouping, a model could train
on a film&#39;s IMDb description and be tested on its RT description, which
often shares names and plot details. Split sizes are in
`results/full/split_summary.csv`: 88,000 IMDb and 5,632 RT movies for
training, 18,802 and 1,176 for validation, and 18,738 and 1,247 for
testing. Every model uses the same TF-IDF settings, so differences come
from the models and not the features. I removed English stop words,
stripped accents, ignored words in fewer than two descriptions or more
than 90% of them, capped the vocabulary at 50,000 terms, and used
sublinear term frequency. I tested single words alone and single words
plus two-word phrases. During tuning the vectorizer is fit on the
training rows only and applied to the validation rows. For the final
models it is refit on training plus validation and applied to the test
rows (`src/experiments.py`). Test text never shapes the vocabulary.
The main baseline is Multinomial Naive Bayes on single words with default
smoothing (alpha = 1.0). It is fast, standard for text and needs no
tuning. I also ran a majority-class model that always predicts drama, as
a floor any real model must clear. I then tried 16 settings on the
validation set. Naive Bayes was tried with alpha of 0.05, 0.2 and 1.0 on
both feature sets (six settings). Logistic Regression was tried with C of
1.0 and 4.0, with and without balanced class weights, on both feature
sets (eight settings). Balanced class weights make mistakes on rare
genres cost more, which should help macro-F1. Random Forest was tried
with 200 trees, with and without balanced class weights, on single words
only (two settings). Each Random Forest fit took about 200 seconds, so to
keep the full run near half an hour I trained it on at most 40,000 rows
and did not try word pairs. Logistic Regression was allowed up to 3,000

iterations to converge. For each model family I picked the setting with
the best validation macro-F1, retrained it on training plus validation,
and scored it once on the test set. All grid results are in
`results/full/validation_grid.csv`. All randomness uses seed 42, set in
`config.py`. The full run took about 30 minutes with a peak memory of
about 3.7 GB on Linux with Python 3.14.8 (`results/full/run_info.json`).
The main metric is macro-F1. F1 combines precision (how often a predicted
genre is right) and recall (how many movies of a genre are found). Macro-
F1 averages F1 across the six genres, so each counts equally. Accuracy
would be misleading here because the majority model gets 44% accuracy on
IMDb and 54% on RT by always saying drama, but its macro-F1 is about
0.10. Accuracy, macro-precision and macro-recall are also saved. To see
whether differences are real, I resampled the test set with replacement
1,000 times and recomputed macro-F1 for every model on the same
resamples. The middle 95% gives a confidence interval. Because the
resamples are shared, I also get an interval for each model&#39;s difference
from the baseline. I only call one model better than another when their
intervals do not overlap. I trained on three training sets: IMDb only, RT
only, and both combined. Each trained model was scored on both the IMDb
and the RT test sets. Grouping by movie still applies, so a film in the
IMDb training set cannot appear in the RT test set.
## 5. Results
The table shows test macro-F1 on the full data, with 95% bootstrap
intervals in brackets. Higher is better. All numbers come from
`results/full/test_metrics.csv`.
| Train ‚Üí test | Majority | NB baseline | NB tuned | Logistic
Regression | Random Forest |
|---|---:|---:|---:|---:|---:|
| IMDb ‚Üí IMDb | 0.102 | 0.339 | 0.523 [0.512, 0.533] | **0.582**
[0.573, 0.590] | 0.435 [0.426, 0.446] |
| RT ‚Üí RT | 0.117 | 0.168 | 0.422 [0.385, 0.469] | **0.508** [0.471,
0.556] | 0.294 [0.267, 0.333] |
| IMDb ‚Üí RT | 0.117 | 0.353 | 0.465 [0.429, 0.507] | **0.475** [0.440,
0.512] | 0.389 [0.312, 0.453] |
| RT ‚Üí IMDb | 0.102 | 0.142 | 0.336 [0.328, 0.343] | **0.444** [0.435,
0.451] | 0.276 [0.269, 0.284] |
| IMDb + RT ‚Üí IMDb | 0.102 | 0.342 | 0.523 | **0.582** | 0.425 |
| IMDb + RT ‚Üí RT | 0.117 | 0.364 | 0.482 | **0.486** | 0.336 |
The best settings were the same for every training set: Naive Bayes with
word pairs and alpha = 0.05, and Logistic Regression with word pairs, C =
1.0 and balanced class weights. Logistic Regression had the best
validation score in all three training sets, so it is the model shown in
the cross-site results below. Every model beat the majority floor, but
the untuned baseline barely did on RT, at 0.168 against 0.117. Tuning
made the largest difference of anything in the project. Tuned Naive Bayes
beat the baseline by 0.18 on IMDb and 0.25 on RT, and those gains are
well outside their intervals. Within a site, Logistic Regression beat
tuned Naive Bayes by 0.06 on IMDb with clearly separate intervals. On RT
the gap was 0.09, but the intervals almost touch (0.469 and 0.471)

because the RT test set is small. Random Forest was well behind both.
Across sites, training on IMDb and testing on RT gave 0.475, inside the
RT-only model&#39;s interval. On that pairing Logistic Regression and Naive
Bayes were 0.010 apart with overlapping intervals, so I treat it as a
tie. The other direction was much worse. Training on RT and testing on
IMDb gave 0.444, against 0.582 for an IMDb-trained model. Adding RT to
the IMDb training data changed nothing on IMDb and scored 0.486 on RT,
between the other two. Per genre (`test_per_genre.csv`), horror was
easiest for Logistic Regression on IMDb, with F1 of 0.72, and romance was
hardest at 0.37. Romance had a precision of only 0.29: the model, pushed
by balanced class weights, guesses romance for many dramas that mention
love or marriage. The words it relies on make sense
(`top_terms_logreg_imdb.csv`). Horror leans on &quot;vampire&quot;, &quot;zombies&quot; and
&quot;haunted&quot;, and sci-fi on &quot;alien&quot;, &quot;space&quot; and &quot;future&quot;. Drama&#39;s top
words, like &quot;life&quot;, &quot;story&quot; and &quot;mother&quot;, are vague, which fits drama
being the catch-all genre. The 30 sampled errors in
`error_examples_imdb.csv` fall into three groups. Some descriptions have
no genre content at all, like &quot;a film starring james l edwards&quot; for a
horror film. Some have a reasonable prediction that disagrees with the
label, like &quot;four friends went into the woods something followed them
in&quot;, labeled sci-fi and predicted horror. And some films could fit either
genre, like a revenge story about a betrayed stockbroker labeled drama
and predicted action. Some changes did not help much. Word pairs added
only 0.006 for Logistic Regression on IMDb validation (0.567 to 0.573).
Balanced class weights added 0.015 on IMDb but 0.18 on RT (0.304 to
0.484), where rare genres are much rarer. For Random Forest, balanced
weights helped on IMDb (0.407 to 0.437) but not on RT. The setting that
mattered most was Naive Bayes smoothing: lowering alpha from 1.0 to 0.05
raised validation macro-F1 from 0.378 to 0.512.
## 6. Discussion
Logistic Regression was the best of the three models here. It led clearly
within IMDb, narrowly within RT, and tied with Naive Bayes on IMDb ‚Üí
RT. Part of its edge comes from balanced class weights: its macro-recall
on IMDb was 0.63 against 0.48 for Naive Bayes, while its precision was
lower. It finds more of the rare genres at the cost of more false alarms.
Another likely reason is that genre words come in clusters, like
&quot;killer&quot;, &quot;murder&quot; and &quot;police&quot;. Naive Bayes counts each one as separate
evidence, while Logistic Regression can learn that they overlap. I did
not test this directly. The untuned baseline was weaker than I expected.
With alpha = 1.0, Naive Bayes smooths so heavily that it mostly predicts
the large genres: its macro-recall on IMDb was 0.32. That is why tuning
gave such large gains, and it is a reminder that &quot;Naive Bayes&quot; in a
comparison can mean very different models depending on one setting.
The cross-site results are less clean. I first assumed the drop came from
the sites writing differently or labeling genres differently. The
agreement check argues against labels: shared single-genre movies get the
same genre 91% of the time. The per-genre results point to something
simpler. The RT training set has only 37 romance movies, and the RT-
trained model found 0.7% of IMDb&#39;s romance films, giving romance an F1 of
0.01 against 0.37 for the IMDb model. Sci-fi, with 149 RT training
movies, dropped from 0.53 to 0.38. On drama and horror the RT model was

almost as good as the IMDb model. So most of the RT ‚Üí IMDb drop is the
RT model never learning the rare genres, not a failure to read IMDb&#39;s
style.
The other direction is hard to judge because the RT test set is small. It
has 4 romance movies, and romance counts for one sixth of macro-F1. The
RT-only model got all four wrong, so its 0.508 includes a zero. Averaged
over the other five genres it is 0.61. One or two romance hits would move
any RT score by several points, which is why the RT intervals are about
0.08 wide and why the RT-only, IMDb-only and combined models cannot be
told apart on RT. Random Forest came last in every pairing, but not under
equal conditions. It trained on at most 40,000 rows, single words only,
while the others used all the data and word pairs. I doubt equal
conditions would close a gap of 0.15, since trees split on one word at a
time and tend to pick rare words that do not generalize, but my results
only show it was worse under the conditions I gave it.
These results only cover movies with one clear genre, because I dropped
the rest. They also say nothing about non-English films, other genres, or
neural models, which would probably beat all three. And a macro-F1 of
0.58 means the best model is still wrong on many movies, especially
romance. The most useful thing I learned was to check my explanations
against the data. I expected label differences between sites to explain
the cross-site drop, but the per-genre numbers showed it was mostly about
how few rare-genre examples RT has. Next, I would train both directions
on the same number of movies per genre to separate size from style,
switch to multi-label prediction so the dropped movies could be used, and
try a small pretrained model such as DistilBERT.
## 7. Conclusion
Plot descriptions carry real but limited genre information. With TF-IDF
features, tuned Logistic Regression was the strongest model, reaching
macro-F1 of 0.582 on IMDb and 0.508 on Rotten Tomatoes, against 0.339 and
0.168 for the untuned Naive Bayes baseline. Its lead over tuned Naive
Bayes was clear on IMDb and uncertain on RT, where the test set is small.
A model trained on RT did much worse on IMDb, mostly because RT has too
few romance and sci-fi movies to learn from, not because the sites
disagree about genres.
## References
Breiman, L. (2001). Random forests. *Machine Learning, 45*(1), 5‚Äì32.
Efron, B., &amp; Tibshirani, R. J. (1993). *An introduction to the
bootstrap*. Chapman &amp; Hall.
Hoang, Q. (2018). Predicting movie genres based on plot summaries. *arXiv
preprint arXiv:1801.04813*.
McCallum, A., &amp; Nigam, K. (1998). A comparison of event models for naive
Bayes text classification. In *AAAI-98 Workshop on Learning for Text
Categorization*.

Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python.
*Journal of Machine Learning Research, 12*, 2825‚Äì2830.
Salton, G., &amp; Buckley, C. (1988). Term-weighting approaches in automatic
text retrieval. *Information Processing &amp; Management, 24*(5), 513‚Äì523.
jquigl. (2026). *imdb-genres* [Dataset]. Hugging Face. Retrieved December
6, 2026, from https://huggingface.co/datasets/jquigl/imdb-genres
hijest. (2026). *Genre Classification Dataset IMDb* [Dataset]. Kaggle.
Retrieved December 6, 2026, from
https://www.kaggle.com/datasets/hijest/genre-classification-dataset-imdb
Leone, S. (2026). *Rotten Tomatoes movies and critic reviews dataset*
[Dataset, CC0]. Kaggle. Retrieved December 6, 2026, from
https://www.kaggle.com/datasets/stefanoleone992/rotten-tomatoes-movies-
and-critic-reviews-dataset
## Contributions
This was an individual project. I designed the experiment, wrote the
code, ran every experiment and chose what to report.
