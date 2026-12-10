# settings for every experiment: seed, paths, labels, split, features, models
from pathlib import Path

# seed used for the split, the sample, and every model
SEED = 42

# paths
ROOT = Path(__file__).resolve().parent
#full data
RAW_DIR = ROOT / "data" / "raw"
SAMPLE_PATH = ROOT / "data" / "sample" / "sample_movies.csv"
RESULTS_DIR = ROOT / "results"

# the six genres used
GENRES = ["action", "comedy", "drama", "horror", "romance", "sci-fi"]

# raw genre name to the target genre (anything else is ignored)
GENRE_MAP = {
    "action": "action",
    "comedy": "comedy",
    "drama": "drama",
    "horror": "horror",
    "romance": "romance",
    "sci-fi": "sci-fi",
    "scifi": "sci-fi",
    # rotten tomatoes uses other keywords, i connected it for simplicity
    "action & adventure": "action",
    "science fiction & fantasy": "sci-fi",
}

# drops descriptions shorter than this after cleaning
MIN_WORDS = 5

# split by movie so a movie is only in one split connects the title with the year
TEST_FRAC = 0.15
VAL_FRAC = 0.15

# every classifier thats tested converts text into num using the same rules so we can compare
TFIDF = dict(
    stop_words="english",
    strip_accents="unicode",
    min_df=2,
    max_df=0.9,
    max_features=50_000,
    sublinear_tf=True,
)
NGRAMS = {"uni": (1, 1), "uni+bi": (1, 2)}

#simple model that is used to measure whether more complex models actually improve performance
BASELINE = ("naive_bayes", "uni", {"alpha": 1.0})

#different models setups thats tested on the validation data to find the best performing version before looking at the test set
GRID = [
    *[("naive_bayes", ng, {"alpha": a}) for ng in NGRAMS for a in (0.05, 0.2, 1.0)],
    *[("logistic_regression", ng, {"C": c, "class_weight": cw})
      for ng in NGRAMS for c in (1.0, 4.0) for cw in (None, "balanced")],
    *[("random_forest", "uni", {"n_estimators": 200, "class_weight": cw})
      for cw in (None, "balanced_subsample")],
]

# random forest is slow, so it trains on at most this many rows 
RF_MAX_ROWS = 40_000

# repeatedly samples the test set with replacement to measure how reliable the models scores rlly are
#helps build confidence intervals
N_BOOT = 1000

# sample builder
SAMPLE_PER_GENRE = {"imdb_hf": 350, "rt": 200}
SAMPLE_EXTRA_ROWS = 150  # rows the cleaner should drop
