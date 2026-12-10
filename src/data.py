import html
import re

import numpy as np
import pandas as pd

import config

COLUMNS = ["source", "title", "year", "description", "genres_raw"]
SOURCES = ["imdb_hf", "imdb_kaggle", "rt"]


#loads the information

def load_imdb_hf():
    # connected to hugging faces imdb-genres
    df = pd.read_csv(config.RAW_DIR / "imdb_hf.csv")
    parts = df["movie title - year"].str.rsplit(" - ", n=1, expand=True)
    #grab all the genres that were mentioned
    return pd.DataFrame({"source": "imdb_hf", "title": parts[0], "year": parts[1],
                         "description": df["description"], "genres_raw": df["expanded-genres"]})


def load_imdb_kaggle():
    #load Kaggle IMDb dataset
    files = ["train_data.txt", "test_data_solution.txt"]
    df = pd.concat([pd.read_csv(config.RAW_DIR / "imdb_kaggle" / f, sep=" ::: ", engine="python",
                                names=["id", "title", "genre", "description"], quoting=3, dtype=str)
                    for f in files], ignore_index=True)
    # the title follows this format
    parts = df["title"].str.extract(r'^"?(.*?)"?\s*\((\d{4})')
    return pd.DataFrame({"source": "imdb_kaggle", "title": parts[0], "year": parts[1],
                         "description": df["description"], "genres_raw": df["genre"]})


def load_rt():
    # loads rotten tomatoes (rt) movies
    df = pd.read_csv(config.RAW_DIR / "rotten_tomatoes_movies.csv")
    return pd.DataFrame({"source": "rt", "title": df["movie_title"],
                         "year": df["original_release_date"].astype(str).str[:4],
                         "description": df["movie_info"], "genres_raw": df["genres"]})


def load_full():
    return pd.concat([load_imdb_hf(), load_imdb_kaggle(), load_rt()], ignore_index=True)


def load_sample():
    return pd.read_csv(config.SAMPLE_PATH, dtype={"year": str})

#these functions are here to clean text and make sure they follow certain formats, makes our lives easier

PLACEHOLDER = r"^\s*(add a plot|plot unknown|plot is unknown|plot kept under wraps)\W*$"


def clean_text(text):
    t = html.unescape(str(text)).lower()
    #imdb cut off note
    t = re.sub(r"(\.{3})?\s*see full summary\s*»?", " ", t)
    #rt puts the names in ( ) 
    t = re.sub(r"\([^)]*\)", " ", t)                          
    #deals with the links
    t = re.sub(r"https?://\S+", " ", t)                      
    #letters only
    t = re.sub(r"[^a-z ]+", " ", t)                          
    return re.sub(r"\s+", " ", t).strip()


def movie_key(title, year):
    # has it formatted as title + year and it is used to match the same movie across sources
    t = re.sub(r"^(the|a|an)\s+", "", html.unescape(str(title)).lower())
    return re.sub(r"[^a-z0-9]", "", t) + "_" + str(year)


def map_genres(genres_raw):

    #a movie thats classified as action drama music would be formatted as action and drama
    #this helps everything stay consistent
    if pd.isna(genres_raw):
        return []
    found = {config.GENRE_MAP.get(g.strip().lower()) for g in str(genres_raw).split(",")}
    return sorted(found - {None})


def prepare(raw):
    #after everything is sorted then we get a clean table, row counts and genre consistency check
    counts = []

    def count(step, d):
        n = d["source"].value_counts()
        counts.append({"step": step, **{s: int(n.get(s, 0)) for s in SOURCES}, "total": len(d)})

    df = raw.copy()
    count("raw rows", df)
    # we should not have any missing or placeholder descriptions
    df = df[df["description"].notna()]
    df = df[~df["description"].astype(str).str.lower().str.match(PLACEHOLDER)]
    count("has a description", df)

    # one row per movie inside each source
    df["year"] = df["year"].astype(str).str.extract(r"(\d{4})", expand=False).fillna("na")
    df["key"] = [movie_key(t, y) for t, y in zip(df["title"], df["year"])]
    df = df.drop_duplicates(["source", "key"])
    count("one row per movie per source", df)

    # map genres and check overlaps before filtering
    df["genres"] = df["genres_raw"].map(map_genres)
    consistency = genre_consistency(df)

    # keep movies with exactly one of the six genres for our simplicity
    df = df[df["genres"].str.len() == 1].copy()
    df["label"] = df["genres"].str[0]
    count("exactly one target genre", df)

    # cleans the text and drop very short ones, vague ones would negatively impact our results
    df["text"] = df["description"].map(clean_text)
    df = df[df["text"].str.split().str.len() >= config.MIN_WORDS]
    count(f"at least {config.MIN_WORDS} words", df)

    #if both both imdb sources share movies itll keep the hugging face copy
    df["family"] = np.where(df["source"] == "rt", "rt", "imdb")
    #hf comes first in the table
    df = df.drop_duplicates(["family", "key"])
    count("one row per movie across imdb sources", df)

    # same text under a different title (re-releases, mirrors)
    df = df.drop_duplicates(["family", "text"])
    count("no repeated text", df)

    return df.reset_index(drop=True), pd.DataFrame(counts), consistency


def genre_consistency(df):
    #checks how often genre lables maych for movies across two sources
    d = df[df["genres"].str.len() > 0]
    rows = []
    for a, b in [("imdb_hf", "imdb_kaggle"), ("imdb_hf", "rt"), ("imdb_kaggle", "rt")]:
        m = d[d["source"] == a].merge(d[d["source"] == b], on="key")
        ga, gb = m["genres_x"].map(set), m["genres_y"].map(set)
        single = (ga.str.len() == 1) & (gb.str.len() == 1)
        rows.append({
            "pair": f"{a} vs {b}",
            "shared_movies": len(m),
            "same_genre_set": round((ga == gb).mean(), 4) if len(m) else None,
            "share_any_genre": round(np.mean([len(x & y) > 0 for x, y in zip(ga, gb)]), 4) if len(m) else None,
            "both_single_genre": int(single.sum()),
            "single_genre_agree": round((ga[single] == gb[single]).mean(), 4) if single.any() else None,
        })
    return pd.DataFrame(rows)


def add_splits(df):
    #splits by movie rather than row so IMDb and RT copies stay together
    keys = np.array(sorted(df["key"].unique()))
    u = np.random.default_rng(config.SEED).random(len(keys))
    split = np.select([u < config.TEST_FRAC, u < config.TEST_FRAC + config.VAL_FRAC],
                      ["test", "val"], "train")
    df = df.copy()
    df["split"] = df["key"].map(dict(zip(keys, split)))
    return df


def split_table(df):
    # genre counts per data family and split
    t = df.groupby(["family", "split", "label"]).size().unstack(fill_value=0)
    t = t.reindex(columns=config.GENRES, fill_value=0)
    t["total"] = t.sum(axis=1)
    return t.reset_index()
