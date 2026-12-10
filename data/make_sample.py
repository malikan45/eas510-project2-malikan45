
import sys
from pathlib import Path
#adds the project to get the config and src
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from src import data  # noqa: E402


def main():
    import pandas as pd

    parts = []
    #reads Hugging face IMDb and Rotten Tomatoes data
    for source, raw in [("imdb_hf", data.load_imdb_hf()), ("rt", data.load_rt())]:
        #movies with no description and the same title are removed
        raw = raw[raw["description"].notna()].copy()
        raw["key"] = [data.movie_key(t, y) for t, y in zip(raw["title"], raw["year"])]
        raw = raw.drop_duplicates("key")
        #cleans up genre name so it stays consistent
        genres = raw["genres_raw"].map(data.map_genres)
        #picks a sample of single genre movies
        one = raw[genres.str.len() == 1].assign(g=genres.str[0])
        for _, group in one.groupby("g"):
            parts.append(group.sample(n=min(len(group), config.SAMPLE_PER_GENRE[source]),
                                      random_state=config.SEED))
        parts.append(raw[genres.str.len() != 1].sample(n=config.SAMPLE_EXTRA_ROWS, random_state=config.SEED))
    
    #combines suffles and select standard columns which is saved to a csv file
    sample = pd.concat(parts).sample(frac=1, random_state=config.SEED)[data.COLUMNS]
    sample.to_csv(config.SAMPLE_PATH, index=False)
    print(f"wrote {len(sample):,} rows to {config.SAMPLE_PATH}")


if __name__ == "__main__":
    main()
