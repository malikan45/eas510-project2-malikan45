#takes all of the datasets ita using imdb-genre from hugging face, genre classification dataset from kaggle
#rotten tomatoes also from kaggle

import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402


def main():
    import kagglehub
    import pandas as pd
    from datasets import load_dataset

    raw = config.RAW_DIR
    (raw / "imdb_kaggle").mkdir(parents=True, exist_ok=True)

    print("1/3 hugging face imdb ...")
    ds = load_dataset("jquigl/imdb-genres")
    # join their splits; we make our own split later
    pd.concat([ds[s].to_pandas() for s in ds]).to_csv(raw / "imdb_hf.csv", index=False)

    print("2/3 kaggle imdb ...")
    path = Path(kagglehub.dataset_download("hijest/genre-classification-dataset-imdb"))
    for name in ["train_data.txt", "test_data_solution.txt"]:
        shutil.copy(next(path.rglob(name)), raw / "imdb_kaggle" / name)

    print("3/3 rotten tomatoes ...")
    path = Path(kagglehub.dataset_download("stefanoleone992/rotten-tomatoes-movies-and-critic-reviews-dataset"))
    shutil.copy(next(path.rglob("rotten_tomatoes_movies.csv")), raw / "rotten_tomatoes_movies.csv")

    print("done:")
    for f in sorted(raw.rglob("*.*")):
        print(f"  {f.relative_to(raw)}  {f.stat().st_size / 1e6:.1f} mb")


if __name__ == "__main__":
    main()
