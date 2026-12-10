
# Movie Genre Prediction from Plot Descriptions

**Author:** Nahal Malik  
**Course:** EAS 510 Fall 2026, Project 2

## What is this project?

This project uses AI to predict a movie's genre based on its plot description.

It predicts six genres:

- Action
- Comedy
- Drama
- Horror
- Romance
- Sci-Fi

The project compares three AI models:

1. Naive Bayes
2. Logistic Regression
3. Random Forest

The models are tested using movie data from IMDb and Rotten Tomatoes.

## Results

The table shows how well each model predicts movie genres. Higher scores mean better results.

| Train → Test | Naive Bayes | Logistic Regression | Random Forest |
|---|---:|---:|---:|
| IMDb → IMDb | 0.523 | **0.582** | 0.435 |
| RT → RT | 0.422 | **0.508** | 0.294 |
| IMDb → RT | 0.465 | **0.475** | 0.389 |
| RT → IMDb | 0.336 | **0.444** | 0.276 |

**Main finding:** Logistic Regression performed best in all four tests.

## How does the program work?

1. **Load data:** Get movie titles, descriptions, and genres.
2. **Clean data:** Remove duplicates, empty descriptions, and unnecessary text.
3. **Prepare data:** Split the movies into training, validation, and testing groups.
4. **Train models:** Teach the AI to recognize patterns in movie descriptions.
5. **Test models:** Check how well the models predict movie genres.
6. **Compare results:** Find which model performs best.

## Project Files

```text
eas510-project2-netid/
|-- README.md
|-- report.md
|-- main.py
|-- config.py
|-- requirements.txt
|-- src/
|   |-- data.py
|   |-- models.py
|   |-- experiments.py
|   `-- evaluate.py
|-- data/
|   |-- sample/
|   |-- download.py
|   `-- make_sample.py
`-- results/
    |-- sample/
    `-- full/
```

- `README.md`: Project instructions.
- `report.md`: Full project report.
- `main.py`: Runs the project.
- `config.py`: Contains project settings.
- `requirements.txt`: Lists the required Python packages.
- `src/`: Contains the code for preparing data, training models, and testing results.
- `data/`: Contains the movie datasets.
- `results/`: Contains the results, graphs, and comparisons.

## Requirements

- Python 3.11 or newer.
- No GPU required.
- No paid services required.

## How to Run the Project

### 1. Install the required packages

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### 2. Run the sample

```bash
python main.py
```

- Takes about 35 seconds.
- Does not require an internet connection.
- Saves results in `results/sample/`.

### 3. Run the full experiment

First, download the full datasets:

```bash
python data/download.py
```

Then run:

```bash
python main.py --full
```

- Downloads about 160 MB of data.
- Takes about 31 minutes.
- Requires an internet connection.
- Saves results in `results/full/`.


If that does not work run the following it would install everything needed to run main py:
grep -v '^#' requirements.txt | grep -v '^$' | cut -d'=' -f1 | xargs python -m pip install python main.py


## Data Sources

The project uses three movie datasets:

| Dataset | Information |
|---|---|
| IMDb (Hugging Face) | Movie titles, genres, and short descriptions |
| IMDb (Kaggle) | Movie titles, genres, and longer descriptions |
| Rotten Tomatoes (Kaggle) | Movie titles, genres, and plot summaries |

The datasets are used for non-commercial coursework with attribution. The Rotten Tomatoes dataset is available under CC0. The license for the second IMDb dataset is unclear.

Data retrieved on December 6, 2026.

## Final Conclusion

This project shows that AI can predict movie genres by analyzing plot descriptions.

**Logistic Regression was the best-performing model**, achieving:

- 58.2% on IMDb.
- 50.8% on Rotten Tomatoes.
- 47.5% when trained on IMDb and tested on Rotten Tomatoes.
- 44.4% when trained on Rotten Tomatoes and tested on IMDb.

The results show that predicting movie genres becomes harder when testing on data from a different website.