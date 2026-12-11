# MD-Agreement: Learning with Annotator Disagreement

## 1. Project Overview

This project investigates how annotator disagreement affects offensive language classification using the MD-Agreement dataset from LeWiDi 2023.

We focus on two research questions:

- **RQ1:** How does soft-label training compare with hard-label training for offensive language classification?
- **RQ2:** Does removing examples with high annotation disagreement improve model performance compared with random downsampling?

We compare two transformer models:

- DistilBERT
- BERTweet

We use two training strategies:

- **Hard labels:** majority-vote labels from five annotators.
- **Soft labels:** the distribution of annotator votes.

The project consists of four experimental parts, from data preparation and baseline training to ambiguity-based filtering and random downsampling.

## 2. Repository Structure

```text
hse-nlp-project-2026/
│
├── README.md
├── requirements.txt
├── bertweet_extension.py
│
├── notebooks/
│   ├── 01_data_preparation_eda.ipynb
│   ├── 02_hard_and_soft_training.ipynb
│   ├── 03_filtered_training_experiments.ipynb
│   └── 04_random_downsampling_control.ipynb
│
├── data/
│   ├── raw/
│   └── processed/
│
├── results/
│
└── report.pdf
```

- The raw and processed dataset files are not included in the repository. They must be obtained or generated locally before running the experiments.

- The `results/` folder contains supplementary outputs from the experiments, such as result files and plots. The Part 3 and Part 4 notebooks use the saved full-dataset test scores in results/distilbert/test_scores.csv and results/bertweet/test_scores.csv for comparison. The main results can also be viewed in the saved outputs of the notebooks and are summarized in `report.pdf`.

## 3. Environment Setup

The experiments were developed and run in Google Colab with GPU acceleration.

A CUDA-enabled GPU is required for the full training experiments.

### 3.1 Clone the repository

Open a Google Colab notebook and run:

```bash
!git clone https://github.com/lashchininaekaterina/hse-nlp-project-2026.git
%cd /content/hse-nlp-project-2026
```

### 3.2 Install dependencies

Install the project dependencies in Google Colab:

```bash
%pip install -r /content/hse-nlp-project-2026/requirements.txt
```

PyTorch 2.6 or later is required for BERTweet. Google Colab provides a PyTorch installation with CUDA support when a compatible GPU runtime is selected.

Check that CUDA is available:

```python
import torch

print(torch.__version__)
print(torch.cuda.is_available())
```

For the full Part 3 and Part 4 experiments, CUDA must be available.

## 4. Dataset Preparation

The project uses the MD-Agreement dataset from the LeWiDi 2023 shared task. Download MD-Agreement_train.json, MD-Agreement_dev.json, and MD-Agreement_test.json from the official dataset directory https://github.com/Le-Wi-Di/le-wi-di.github.io/tree/86dcf31cbccf5e113bd0f5bc0190e36f9e59c980/LeWiDi_2-2023/MD-Agreement_dataset.

Obtain the official dataset files and place them in:

```text
data/raw/
├── MD-Agreement_train.json
├── MD-Agreement_dev.json
└── MD-Agreement_test.json
```

The original train, development, and test splits are preserved.

The dataset contains five annotators' judgments for each tweet. The preprocessing notebook creates:

- `hard_label`: majority-vote label.
- `soft_label_0`: proportion of annotators choosing class 0.
- `soft_label_1`: proportion of annotators choosing class 1.
- `annotation_entropy`: measure of annotator disagreement.
- `domain` and `split`: dataset metadata.

The processed files are generated in:

```text
data/processed/
├── train.csv
├── dev.csv
└── test.csv
```

## 5. Running the Experiments

These files are provided for reference and are not required to reproduce the experiments. 
Run each notebook in a separate Google Colab runtime and repeat the environment setup above. For notebooks 03 and 04, use a fresh clone of the repository and restore the required CSV files before running the first cell. These notebooks modify the local BERTweet module, so they should not share the same modified repository copy.

### Part 1 – Data Preparation and EDA

Notebook: `01_data_preparation_eda.ipynb`

This notebook:

- Loads the original dataset splits.
- Checks data quality and label consistency.
- Explores class distributions and annotator disagreement.
- Examines disagreement across different domains.
- Exports the processed train, development, and test CSV files.

Run all cells from top to bottom.

The notebook uses paths relative to the `notebooks/` directory. Run it from that directory so that `../data/raw/` and `../data/processed/` point to the corresponding repository folders. After running notebook 01, save the generated train.csv, dev.csv, and test.csv to Google Drive or download them. Colab runtime files are temporary, so these CSV files must be restored when starting a new session.

### Part 2 – Hard-label and Soft-label Training

Notebook: `02_hard_and_soft_training.ipynb`

This notebook trains DistilBERT and BERTweet on the full training dataset.

Experimental settings:

| Parameter               | Value                      |
| ----------------------- | -------------------------- |
| Models                  | DistilBERT, BERTweet       |
| Training strategies     | Hard, Soft                 |
| Random seeds            | 13, 42, 2026               |
| Epochs                  | 3                          |
| Batch size              | 16                         |
| Evaluation batch size   | 32                         |
| Learning rate           | 2e-5                       |
| Maximum sequence length | 128                        |
| Checkpoint selection    | Lowest development Soft CE |

The notebook performs:

- Hard-label training.
- Soft-label training.
- Development-set checkpoint selection.
- Test-set evaluation.
- Macro-F1 and Soft Cross-Entropy calculation.
- Prediction and subgroup analysis.

Before running this notebook, place the processed CSV files at the paths expected by the notebook:

```text
/content/train.csv
/content/dev.csv
/content/test.csv
```
These files are generated by notebook 01. Restore them to the paths above before running notebook 02. Also copy bertweet_extension.py from the repository root to /content so it can be imported. The notebook saves DistilBERT experiment outputs in a temporary runtime directory and BERTweet outputs in Google Drive:

```text
MyDrive/NLP_PROJECT/results/bertweet_v1/
```

Keep the resulting `test_scores.csv` files for the later comparison experiments. The final cell also creates train_filtered.csv and saves it to MyDrive/NLP_PROJECT/data/filtered/. Before running notebooks 03 and 04, place train_filtered.csv, train.csv, dev.csv, and test.csv in the local repository’s data/processed folder. Restore these files before the notebooks’ first cells, which check whether the required inputs exist.

### Part 3 – Ambiguity-based Filtering

Notebook: `03_filtered_training_experiments.ipynb`

This notebook investigates the effect of removing highly ambiguous training examples.

The filtering procedure removes tweets with a 3:2 annotator vote split while keeping the original development and test sets unchanged.

Experimental settings remain the same as Part 2:

- Two models: DistilBERT and BERTweet.
- Two training strategies: hard and soft labels.
- Three random seeds: 13, 42, and 2026.
- Three epochs.

This results in 12 training runs.

Required processed files:

```text
data/processed/
├── train_filtered.csv
├── dev.csv
└── test.csv
```

The notebook also requires:

```text
bertweet_extension.py
```

The notebook saves experiment outputs to Google Drive:

```text
MyDrive/NLP_PROJECT/results/part3_filtered/filtered_reproducible_run_001/
```

It evaluates the filtered-data models and compares their results with the Full Dataset baseline from Part 2.

### Part 4 – Random Downsampling Control

Notebook: `04_random_downsampling_control.ipynb`

This notebook investigates whether the performance changes observed after filtering can be explained simply by reducing the training dataset size.

It creates a random sample from the original full training set, matching the size of the filtered training set (4,708 examples).

Sampling settings:

- Target sample size: 4,708.
- Sampling seed: 31415.
- Sampling method: stratified random sampling by `hard_label`.
- The same sampled dataset is used for all experiments.
- Original development and test sets remain unchanged.

The notebook trains DistilBERT and BERTweet with hard and soft labels, using the same three training seeds.

PyTorch is also required. Notebook 04 loads the filtered experiment results from Google Drive. If you changed RUN_ID in notebook 03, update FILTERED_RUN_DIR in notebook 04 to the corresponding output folder.

Required files:

```text
data/processed/
├── train.csv
├── train_filtered.csv
├── dev.csv
└── test.csv
```

The notebook also requires:

- `bertweet_extension.py`
- Part 2 Full Dataset test scores.
- Part 3 Filtered experiment test scores.

It saves the random-downsampling results and comparison plots to:

```text
MyDrive/NLP_PROJECT/results/part3_random_downsampling/random_downsampled_run_001/
```

The final comparison includes three training conditions:

1. Full Dataset
2. Filtered Dataset
3. Random Downsampled Dataset

## 6. Evaluation Metrics

We use two evaluation metrics:

**Macro-F1**

Measures classification performance based on majority-vote labels. Higher values indicate better performance.

**Soft Cross-Entropy (Soft CE)**

Measures how well the model's predicted probability distribution matches the annotators' vote distribution. Lower values indicate better agreement with annotator judgments.

For both metrics, results are reported as the mean and standard deviation across three random seeds.

## 7. Reproducibility Notes

- Use the same dataset splits for all experiments.
- Keep the development and test sets unchanged across the four parts.
- Use the specified random seeds and training configurations.
- Select model checkpoints using development Soft CE.
- Use the test set only for final evaluation.
- Preserve the Part 2 and Part 3 result files required by the later comparison notebooks.
- The notebooks contain the experiment code, evaluation procedures, and saved outputs.

Training results and model checkpoints are stored separately from the Git repository. The notebooks do not require model checkpoints to be committed to Git.

## 8. Main Results

The main experimental findings are summarized in `report.pdf`.

The report compares hard-label and soft-label training and examines the effects of ambiguity-based filtering and random downsampling on model performance.
