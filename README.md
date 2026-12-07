<div align="center">

# ⚖️ BERT vs RoBERTa

**Fine-tuning and comparing BERT and RoBERTa on sentiment analysis, named entity recognition and masked language modeling.**

[**Notebook**](bert_vs_roberta.ipynb) · [Open in Colab](https://colab.research.google.com/github/Jadino27/bert-vs-roberta/blob/main/bert_vs_roberta.ipynb) · [Results](#results) · [Figures](#figures) · [Run it](#run-it)

![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Hugging Face Transformers](https://img.shields.io/badge/🤗_Transformers-4.53-FFD21E)
![Hugging Face Datasets](https://img.shields.io/badge/🤗_Datasets-3.6.0-FFD21E)
![SciPy](https://img.shields.io/badge/SciPy-Wilcoxon_test-8CAAE6?logo=scipy&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-notebook-F37626?logo=jupyter&logoColor=white)
![Google Colab](https://img.shields.io/badge/Google_Colab-F9AB00?logo=googlecolab&logoColor=white)

![Per-seed results of BERT and RoBERTa on the three tasks](docs/images/results_per_seed.png)

</div>

Project of the *Multimedia Information Retrieval* course, University of Pisa (2024/25), by Berti and Jad Mahmoud.
Inspired by the paper *RoBERTa: A Robustly Optimized BERT Pretraining Approach* (Liu et al., 2019).

## What's inside

[`bert_vs_roberta.ipynb`](bert_vs_roberta.ipynb) fine-tunes `bert-base-uncased` and `roberta-base` on three tasks, five
times each (seeds 42, 100, 123, 456, 789), compares them with a Wilcoxon signed-rank test, and ends with a playground to
try the models.

| Task | Dataset | Setup | Metric |
|---|---|---|---|
| **Sentiment classification** | IMDb (train + test merged, then split 2/3 - 1/3: 33,500 / 16,500 reviews) | 3 epochs, batch 16, lr 2e-5, max length 256 | F1 (macro) |
| **Named entity recognition** | CoNLL-2003 (PER, ORG, LOC, MISC in IOB format) | same as above; word labels aligned to the first sub-token | entity-level F1 (`seqeval`) |
| **Masked language modeling** | WikiText-2 (text grouped into 128-token chunks, dynamic masking) | 3 epochs, batch 4, lr 5e-5 | accuracy on masked tokens, pseudo-perplexity |
| **Statistics** | the 5 paired runs of each task | Wilcoxon signed-rank test | p-value |
| **Playground** | best checkpoint of each model, downloaded from Google Drive | re-evaluation and example predictions | all of the above |

## Results

Values printed in the notebook outputs (5 runs per model and task).

| Task | Metric | BERT (mean) | RoBERTa (mean) | Wilcoxon p |
|---|---|---|---|---|
| IMDb sentiment | F1 | 0.9287 ± 0.001 | **0.9414** ± 0.002 | 0.0625 |
| CoNLL-2003 NER | F1 | 0.9031 | **0.9203** | 0.0625 |
| WikiText-2 MLM | accuracy | 0.6488 | **0.6803** | 0.0625 |
| WikiText-2 MLM | perplexity (lower is better) | 5.95 | **4.80** | - |

RoBERTa beats BERT in every run of every task. The p-value is the same (0.0625) for all three tasks because with only
5 paired runs, all won by the same model, this is the smallest p-value the two-sided test can give: the gap is
consistent, but 5 seeds are too few to go below 0.05.

Best checkpoints, evaluated again in the playground section:

| Model | IMDb accuracy | IMDb F1 | NER F1 | MLM accuracy | MLM perplexity |
|---|---|---|---|---|---|
| BERT | 0.9293 | 0.9303 | 0.9055 | 0.6506 | 5.82 |
| RoBERTa | **0.9427** | **0.9436** | **0.9222** | **0.6837** | **4.70** |

## Figures

| Best checkpoints on the test set | MLM accuracy over the 5 runs (from the notebook) |
|---|---|
| ![Best checkpoints](docs/images/best_checkpoints.png) | ![MLM accuracy boxplot](docs/images/mlm_accuracy_boxplot.png) |

| GPU load during local fine-tuning (GTX 1070) | |
|---|---|
| ![GPU load, run 1](docs/images/gpu_load_1.jpg) | ![GPU load, run 2](docs/images/gpu_load_2.jpg) |

The two charts at the top and on the left were drawn from the numbers printed in the notebook; the boxplot and the GPU
screenshots come from the notebook itself. Moving to batch 16, max length 256 and no intra-epoch logging cut one IMDb
fine-tuning run from about 3 h to about 1.5 h with no loss in performance.

## Run it

The notebook is written for Google Colab. It downloads trained models and precomputed results from Google Drive with
`gdown`, so you can skip the long training steps. Run it top to bottom.

The training cells were run on a local GPU (they save to a local `SAVE_ROOT` folder); on Colab, jump to the playground
section, which is self-contained. The NER part needs `datasets==3.6.0` (newer versions can no longer load CoNLL-2003 this
way), so a runtime restart may be needed.

## Built with

PyTorch, Hugging Face `transformers`, `datasets` and `evaluate` (with `seqeval` for NER), SciPy for the Wilcoxon test,
pandas and matplotlib, `gdown` for the trained models.

## Credits

Project of the *Multimedia Information Retrieval* course, University of Pisa, academic year 2024/25, by Berti and
Jad Mahmoud.
