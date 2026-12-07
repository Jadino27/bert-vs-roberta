# BERT vs RoBERTa

Project of the *Multimedia Information Retrieval* course, University of Pisa (2024/25), by Berti and Jad Mahmoud.

[`bert_vs_roberta.ipynb`](bert_vs_roberta.ipynb) fine-tunes and compares BERT and RoBERTa on three tasks: sentiment classification (IMDb), named entity recognition (CoNLL-2003) and masked language modeling (WikiText-2), with a Wilcoxon test on the results and a playground to try the models.

The notebook is written for Google Colab. It downloads trained models and precomputed results from Google Drive with `gdown`, so you can skip the long training steps. Run it top to bottom.
