# Multilingual Sarcasm Detection via Translated MUStARD

**ML3 Final Project / EMNLP-Style Paper**

> Can a model trained on English sarcasm detect sarcasm in other languages? This project investigates cross-lingual sarcasm detection using human-translated and re-annotated versions of the MUStARD dataset across four target languages.

---

## Overview

This project extends the [MUStARD dataset](https://github.com/soujanyaporia/MUStARD) (Castro et al., 2019) — a text-only, TV dialogue-based sarcasm benchmark — to four target languages: **Tagalog, Spanish, Vietnamese, and German**. Each translated utterance was re-annotated for sarcasm by human raters, enabling analysis of *sarcasm shift* (cases where sarcasm is lost or gained in translation) and systematic evaluation of cross-lingual transfer.

---

## Research Questions

| RQ | Question |
|---|---|
| Preliminary | To what extent do target-language sarcasm labels agree with the original English labels? (Label shift analysis) |
| RQ1 | How well do models trained on English sarcasm generalize to target-language sarcasm? |
| RQ2 | Does target-language fine-tuning outperform English-only transfer? |
| RQ3 | How does gradually increasing target-language training data affect performance? (Language mixture experiments) |
| RQ4 | How much does conversational context contribute vs. utterance-only? |
| RQ5 | How do classical ML, multilingual transformers, language-specific transformers, and GPT-4o-as-judge compare? |

---

## Dataset

Source: MUStARD (Castro et al., 2019) — 690 balanced utterances from TV sitcoms (The Big Bang Theory, Friends, The Golden Girls).

**Text-only modality** was used to isolate the effect of translation, free from audio, expression, and visual noise.

| Language | File | Label Column |
|---|---|---|
| English | `English_MS.xlsx` | `original_en_label` |
| Tagalog | `Tagalog.xlsx` | `sarcasm_tl` |
| Spanish | `Spanish.xlsx` | `sarcasm_es` |
| Vietnamese | `Vietnamese.xlsx` | `sarcasm_vi` |
| German | `German.xlsx` | `sarcasm_de` |

**Split:** 70 / 15 / 15 train-validation-test by original sample ID (stratified, no cross-language leakage).

---

## Models

### Classical Baselines
| Model | ID |
|---|---|
| TF-IDF + Logistic Regression | `tfidf_logreg` |
| TF-IDF + Linear SVM | `tfidf_svm` |

### Multilingual Transformers
| Model | HuggingFace ID |
|---|---|
| mBERT | `bert-base-multilingual-cased` |
| XLM-R | `xlm-roberta-base` |

### Language-Specific Transformers
| Language | Model | HuggingFace ID | Citation |
|---|---|---|---|
| Tagalog | RoBERTa-Tagalog | `jcblaise/roberta-tagalog-base` | Cruz & Cheng (2022) |
| Spanish | BETO | `dccuchile/bert-base-spanish-wwm-cased` | Cañete et al. (2020) |
| Vietnamese | PhoBERT | `vinai/phobert-base` | Nguyen & Nguyen (2020) |
| German | GBERT | `bert-base-german-cased` | Chan et al. (2020) |

### LLM-as-Judge
- **GPT-4o** (zero-shot classification, no fine-tuning)

---

## Experiment Groups

| Group | Description |
|---|---|
| `RQ1_crosslingual` | EN → target language (pure transfer) |
| `RQ2_monolingual_vs_crosslingual` | EN→EN and XX→XX monolingual baselines vs. cross-lingual |
| `RQ3_mixture` | EN + target language mixtures (0%, 10%, 25%, 50%, 75%, 90%, 100% target) |
| `RQ3b_language_specific` | Language-specific models with mixture experiments |
| `RQ4_context_ablation` | Utterance-only vs. context-only vs. context+utterance |
| `RQ5_model_comparison` | Full model comparison across all families |

---

## Key Findings

- **Sarcasm shift is real:** Labels change significantly after translation — sarcasm is both lost and gained across all four languages.
- **Cross-lingual transfer drops ~8 macro-F1 points** uniformly across all target languages (EN→XX vs. XX→XX).
- **50% language mix beats monolingual baselines** — mixing English and target-language training data surpasses Castro et al.'s (2019) baseline of 0.598.
- **GPT-4o outperforms fine-tuned mBERT** across all target languages, but at significant ongoing inference cost.
- **German is the hardest target for mBERT** (0.544 at 100% German) — language-specific GBERT recovers to 0.641, confirming the bottleneck is mBERT's German representation, not the dataset.

---

## Setup

### Requirements

```bash
pip install transformers accelerate openpyxl scikit-learn scipy sentencepiece tiktoken protobuf sacremoses torch
```

### Running the Notebook

1. Mount Google Drive (Colab) or adjust `PATHS` in **Section 2 (Configuration)** to your local file paths.
2. Set `SMOKE_TEST = True` for a quick sanity check (10 samples, 1 seed).
3. Set `SMOKE_TEST = False` for the full run (10 seeds).
4. Run all cells in order.

### Configuration (`Section 2`)

```python
SMOKE_TEST = False          # True for fast testing
SEEDS = [13, 21, 42, 87, 101, 123, 202, 303, 404, 505]
MAX_LENGTH = 192
BATCH_SIZE = 8
NUM_EPOCHS = 3
LEARNING_RATE = 2e-5
```

---

## Output Files

All results are saved to `SAVE_DIR` (default: `/content/drive/MyDrive/MSDS/sarcasm/0604/results/`).

| File | Description |
|---|---|
| `results_df_{tag}.csv` | Per-run metrics (macro-F1, accuracy, precision, recall) |
| `predictions_df_{tag}.csv` | Per-sample predictions for confusion matrix analysis |
| `results_df_final_combined.csv` | All RQ checkpoints merged |
| `summary_with_ci.csv` | Mean macro-F1 with 95% confidence intervals across seeds |
| `ci_df.csv` | Raw CI computation table |

Checkpoints are saved after each RQ: `after_rq1`, `after_rq2`, `after_rq3_all_languages`, `after_rq3b_language_specific_all_languages`, `after_rq4_all_languages`, `after_rq5`.

---

## Metrics

- **Primary:** Macro-F1 (equal weight to sarcastic and non-sarcastic classes)
- **Secondary:** Accuracy, sarcasm-class precision/recall
- **Significance:** 95% confidence intervals over 10 random seeds using t-distribution

---

## Citation

If you use this dataset or pipeline, please also cite the original MUStARD dataset:

```bibtex
@inproceedings{mustard,
  title     = {Towards Multimodal Sarcasm Detection (An Obviously Perfect Paper)},
  author    = {Castro, Santiago and Hazarika, Devamanyu and Pérez-Rosas, Verónica
               and Zimmermann, Roger and Mihalcea, Rada and Poria, Soujanya},
  booktitle = {Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics},
  pages     = {4619--4629},
  year      = {2019}
}
```

---

## References

- Castro et al. (2019) — MUStARD dataset. ACL 2019.
- Devlin et al. (2019) — BERT. NAACL 2019.
- Liu et al. (2019) — RoBERTa. arXiv:1907.11692.
- Conneau et al. (2020) — XLM-R. ACL 2020.
- Cruz & Cheng (2022) — RoBERTa-Tagalog. LREC 2022.
- Cañete et al. (2020) — BETO. PML4DC @ ICLR 2020.
- Nguyen & Nguyen (2020) — PhoBERT. Findings of EMNLP 2020.
- Chan, Schweter & Möller (2020) — GBERT. COLING 2020.
