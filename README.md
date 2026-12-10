<div align="center">

<img src="readme_assets/kfupm-logo-tile.svg" alt="King Fahd University of Petroleum & Minerals (KFUPM)" height="46">

# Arabic Deepfake Text Detection

### Identifying Arabic AI-Generated Text on Social Media: Preprocessing Choices and Cross-Platform Generalization

Abdulaziz Alqahtani, Amal Sunba and Tarek Helmy<br>
King Fahd University of Petroleum & Minerals (KFUPM)

[![Paper](https://img.shields.io/badge/Paper-JURI%202026-2C5E65?style=for-the-badge&logo=doi&logoColor=white)](https://doi.org/10.64589/juri/231577) [![Project page](https://img.shields.io/badge/Project%20page-1f2328?style=for-the-badge&logo=github&logoColor=white)](https://pr-abdulaziz.github.io/Arabic-deepfake-detection/) [![Reproduce](https://img.shields.io/badge/Reproduce-d9822b?style=for-the-badge&logo=readthedocs&logoColor=white)](#setup)

[Publications](#publications) · [Method](#method-at-a-glance) · [Results](#results) · [Findings](#key-findings) · [Setup](#setup) · [Notebook guide](NOTEBOOK_GUIDE.md) · [Citation](#citation)

</div>

## Publications

<table>
  <tr>
    <td align="center" width="160">
      <img src="https://img.shields.io/badge/JURI-2026-2C5E65?style=for-the-badge" alt="JURI 2026"><br>
      <sub><b>Published</b></sub>
    </td>
    <td>
      <b>Identifying Arabic AI-Generated Text on Social Media: Preprocessing Choices and Cross-Platform Generalization</b><br>
      <i>Journal of Undergraduate Research International</i> 2(3B), 56–66 (2026) · <a href="https://doi.org/10.64589/juri/231577">doi:10.64589/juri/231577</a>
    </td>
  </tr>
  <tr>
    <td align="center">
      <img src="readme_assets/jait-logo-tile.png" alt="Journal of Advances in Information Technology (JAIT)" height="44"><br>
      <sub><b>Accepted · in production</b></sub>
    </td>
    <td>
      <b>Arabic Deepfake Text Detection on Social Media: Controlled Preprocessing and Cross-Platform Transferability</b><br>
      <i>Journal of Advances in Information Technology</i> · the extended version of the JURI study, with additional experiments, results and detail:
      <ul>
        <li><b>Experiments:</b> multilingual encoders (mBERT and XLM-R) as further baselines alongside the Arabic transformers.</li>
        <li><b>Results:</b> statistical tests of the preprocessing effects, with bootstrap confidence intervals.</li>
        <li><b>Information:</b> a fuller account of the experimental setup, scope and limitations.</li>
      </ul>
      Full details will be added here once it is published.
    </td>
  </tr>
</table>

## Overview

Large language models make it easy to produce fluent Arabic text written to mislead, and detection that works on one platform may not carry over to another. This project compares classical machine-learning, sequence and transformer models for telling human-written from AI-generated Arabic posts on **Twitter/X** and **YouTube**, treating text preprocessing as a controlled experimental variable. Each model is tested on its own platform (in-domain) and, without retraining, on the other one (cross-platform).

Here, **deepfake text** means AI-generated rewrites of real posts made with deceptive strategies. The classifiers predict human versus generated text; they do not verify whether a statement is true.

## Method at a glance

| Stage | What the study does |
| --- | --- |
| **Data** | Two previously built benchmarks pair authentic Arabic posts from Twitter/X and YouTube with AI-generated rewrites. Each rewrite applies one of six deception strategies: exaggeration, omission, contradiction, satirical tone, clickbait or mixed truths. |
| **Preprocessing views** | **Original:** the cleaned text with no further normalization (the baseline). **Manual:** removes URLs, mentions, hashtags, emojis, diacritics and Latin characters, and collapses repeated characters. **Deepfake-aware:** targeted normalization that keeps cues which may separate human and AI text: typed placeholders on Twitter/X, a more conservative treatment on YouTube. |
| **Models** | **Machine learning:** SVM, logistic regression and random forest on TF-IDF, Word2Vec-CBOW or FastText features. **Sequence:** LSTM and Bi-LSTM with random or static word embeddings. **Transformers:** fine-tuned AraBERTv2, MARBERTv2 and CAMeLBERT. |
| **Evaluation** | Macro-F1 on fixed held-out test sets, in-domain on each platform and cross-platform in both directions. |

Cross-platform evaluation applies a source-platform model to the other platform without retraining; the source pipeline's preprocessing and feature or tokenization configuration stays attached to that model. Platform, collection period and generator differ together, so these results do not isolate a causal platform effect.

## Results

Highest Macro-F1 among all evaluated models for each setting and preprocessing view, from Tables 4 and 8 of the [JURI article](https://doi.org/10.64589/juri/231577). **Bold** marks the best view in each row.

| Setting | Original | Manual | Deepfake-aware |
| --- | ---: | ---: | ---: |
| Twitter/X, in-domain | **0.9912** <sub>CAMeLBERT</sub> | 0.9625 <sub>MARBERTv2</sub> | 0.9869 <sub>MARBERTv2</sub> |
| YouTube, in-domain | **0.9409** <sub>MARBERTv2</sub> | 0.9354 <sub>MARBERTv2</sub> | 0.9369 <sub>MARBERTv2</sub> |
| Twitter/X → YouTube | 0.7461 <sub>CAMeLBERT</sub> | **0.8364** <sub>MARBERTv2</sub> | 0.7613 <sub>SVM + FastText</sub> |
| YouTube → Twitter/X | **0.9433** <sub>AraBERTv2</sub> | 0.9070 <sub>AraBERTv2</sub> | 0.9099 <sub>AraBERTv2</sub> |

Arrows mark cross-platform transfer: trained on the first platform, tested on the second. These are single-seed results, so close scores should not be read as stable rankings.

<details>
<summary><b>Family means by preprocessing view (in-domain)</b></summary>

Mean Macro-F1 across configurations in each model family. **Bold** identifies the highest mean within each row. Δ is the change from Original in **percentage points**, calculated before rounding; negative values indicate a reduction.

**Twitter/X**

| Model family (configurations) | Original | Manual | Manual Δ (pp) | Deepfake-aware | DF-aware Δ (pp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Machine learning (9) | **0.9581** | 0.9093 | −4.87 | 0.9548 | −0.33 |
| Sequence models (6) | **0.9757** | 0.9344 | −4.13 | 0.9736 | −0.21 |
| Arabic transformers (3) | **0.9906** | 0.9596 | −3.10 | 0.9857 | −0.48 |

**YouTube**

| Model family (configurations) | Original | Manual | Manual Δ (pp) | Deepfake-aware | DF-aware Δ (pp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Machine learning (9) | **0.8678** | 0.8587 | −0.91 | 0.8645 | −0.33 |
| Sequence models (6) | **0.8898** | 0.8826 | −0.72 | 0.8888 | −0.10 |
| Arabic transformers (3) | **0.9390** | 0.9303 | −0.88 | 0.9318 | −0.72 |

Original has the highest family mean in these experiments. Deepfake-aware preprocessing partly recovers the Manual-view reduction but does not exceed Original in the displayed means. These are averages across configurations, not best-model scores. No uncertainty intervals are supplied for these descriptive means; single-seed results do not measure training-run variability. See the [table provenance and exact aggregate values](readme_assets/README.md).

</details>

## Key findings

- **Transformers lead in-domain.** On both platforms, fine-tuned Arabic transformers scored highest, followed by sequence models and then classical machine learning. The best transformers significantly outperformed the strongest machine-learning and sequence baselines in the paper's family-level tests.
- **Lighter preprocessing was usually better in-domain.** Keeping the original text generally gave the best results. Aggressive manual normalization often removed signals that aided detection; deepfake-aware preprocessing reduced that loss but did not consistently beat the original text.
- **Transfer across platforms is much harder, and direction matters.** Cross-platform scores were consistently lower than in-domain scores, and transfer from YouTube to Twitter/X was more stable than the reverse. Manual preprocessing consistently helped Twitter/X → YouTube transfer, while the original view was generally more stable in the other direction.
- **Omissions and contradictions are the hardest deceptions.** Error analysis found these two categories the most difficult on both platforms; mixed truths were also challenging on YouTube.

**Scope.** The study covers two benchmark datasets, and each platform's generated texts came from a single LLM, so some patterns may reflect those generators rather than Arabic AI-generated text in general. All experiments use a single seed: sample-bootstrap intervals describe test-sample uncertainty, not training-run variability. There is no universally best preprocessing view; compare choices within the intended deployment setting.

## Preprocessing examples

<details>
<summary>Two synthetic Arabic examples under each view, produced by the actual platform functions</summary>

These are illustrations, not quotations from the restricted dataset or model predictions.

**Twitter/X**

| Preprocessing view | Example 1 | Example 2 |
| --- | --- | --- |
| Original | `عااااجل!!! شَاهِد العرض 2025 https://example.com @demo #تقنية AI 😊` | `إلى الجميع: هــذا جمييييل ١٢٣!!` |
| Manual | `عاجل. شاهد العرض 2025` | `الي الجميع هذا جميل ١٢٣.` |
| Deepfake-aware | `عااجل. شَاهِد العرض <NUMBER> <URL> <MENTION> <HASHTAG> <LATIN>` | `الي الجميع هذا جمييل <NUMBER>.` |

Manual preprocessing removes social-media elements and normalizes spelling. Twitter/X Deepfake-aware preprocessing replaces structural elements with typed markers and retains different surface cues.

**YouTube**

| Preprocessing view | Example 1 | Example 2 |
| --- | --- | --- |
| Original | `عااااجل!!! شَاهِد العرض 2025 https://example.com @demo #تقنية AI 😊` | `إلى الجميع: هــذا جمييييل ١٢٣!!` |
| Manual | `عاجل. شاهد العرض 2025` | `الي الجميع هذا جميل ١٢٣.` |
| Deepfake-aware | `عااجل. شاهد العرض <NUMBER>` | `إلى الجميع هذا جمييل <NUMBER>.` |

YouTube Deepfake-aware preprocessing uses a number marker while removing URLs, mentions, hashtags and Latin spans. Unlike Twitter/X, it omits explicit alef/yeh/hamza normalization.

Function locations and further explanation are in the [notebook guide](NOTEBOOK_GUIDE.md#preprocessing-examples-from-the-actual-functions).

</details>

## Repository guide

See the [detailed notebook guide](NOTEBOOK_GUIDE.md) for all 290 code-cell locations, stage explanations, and synthetic Arabic examples processed by the actual platform functions.

| File or directory | Purpose |
| --- | --- |
| `Arabic_Deepfake_Detection_Twitter.ipynb` | Main Twitter/X training and evaluation pipeline |
| `Arabic_Deepfake_Detection_Youtube.ipynb` | Main YouTube training and evaluation pipeline |
| `Arabic_Deepfake_Detection_Multilingual.ipynb` | Supplementary mBERT and XLM-R experiments (extended version) |
| `EDA.ipynb` | Dataset exploration; inspect paths before running |
| `evaluation_ml_dl.ipynb` | Artifact-based machine-learning and sequence-model evaluation |
| `evaluation_transformers.ipynb` | Artifact-based transformer evaluation |
| `hypothesis_testing_analysis.py` | Statistical analysis; writes its report under `Output/hypothesis_tests/` |
| `generate_misclassification_analysis_artifacts.py` | Error-analysis artifacts |
| `generate_reviewer_response.py` | Additional metrics and training/cost summaries from local outputs |
| `*_helpers.py` | Shared plotting and error-analysis functions |
| `site/` | Source of the project page |

`Dataset/` and `Output/` are local working directories and are not distributed. The evaluation notebooks embed their helper code.

## Setup

Run commands from the repository root. Create a separate environment:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Install a PyTorch build appropriate for your machine using the [official installation guide](https://pytorch.org/get-started/locally/), then install the notebook and analysis dependencies:

```powershell
python -m pip install jupyterlab ipykernel nbformat nbclient numpy pandas scipy scikit-learn matplotlib seaborn gensim transformers datasets accelerate sentencepiece emoji joblib openpyxl Pillow plotly
python -m ipykernel install --user --name arabic-deepfake --display-name "Arabic Deepfake"
jupyter lab
```

Select the **Arabic Deepfake** kernel. Transformer training benefits from a compatible GPU and requires access to the relevant pretrained model files. Dependencies are not pinned to a validated lockfile; this is a starting environment, not a guarantee of bit-for-bit reproduction. Record the package versions and hardware used for each run.

## Data preparation and access

The experiments reuse platform-specific subsets of ArabiDeepfake. Raw text, split files, trained weights, and prediction-level exports are not distributed here. Data access is subject to the dataset's permissions and privacy safeguards; the repository license does not grant access to restricted data.

With authorized data access, place the existing split files in this layout:

```text
Dataset/
  Twitter_data/Twitter_data/splits_rebuilt_v4/
    train_with_meta.csv
    val_with_meta.csv
    test_with_meta.csv
  Youtube_data/Youtube_data/splits_rebuilt/
    train_with_meta.csv
    val_with_meta.csv
    test_with_meta.csv
```

The core columns are `text` and `label`, with **0 = generated** and **1 = human**. Metadata includes `dialect`, `deception_type`, and the platform's domain field (`field` for Twitter/X; `sector` for YouTube). Preserve the original split and metadata rather than generating a new random split.

The expected final experimental partitions are:

| Platform | Training | Validation | Test | Total |
| --- | ---: | ---: | ---: | ---: |
| Twitter/X | 19,800 | 5,657 | 2,829 | 28,286 |
| YouTube, after test-overlap removal | 15,846 | 2,265 | 5,654 | 23,765 |

The YouTube source split files contain 28,272 records before overlap removal. Removing 3,944 training and 563 validation records whose whitespace-normalized text occurs in the test partition yields 23,765 records; the test partition is unchanged. Do not confuse pre-removal corpus counts with final experimental counts. Exact-text removal does not establish separation of human texts from their generated counterparts when source-generation links are unavailable.

## Running the experiments

1. Review the configuration and data-loading cells. Confirm the project root, input paths, output destinations, labels, and leakage-audit counts before training. Fit learned preprocessing and features on training data only.
2. Optionally run `EDA.ipynb` to inspect the authorized local data. Its outputs may contain text samples and should remain private.
3. Run the Twitter/X and YouTube training notebooks separately. Each contains multiple model and preprocessing configurations; a full run is computationally substantial. Keep saved artifacts and metadata from the same run together under `Output/`.
4. For supplementary multilingual experiments, use `Arabic_Deepfake_Detection_Multilingual.ipynb`. Outside Google Colab, skip the final two Google Drive export cells. Its results are in-domain comparisons, not additional cross-platform experiments.
5. After the required training artifacts exist, run `evaluation_ml_dl.ipynb` and `evaluation_transformers.ipynb`. These are independent analyses of existing artifacts, not substitutes for training. Their helper source is embedded, so no extra support folder is needed. Open each notebook from the repository root and run its cells in order.
6. If needed, run the standalone statistical and error-analysis scripts after checking their expected artifact paths:

```powershell
python hypothesis_testing_analysis.py
python generate_misclassification_analysis_artifacts.py
```

Do not overwrite an established experiment run with a differently configured run. Retain its configuration, seed, package versions, predictions, and split provenance for comparison. The statistical script writes a Markdown results report, `Output/hypothesis_tests/results_and_analysis.ipynb`, rather than an additional executable pipeline.

## Citation

If you use this code or build on these results, please cite the published article. GitHub's **Cite this repository** button reads [CITATION.cff](CITATION.cff).

```bibtex
@article{alqahtani2026identifying,
  title   = {Identifying {Arabic} {AI}-Generated Text on Social Media: Preprocessing
             Choices and Cross-Platform Generalization},
  author  = {Alqahtani, Abdulaziz Hadi and Sunba, Amal Anas and Helmy, Tarek},
  journal = {Journal of Undergraduate Research International},
  volume  = {2},
  number  = {3B},
  pages   = {56--66},
  year    = {2026},
  doi     = {10.64589/juri/231577}
}
```

The extended JAIT article will be added here once it is published.

## License and copyright

Copyright © 2026 Abdulaziz Alqahtani, Amal Sunba and Tarek Helmy. All rights reserved.

The authors' own work in this repository (the research code and notebooks, and the project page under `site/`) may not be copied, redistributed or republished without written permission. Viewing and forking on GitHub under GitHub's Terms of Service, citing the work, and uses permitted by law such as fair use remain allowed. See [LICENSE](LICENSE) for the full terms and how to request permission.

The published articles are not covered: the JURI article is published under an exclusive license by KFUPM, and the extended JAIT article is subject to that journal's terms. Third-party material keeps its own terms; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The KFUPM, JAIT and Hugging Face logos are trademarks of their owners, used only for identification. Dataset access and third-party model licenses are separate.

> Earlier commits of this repository carried an MIT license. Copies obtained under those terms are unaffected; this notice applies going forward.
