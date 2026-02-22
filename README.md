# Bulgarian Focus Group Transcript Classifier

Classifies Bulgarian-language focus group interview excerpts about a digital camera
into one of **8 product feedback categories**, using the
[spacy-pipeline-bg](https://github.com/melaniab/spacy-pipeline-bg) NLP pipeline
for preprocessing and a hybrid keyword + TF-IDF/ML classifier.

## Categories

| # | Category |
|---|----------|
| 0 | Functional/Quality Feedback |
| 1 | Design and Appearance |
| 2 | Usability and User Experience (UX) |
| 3 | Price and Value Perception |
| 4 | Customer Support and Service |
| 5 | Feature Requests and Suggestions |
| 6 | Brand Perception and Reputation |
| 7 | Packaging and Delivery |

## Architecture

```
Raw Bulgarian text
       │
       ▼
┌──────────────────────────────────────────────────┐
│          spacy-pipeline-bg  (bg_bg model)         │
│  tokenisation → lemmatisation → POS tagging       │
│  stopword removal → content-word extraction       │
└─────────────────────┬────────────────────────────┘
                      │
          ┌───────────┴──────────────┐
          ▼                          ▼
  Keyword Scorer              TF-IDF + LogReg
  (Bulgarian keyword           (trained on all
   dict per category,           50 labelled
   lemma-aware)                 transcripts)
          │                          │
          └──────────┬───────────────┘
                     ▼
             Weighted Ensemble
             (55% keyword + 45% TF-IDF)
                     │
                     ▼
           Predicted Category
```

## Setup

### 1. Python version

Python **3.8.18** is required. Python 3.8.20 has a pydantic compatibility bug
with spaCy 3.3 that prevents the pipeline from loading.

If you use [pyenv](https://github.com/pyenv/pyenv):

```bash
pyenv install 3.8.18
pyenv local 3.8.18
```

### 2. Create and activate a virtual environment

```bash
python -m venv venv
source venv/bin/activate  # on Windows: venv\Scripts\activate
```

### 3. Install Python dependencies

```bash
pip install wheel  # required for clean package installation
pip install -r requirements.txt
```

> **Note:** `requirements.txt` pins `pydantic==1.7.4`. Do not upgrade pydantic —
> spaCy 3.3.1 requires `<1.9.0` and versions 1.8.x have a bug on Python 3.8.

### 4. Install the Bulgarian spaCy pipeline

The model weights are hosted on HuggingFace (via Git LFS) and the language
components are in a separate GitHub repo. Both are needed.

**First, install git-lfs** (required to download the model files):

```bash
# macOS
brew install git-lfs
git lfs install
```

**Then clone both repos and package the model:**

```bash
# GitHub repo — contains language_components (tokeniser, custom classes)
git clone https://github.com/melaniab/spacy-pipeline-bg

# HuggingFace repo — contains the actual trained model weights (~550 MB)
git clone https://huggingface.co/melaniab/spacy-pipeline-bg hf-models

# Package the model (run from this directory)
python -m spacy package hf-models/models_v3.3/model-best/ packages \
  --name bg \
  --version 1.0.0 \
  --code spacy-pipeline-bg/language_components/custom_bg_lang.py

# Install the packaged model
pip install packages/bg_bg-1.0.0/dist/bg_bg-1.0.0.tar.gz
```

> **Note:** If you skip this step the classifier will still work, falling back
> to basic Cyrillic tokenisation without lemmatisation. Classification quality
> will be slightly lower but still functional.

### 5. (Optional) FastText word vectors

For vector-based similarity features download the Bulgarian FastText vectors:

```bash
wget https://dl.fbaipublicfiles.com/fasttext/vectors-wiki/wiki.bg.vec
# Place in spacy-pipeline-bg/vectors/
```

## Usage

### Classify all 50 transcripts (batch mode)

```bash
python classifier.py
```

### Verbose mode – shows preview + top scores per transcript

```bash
python classifier.py --verbose
```

### Save results to JSON

```bash
python classifier.py --output results.json
```

### Classify your own JSON file

JSON must be an array of objects with at least a `"transcript"` key.
Optional keys: `"id"`, `"label"` (true label for evaluation).

```bash
python classifier.py --input my_transcripts.json
```

### Classify a single text string

```bash
python classifier.py --text "Дизайнът на фотоапарата е много елегантен и модерен."
```

## Data

`transcripts.json` contains 50 hand-crafted Bulgarian focus group excerpts
(~6–7 per category), each structured as a moderator/participant dialogue about
a digital camera product. All transcripts carry ground-truth labels so you can
evaluate classifier accuracy directly.

## How the classifier works

1. **Preprocessing (spacy-pipeline-bg)**
   The `bg_bg` spaCy model tokenises, lemmatises, and POS-tags each transcript.
   Only content words (NOUN, VERB, ADJ, ADV, PROPN) that are not stopwords are
   kept for classification.

2. **Keyword Scorer**
   Each category has a hand-crafted dictionary of Bulgarian keywords (base/lemma
   forms) with individual weights. Multi-word phrases receive a 1.5× bonus.
   Raw scores are softmax-normalised into a probability-like distribution.

3. **TF-IDF + Logistic Regression**
   Lemmatised text is vectorised with a (1,2)-gram TF-IDF and fed into a
   balanced multinomial Logistic Regression. The model is trained on all 50
   labelled transcripts and evaluated via 5-fold stratified cross-validation.

4. **Ensemble**
   Final prediction = 0.55 × keyword_score + 0.45 × TF-IDF_probability.
   Falls back to keyword-only if scikit-learn is not installed.
