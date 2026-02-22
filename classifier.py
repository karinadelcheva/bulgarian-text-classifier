"""
Bulgarian Focus Group Transcript Classifier
============================================
Uses the spacy-pipeline-bg NLP pipeline (https://github.com/melaniab/spacy-pipeline-bg)
for Bulgarian text preprocessing (tokenization, lemmatization, POS tagging, stopword
removal) and then applies a hybrid classification strategy:

  1. Keyword-scoring classifier (primary, language-aware via lemmatization)
  2. TF-IDF + Logistic Regression classifier (secondary, ML-based)
  3. Ensemble vote to decide the final label

Categories:
  0 - Functional/Quality Feedback
  1 - Design and Appearance
  2 - Usability and User Experience (UX)
  3 - Price and Value Perception
  4 - Customer Support and Service
  5 - Feature Requests and Suggestions
  6 - Brand Perception and Reputation
  7 - Packaging and Delivery

Usage:
  python classifier.py                     # classify all transcripts, print report
  python classifier.py --input custom.json # classify a custom JSON file
  python classifier.py --text "Текст..."   # classify a single raw string

Setup (one-time):
  See README.md for spacy-pipeline-bg installation steps.
"""

from __future__ import annotations

import argparse
import json
import sys
import re
from pathlib import Path
from collections import defaultdict, Counter

# ─── Optional ML imports (graceful fallback if not installed) ──────────────────
try:
    import numpy as np
    NUMPY_AVAILABLE = True
except ImportError:
    NUMPY_AVAILABLE = False
    print("⚠  numpy not found – TF-IDF classifier disabled. pip install numpy")

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import LinearSVC
    from sklearn.model_selection import cross_val_score, StratifiedKFold
    from sklearn.metrics import classification_report, confusion_matrix
    from sklearn.pipeline import Pipeline
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    print("⚠  scikit-learn not found – ML classifier disabled. pip install scikit-learn")

# ─── spaCy / spacy-pipeline-bg (optional, graceful fallback) ──────────────────
SPACY_PIPELINE_LOADED = False
nlp = None

def _load_spacy_pipeline():
    """
    Attempts to load the spacy-pipeline-bg model (bg_bg).
    Falls back through several options:
      1. bg_bg (packaged model from spacy-pipeline-bg)
      2. xx (multilingual blank model)
      3. Pure Python tokenizer
    """
    global nlp, SPACY_PIPELINE_LOADED

    try:
        import spacy

        # --- Option 1: fully installed spacy-pipeline-bg model ---
        try:
            # Optionally add repo to path so language_components is importable
            repo_path = Path(__file__).parent / "spacy-pipeline-bg"
            if repo_path.exists():
                sys.path.insert(0, str(repo_path))
                from language_components.custom_tokenizer import custom_tokenizer
                nlp = spacy.load("bg_bg")
                nlp.tokenizer = custom_tokenizer(nlp)
                SPACY_PIPELINE_LOADED = True
                print("✓ spacy-pipeline-bg (bg_bg) loaded successfully")
                return
        except Exception as e:
            print(f"  ℹ Could not load bg_bg model: {e}")

        # --- Option 2: multilingual blank model (tokenisation only) ---
        try:
            nlp = spacy.blank("xx")
            print("⚠  Using spaCy blank multilingual model (no lemmatisation/POS)")
            return
        except Exception:
            pass

    except ImportError:
        pass

    print("⚠  spaCy not available – using built-in tokenizer")


_load_spacy_pipeline()


# ══════════════════════════════════════════════════════════════════════════════
# CATEGORY DEFINITIONS
# ══════════════════════════════════════════════════════════════════════════════

CATEGORIES = [
    "Functional/Quality Feedback",
    "Design and Appearance",
    "Usability and User Experience (UX)",
    "Price and Value Perception",
    "Customer Support and Service",
    "Feature Requests and Suggestions",
    "Brand Perception and Reputation",
    "Packaging and Delivery",
]

CATEGORY_COLORS = {
    "Functional/Quality Feedback":          "\033[94m",   # blue
    "Design and Appearance":                "\033[95m",   # magenta
    "Usability and User Experience (UX)":   "\033[96m",   # cyan
    "Price and Value Perception":           "\033[93m",   # yellow
    "Customer Support and Service":         "\033[92m",   # green
    "Feature Requests and Suggestions":     "\033[91m",   # red
    "Brand Perception and Reputation":      "\033[33m",   # orange
    "Packaging and Delivery":               "\033[35m",   # purple
}
RESET = "\033[0m"
BOLD  = "\033[1m"


# ══════════════════════════════════════════════════════════════════════════════
# KEYWORD DICTIONARIES  (Bulgarian, base/lemma forms where possible)
# ══════════════════════════════════════════════════════════════════════════════
# Each entry is (keyword, weight).  Higher weight = stronger signal.

KEYWORD_DICT = {
    "Functional/Quality Feedback": [
        # performance / quality positives
        ("работи", 2), ("работа", 2), ("качество", 3), ("производителност", 3),
        ("перфектно", 2), ("надеждно", 2), ("надеждност", 2), ("издържа", 2),
        ("издръжлив", 2), ("остър", 2), ("резолюция", 2), ("автофокус", 3),
        ("стабилизация", 2), ("бърз", 1), ("бързо", 1), ("прецизен", 2),
        ("четкост", 2), ("яснота", 2), ("видео", 1), ("4k", 2),
        # performance / quality negatives
        ("дефект", 3), ("бъг", 3), ("проблем", 2), ("повреда", 2),
        ("повреден", 2), ("счупен", 2), ("замръзва", 3), ("бавен", 2),
        ("бавно", 2), ("прегрява", 3), ("шум", 2), ("зърнест", 2),
        ("зрна", 2), ("размазан", 2), ("грешка", 2), ("пукнатина", 2),
        ("залепва", 2), ("неизползваем", 3), ("неработещ", 3),
        ("батерия", 2), ("зареждане", 1), ("издръжливост", 2),
        ("микрофон", 1), ("екран", 1), ("затвор", 2),
    ],
    "Design and Appearance": [
        ("дизайн", 4), ("дизайнът", 4), ("изглежда", 3), ("вид", 2),
        ("облик", 2), ("форма", 2), ("цвят", 2), ("цветова", 2),
        ("естетика", 3), ("красив", 3), ("красива", 3), ("елегантен", 3),
        ("елегантна", 3), ("модерен", 2), ("модерна", 2), ("стилен", 2),
        ("пластмаса", 3), ("пластмасов", 3), ("евтин вид", 3),
        ("евтино", 2), ("металик", 2), ("метален", 2), ("матов", 2),
        ("лъскав", 2), ("блестящ", 2), ("корпус", 2), ("материал", 2),
        ("ергономия", 3), ("ергономичен", 3), ("дръжка", 2), ("grip", 2),
        ("компактен", 2), ("масивен", 2), ("голям", 1), ("малък", 1),
        ("опаковка", 1), ("минималистичен", 2), ("луксозен", 2),
        ("премиум", 2), ("сребрист", 2), ("черен", 1), ("бял", 1),
        ("ретро", 2), ("винтидж", 2), ("кожен", 2), ("текстура", 2),
    ],
    "Usability and User Experience (UX)": [
        ("меню", 3), ("менюто", 3), ("навигация", 3), ("интерфейс", 4),
        ("интуитивен", 3), ("лесен", 3), ("лесно", 3), ("удобен", 3),
        ("удобно", 3), ("трудно", 2), ("труден", 2), ("объркващ", 3),
        ("сложен", 2), ("тъчскрийн", 4), ("докосване", 2), ("жест", 2),
        ("пинч", 2), ("wi-fi", 2), ("bluetooth", 2), ("приложение", 2),
        ("app", 2), ("свързване", 2), ("прехвърляне", 2), ("синхрон", 2),
        ("бутон", 2), ("диск", 2), ("селектор", 2), ("режим", 2),
        ("настройка", 2), ("начинаещ", 2), ("автоматичен", 2),
        ("ергономичен", 1), ("пръст", 1), ("достъп", 2), ("ощипване", 2),
        ("управление", 2), ("реакция", 2), ("забавяне", 2), ("lag", 2),
        ("потребител", 2), ("ползване", 2), ("употреба", 2),
    ],
    "Price and Value Perception": [
        ("цена", 4), ("цената", 4), ("скъп", 3), ("скъпа", 3),
        ("евтин", 3), ("евтино", 2), ("стойност", 3), ("пари", 3),
        ("струва", 2), ("струват", 2), ("оправдан", 3), ("изгоден", 3),
        ("промоция", 3), ("намаление", 3), ("отстъпка", 3), ("сделка", 3),
        ("ценова", 3), ("купувам", 1), ("покупка", 1), ("платих", 2),
        ("плащам", 2), ("лев", 2), ("лева", 2), ("бюджет", 2),
        ("разсрочено", 3), ("инвестиция", 2), ("съотношение", 2),
        ("разочарован", 1), ("чувствам се измамен", 3), ("конкурент", 1),
        ("сравнявам", 1), ("пазар", 1), ("аксесоар", 1), ("допълнителен", 1),
    ],
    "Customer Support and Service": [
        ("поддръжка", 4), ("обслужване", 4), ("сервиз", 4),
        ("гаранция", 4), ("гаранционен", 4), ("ремонт", 3),
        ("сервизен", 3), ("техник", 3), ("оператор", 2), ("персонал", 2),
        ("служител", 2), ("обади", 2), ("обаждане", 2), ("телефон", 2),
        ("имейл", 2), ("чат", 2), ("отговор", 2), ("реакция", 2),
        ("реагира", 2), ("изчакване", 2), ("бавен отговор", 3),
        ("рекламация", 3), ("жалба", 3), ("оплакване", 3),
        ("прехвърля", 2), ("отдел", 2), ("магазин", 1), ("компетентен", 2),
        ("учтив", 2), ("коректен", 2), ("честен", 2), ("помага", 2),
        ("разписка", 2), ("сms", 2),
    ],
    "Feature Requests and Suggestions": [
        ("искам", 3), ("желая", 3), ("добавяне", 3), ("добави", 3),
        ("добавят", 3), ("предложение", 3), ("предлагам", 3),
        ("препоръка", 2), ("би трябвало", 3), ("трябва да", 2),
        ("подобряване", 3), ("подобрение", 3), ("нова функция", 4),
        ("функция", 2), ("следващ модел", 3), ("следващата версия", 3),
        ("обновяване", 2), ("липсва", 3), ("липсват", 3), ("нямам", 2),
        ("нощен режим", 3), ("gps", 3), ("4k 60", 3), ("raw", 2),
        ("heif", 2), ("log профил", 3), ("защита от влага", 3),
        ("weather sealing", 3), ("бистра", 1), ("надграждане", 2),
        ("готов съм да платя", 3), ("бих искал", 3),
    ],
    "Brand Perception and Reputation": [
        ("марка", 4), ("марката", 4), ("бранд", 4), ("sony", 3),
        ("canon", 3), ("nikon", 3), ("fujifilm", 3), ("leica", 3),
        ("panasonic", 2), ("olympus", 2), ("репутация", 3), ("доверие", 3),
        ("доверявам", 3), ("лоялност", 3), ("лоялен", 3), ("история", 2),
        ("традиция", 2), ("иновация", 2), ("качество на марката", 3),
        ("имидж", 3), ("престиж", 3), ("философия", 2), ("стил", 1),
        ("японски", 2), ("китайски", 2), ("производство", 1),
        ("корпоративен", 2), ("стратегия", 2), ("конкурент", 1),
        ("разочарован от марката", 4), ("горд", 2), ("произведение", 2),
        ("наследство", 2), ("фамилия", 1),
    ],
    "Packaging and Delivery": [
        ("доставка", 4), ("доставката", 4), ("опаковка", 4), ("опаковката", 4),
        ("кутия", 3), ("кутията", 3), ("транспорт", 3), ("куриер", 3),
        ("пристигна", 2), ("изпращане", 2), ("получаване", 2),
        ("смачкан", 3), ("повреден при", 3), ("разпакетиране", 2),
        ("разопаковам", 2), ("пяна", 2), ("вложка", 2), ("картон", 2),
        ("рециклиран", 3), ("рециклируем", 3), ("еко", 2), ("екологичен", 3),
        ("закъснение", 3), ("закъсня", 3), ("бавна доставка", 3),
        ("бърза доставка", 3), ("пропуснат", 2), ("липсващ", 2),
        ("съдържание", 1), ("аксесоар", 1), ("зарядно", 1),
        ("ден бизнес", 2), ("работни дни", 2),
    ],
}


# ══════════════════════════════════════════════════════════════════════════════
# TEXT PREPROCESSING
# ══════════════════════════════════════════════════════════════════════════════

# Bulgarian stopwords (subset – the full list lives in the spacy-pipeline-bg repo)
BG_STOPWORDS = {
    "и", "в", "на", "с", "за", "от", "да", "се", "не", "но", "по",
    "е", "като", "или", "при", "до", "след", "ако", "то", "му", "си",
    "ми", "го", "ги", "им", "ни", "ви", "те", "ме", "него", "него",
    "тя", "той", "те", "ние", "вие", "аз", "нея", "нас", "вас", "тях",
    "който", "която", "което", "които", "че", "когато", "защото", "обаче",
    "дори", "само", "може", "ще", "бе", "би", "ли", "вече", "още", "много",
    "малко", "някои", "всяка", "всеки", "всичко", "нещо", "никой",
    "никога", "винаги", "как", "какво", "кога", "защо", "колко",
}


def preprocess(text: str) -> tuple[list[str], list[str]]:
    """
    Returns (tokens, lemmas) for the given text using the best available method.

    Priority:
      1. spacy-pipeline-bg (bg_bg) – full lemmatisation + POS filtering
      2. spaCy blank multilingual – basic tokenisation only
      3. Regex fallback – Cyrillic word splitting
    """
    if nlp is not None:
        doc = nlp(text)

        if SPACY_PIPELINE_LOADED:
            # Full pipeline: filter by POS, remove stopwords and punctuation
            keep_pos = {"NOUN", "VERB", "ADJ", "ADV", "PROPN"}
            tokens = []
            lemmas = []
            for token in doc:
                if (
                    not token.is_stop
                    and not token.is_punct
                    and not token.is_space
                    and token.pos_ in keep_pos
                ):
                    tokens.append(token.text.lower())
                    lemmas.append(token.lemma_.lower())
            return tokens, lemmas
        else:
            # Blank model: basic tokenisation, no lemmas
            tokens = [
                t.text.lower()
                for t in doc
                if not t.is_punct and not t.is_space
                and t.text.lower() not in BG_STOPWORDS
            ]
            return tokens, tokens  # lemmas = tokens as fallback

    # Pure Python fallback
    raw_tokens = re.findall(r"[а-яёА-ЯЁa-zA-Z0-9]+", text.lower())
    tokens = [t for t in raw_tokens if t not in BG_STOPWORDS and len(t) > 1]
    return tokens, tokens


# ══════════════════════════════════════════════════════════════════════════════
# KEYWORD-BASED CLASSIFIER
# ══════════════════════════════════════════════════════════════════════════════

def score_keyword(text_lower: str, tokens: list[str], lemmas: list[str]) -> dict:
    """
    Scores the text against each category's keyword dictionary.
    Matching strategy (in decreasing priority):
      1. Multi-word phrase match in raw lowercased text
      2. Single-word match in lemmas
      3. Single-word match in raw tokens
    Returns a dict {category: score}.
    """
    scores = {cat: 0.0 for cat in CATEGORIES}

    for cat, kw_list in KEYWORD_DICT.items():
        for kw, weight in kw_list:
            if " " in kw:
                # Multi-word phrase: search in continuous text
                if kw in text_lower:
                    scores[cat] += weight * 1.5   # phrase bonus
            else:
                if kw in lemmas:
                    scores[cat] += weight
                elif kw in tokens:
                    scores[cat] += weight * 0.8   # slight penalty for non-lemma
    return scores


def keyword_classify(text: str) -> tuple[str, dict]:
    """Returns (predicted_category, score_dict)."""
    text_lower = text.lower()
    tokens, lemmas = preprocess(text)
    scores = score_keyword(text_lower, tokens, lemmas)
    predicted = max(scores, key=scores.get)
    return predicted, scores


# ══════════════════════════════════════════════════════════════════════════════
# TF-IDF + ML CLASSIFIER
# ══════════════════════════════════════════════════════════════════════════════

class TfidfClassifier:
    """
    TF-IDF vectoriser + Logistic Regression trained on lemmatised text.
    Falls back gracefully if scikit-learn / numpy are not installed.
    """

    def __init__(self):
        self.pipeline = None
        self.trained = False

    def _lemmatised_text(self, text: str) -> str:
        _, lemmas = preprocess(text)
        return " ".join(lemmas)

    def train(self, texts: list[str], labels: list[str]):
        if not SKLEARN_AVAILABLE:
            return

        processed = [self._lemmatised_text(t) for t in texts]

        self.pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(
                analyzer="word",
                ngram_range=(1, 2),
                min_df=1,
                sublinear_tf=True,
                max_features=5000,
            )),
            ("clf", LogisticRegression(
                max_iter=1000,
                C=1.0,
                class_weight="balanced",
                solver="lbfgs",
            )),
        ])
        self.pipeline.fit(processed, labels)
        self.trained = True

    def predict(self, text: str) -> tuple[str | None, dict | None]:
        if not self.trained:
            return None, None
        processed = self._lemmatised_text(text)
        label = self.pipeline.predict([processed])[0]
        proba = self.pipeline.predict_proba([processed])[0]
        classes = self.pipeline.classes_
        prob_dict = {c: float(p) for c, p in zip(classes, proba)}
        return label, prob_dict

    def cross_validate(self, texts: list[str], labels: list[str]) -> dict:
        """Run stratified 5-fold CV and return mean accuracy + per-class report."""
        if not SKLEARN_AVAILABLE:
            return {}
        processed = [self._lemmatised_text(t) for t in texts]
        pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, max_features=5000)),
            ("clf", LogisticRegression(max_iter=1000, C=1.0, class_weight="balanced",
                                       solver="lbfgs")),
        ])
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        scores = cross_val_score(pipeline, processed, labels, cv=cv, scoring="accuracy")
        return {"cv_accuracy_mean": float(scores.mean()), "cv_accuracy_std": float(scores.std())}


# ══════════════════════════════════════════════════════════════════════════════
# ENSEMBLE
# ══════════════════════════════════════════════════════════════════════════════

def ensemble_classify(
    text: str,
    tfidf_clf: TfidfClassifier,
    keyword_weight: float = 0.55,
    tfidf_weight: float = 0.45,
) -> dict:
    """
    Combines keyword scores and TF-IDF probabilities into a single prediction.

    Returns a dict with:
      predicted_category, keyword_prediction, tfidf_prediction,
      keyword_scores (normalised), tfidf_probs, combined_scores
    """
    # 1. Keyword classifier
    kw_pred, kw_scores = keyword_classify(text)

    # Normalise keyword scores to [0, 1] probability-like values
    total = sum(kw_scores.values()) or 1.0
    kw_norm = {c: s / total for c, s in kw_scores.items()}

    # 2. TF-IDF classifier
    tf_pred, tf_probs = tfidf_clf.predict(text)

    # 3. Combine
    combined = {}
    for cat in CATEGORIES:
        kw_c = kw_norm.get(cat, 0.0)
        tf_c = tf_probs.get(cat, 0.0) if tf_probs else 0.0

        if tf_probs:
            combined[cat] = keyword_weight * kw_c + tfidf_weight * tf_c
        else:
            combined[cat] = kw_c

    final_pred = max(combined, key=combined.get)

    return {
        "predicted_category": final_pred,
        "keyword_prediction": kw_pred,
        "tfidf_prediction": tf_pred,
        "keyword_scores_normalised": {c: round(v, 4) for c, v in kw_norm.items()},
        "tfidf_probabilities": {c: round(v, 4) for c, v in tf_probs.items()} if tf_probs else None,
        "combined_scores": {c: round(v, 4) for c, v in combined.items()},
    }


# ══════════════════════════════════════════════════════════════════════════════
# EVALUATION HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def evaluate(results: list[dict]) -> None:
    """Print accuracy and per-category breakdown."""
    labeled = [r for r in results if r.get("true_label")]
    if not labeled:
        return

    correct = sum(1 for r in labeled if r["predicted_category"] == r["true_label"])
    accuracy = correct / len(labeled)

    cat_stats = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})
    for r in labeled:
        pred  = r["predicted_category"]
        truth = r["true_label"]
        if pred == truth:
            cat_stats[truth]["tp"] += 1
        else:
            cat_stats[pred]["fp"] += 1
            cat_stats[truth]["fn"] += 1

    print(f"\n{'═' * 70}")
    print(f"{'EVALUATION REPORT':^70}")
    print(f"{'═' * 70}")
    print(f"  Overall accuracy : {BOLD}{accuracy:.1%}{RESET}  ({correct}/{len(labeled)})")
    print()
    print(f"  {'Category':<42} {'Prec':>6} {'Rec':>6} {'F1':>6}")
    print(f"  {'-'*62}")

    for cat in CATEGORIES:
        tp = cat_stats[cat]["tp"]
        fp = cat_stats[cat]["fp"]
        fn = cat_stats[cat]["fn"]
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec  = tp / (tp + fn) if (tp + fn) else 0.0
        f1   = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        color = CATEGORY_COLORS.get(cat, "")
        print(f"  {color}{cat:<42}{RESET} {prec:>6.1%} {rec:>6.1%} {f1:>6.1%}")

    print(f"{'═' * 70}\n")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

def run_pipeline(transcripts: list[dict]) -> list[dict]:
    """
    Full pipeline:
      1. Train TF-IDF classifier on all labelled data
      2. Classify each transcript with the ensemble
      3. Attach results and return
    """
    labelled = [t for t in transcripts if t.get("label")]
    texts_train  = [t["transcript"] for t in labelled]
    labels_train = [t["label"]       for t in labelled]

    # Train TF-IDF
    tfidf_clf = TfidfClassifier()
    if SKLEARN_AVAILABLE and len(labelled) >= 8:
        print(f"\n📊 Training TF-IDF classifier on {len(labelled)} labelled transcripts …")
        tfidf_clf.train(texts_train, labels_train)

        # Cross-validation (only meaningful if we have enough samples per class)
        cv_results = tfidf_clf.cross_validate(texts_train, labels_train)
        if cv_results:
            print(f"   5-fold CV accuracy: {cv_results['cv_accuracy_mean']:.1%} "
                  f"± {cv_results['cv_accuracy_std']:.1%}")

    results = []
    for t in transcripts:
        result = ensemble_classify(t["transcript"], tfidf_clf)
        result["id"]         = t.get("id")
        result["true_label"] = t.get("label")
        result["transcript_preview"] = t["transcript"][:120].replace("\n", " ") + "…"
        results.append(result)

    return results


def print_results(results: list[dict], verbose: bool = False) -> None:
    print(f"\n{'═' * 70}")
    print(f"{'CLASSIFICATION RESULTS':^70}")
    print(f"{'═' * 70}\n")

    for r in results:
        color  = CATEGORY_COLORS.get(r["predicted_category"], "")
        match  = "✓" if r.get("true_label") and r["predicted_category"] == r["true_label"] else \
                 ("✗" if r.get("true_label") else " ")
        id_str = f"[{r['id']:>2}]" if r.get("id") else "    "

        print(f"  {id_str} {match} {color}{r['predicted_category']:<42}{RESET}")
        if r.get("true_label") and r["predicted_category"] != r["true_label"]:
            print(f"       True label : {r['true_label']}")
        print(f"       KW={r['keyword_prediction'][:30]:<32}  "
              f"TF-IDF={str(r['tfidf_prediction'])[:30]}")

        if verbose:
            print(f"       Preview: {r['transcript_preview'][:80]}")
            print(f"       Top combined scores:")
            sorted_scores = sorted(r["combined_scores"].items(), key=lambda x: -x[1])
            for cat, score in sorted_scores[:3]:
                c2 = CATEGORY_COLORS.get(cat, "")
                print(f"         {c2}{cat:<40}{RESET} {score:.3f}")
        print()


# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Bulgarian focus group transcript classifier using spacy-pipeline-bg"
    )
    parser.add_argument(
        "--input", "-i",
        default=str(Path(__file__).parent / "transcripts.json"),
        help="Path to input JSON file (default: transcripts.json)",
    )
    parser.add_argument(
        "--output", "-o",
        default=None,
        help="Path to save results as JSON (optional)",
    )
    parser.add_argument(
        "--text", "-t",
        default=None,
        help="Classify a single raw Bulgarian text string",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Print transcript previews and top scores",
    )
    args = parser.parse_args()

    # ── Single-text mode ────────────────────────────────────────────────────
    if args.text:
        print(f"\nInput text: {args.text[:200]}")
        tfidf_clf = TfidfClassifier()   # untrained, will use keyword only
        result = ensemble_classify(args.text, tfidf_clf)
        color  = CATEGORY_COLORS.get(result["predicted_category"], "")
        print(f"\n→ Predicted category: {color}{BOLD}{result['predicted_category']}{RESET}")
        print(f"  (keyword={result['keyword_prediction']}, TF-IDF={result['tfidf_prediction']})")
        print("\n  Scores:")
        for cat, score in sorted(result["combined_scores"].items(), key=lambda x: -x[1]):
            c = CATEGORY_COLORS.get(cat, "")
            bar = "█" * int(score * 40)
            print(f"  {c}{cat:<42}{RESET} {score:.3f} {bar}")
        return

    # ── Batch mode ──────────────────────────────────────────────────────────
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: {input_path} not found. Run from the project directory.")
        sys.exit(1)

    with open(input_path, encoding="utf-8") as f:
        transcripts = json.load(f)

    print(f"\n📂 Loaded {len(transcripts)} transcripts from {input_path.name}")
    print(f"   NLP backend : {'spacy-pipeline-bg (bg_bg)' if SPACY_PIPELINE_LOADED else 'basic tokenizer'}")
    print(f"   ML backend  : {'scikit-learn TF-IDF + LogReg' if SKLEARN_AVAILABLE else 'keyword-only'}")

    results = run_pipeline(transcripts)
    print_results(results, verbose=args.verbose)
    evaluate(results)

    if args.output:
        out_path = Path(args.output)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"💾 Results saved to {out_path}")

    # Category distribution summary
    counter = Counter(r["predicted_category"] for r in results)
    print("\n📈 Predicted category distribution:")
    for cat in CATEGORIES:
        count = counter.get(cat, 0)
        color = CATEGORY_COLORS.get(cat, "")
        bar   = "█" * count
        print(f"   {color}{cat:<42}{RESET} {count:>3}  {bar}")
    print()


if __name__ == "__main__":
    main()
