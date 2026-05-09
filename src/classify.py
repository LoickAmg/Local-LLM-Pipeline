"""
classify.py — Classification Zero-Shot via BART-large-mnli.
Source : tp3.ipynb + classifier_tp3.ipynb
"""
import logging
from typing import List, Optional

import pandas as pd
from transformers import pipeline

from src.utils import get_logger

logger = get_logger(__name__)

DEFAULT_MODEL = "facebook/bart-large-mnli"
DEFAULT_LABELS = ["Health", "Politics", "Environment", "Science"]
MAX_CHARS = 512  # BART a une fenêtre limitée


class ZeroShotClassifier:
    """
    Classifie des textes sans entraînement spécifique (Zero-Shot).

    Args:
        model_name: Modèle HuggingFace compatible zero-shot-classification.
        candidate_labels: Liste des catégories possibles.
        device: ``-1`` = CPU, ``0`` = GPU 0 (int requis par pipeline HF).
    """

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        candidate_labels: List[str] = DEFAULT_LABELS,
        device: int = -1,
    ):
        self.labels = candidate_labels
        logger.info("Chargement du classifieur Zero-Shot : %s", model_name)
        self._pipe = pipeline(
            "zero-shot-classification",
            model=model_name,
            device=device,
        )

    def classify(self, text: str, labels: Optional[List[str]] = None) -> str:
        """
        Retourne le label prédit pour un texte.

        Args:
            text: Texte à classer (tronqué à MAX_CHARS automatiquement).
            labels: Labels optionnels (remplace ceux du constructeur).

        Returns:
            Label avec le score le plus élevé.
        """
        labels = labels or self.labels
        result = self._pipe(text[:MAX_CHARS], labels)
        return result["labels"][0]

    def classify_dataframe(
        self,
        df: pd.DataFrame,
        text_col: str = "Content",
        label_col: str = "Predicted_Topic",
    ) -> pd.DataFrame:
        """
        Applique la classification sur tout un DataFrame.

        Args:
            df: DataFrame source.
            text_col: Colonne contenant les textes.
            label_col: Nom de la colonne de sortie.

        Returns:
            DataFrame avec une colonne ``label_col`` ajoutée.
        """
        logger.info("Classification de %d textes …", len(df))
        df = df.copy()
        df[label_col] = df[text_col].apply(self.classify)
        return df

    @staticmethod
    def accuracy(df: pd.DataFrame, true_col: str = "Topic", pred_col: str = "Predicted_Topic") -> float:
        """Calcule la précision globale (en %)."""
        acc = (df[true_col] == df[pred_col]).mean() * 100
        logger.info("Précision globale : %.2f%%", acc)
        return acc


# ── CLI ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Classifie un CSV d'articles")
    parser.add_argument("--input", default="data/articles_generes.csv")
    parser.add_argument("--output", default="data/articles_classifies.csv")
    parser.add_argument("--labels", nargs="+", default=DEFAULT_LABELS)
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    clf = ZeroShotClassifier(candidate_labels=args.labels)
    df_out = clf.classify_dataframe(df)

    if "Topic" in df_out.columns:
        ZeroShotClassifier.accuracy(df_out)

    df_out.to_csv(args.output, index=False)
    logger.info("✅ Résultats → %s", args.output)
