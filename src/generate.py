"""
generate.py — Génération d'articles synthétiques via GPT-2.
Source : generate_articles.ipynb + generate_documents.ipynb
"""
import logging
from typing import Dict, List

import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer

from src.utils import get_logger, get_device, save_results

logger = get_logger(__name__)

# ── Constantes par défaut ────────────────────────────────────────────────────
DEFAULT_MODEL = "gpt2"
DEFAULT_MAX_LENGTH = 200
DEFAULT_TEMPERATURE = 0.8
DEFAULT_TOP_P = 0.9
DEFAULT_N_REPEAT_NGRAM = 2

DEFAULT_TOPICS: Dict[str, str] = {
    "Health":       "The importance of mental health in the workplace is becoming",
    "Politics":     "The latest debate regarding international trade policies shows that",
    "Environment":  "New research on climate change demonstrates that",
    "Science":      "New breakthroughs in mRNA technology are changing how we",
}


class ArticleGenerator:
    """
    Génère des articles synthétiques à partir de prompts via GPT-2.

    Args:
        model_name: Identifiant HuggingFace du modèle (défaut : ``gpt2``).
        device: torch.device cible. Détecté automatiquement si non fourni.
    """

    def __init__(self, model_name: str = DEFAULT_MODEL, device: torch.device | None = None):
        self.device = device or get_device()
        logger.info("Chargement de %s sur %s …", model_name, self.device)
        self.tokenizer = GPT2Tokenizer.from_pretrained(model_name)
        self.model = GPT2LMHeadModel.from_pretrained(model_name).to(self.device)
        self.model.eval()

    def generate(
        self,
        prompt: str,
        max_length: int = DEFAULT_MAX_LENGTH,
        temperature: float = DEFAULT_TEMPERATURE,
        top_p: float = DEFAULT_TOP_P,
        no_repeat_ngram_size: int = DEFAULT_N_REPEAT_NGRAM,
        n_sequences: int = 1,
    ) -> List[str]:
        """
        Génère ``n_sequences`` textes à partir d'un prompt.

        Args:
            prompt: Texte d'amorce.
            max_length: Longueur maximale du texte généré (tokens).
            temperature: Créativité du modèle (0.1 = conservateur, 1.0 = créatif).
            top_p: Nucleus sampling — garde les tokens dont la prob cumulée ≤ top_p.
            no_repeat_ngram_size: Taille des n-grammes interdits en répétition.
            n_sequences: Nombre de textes à retourner.

        Returns:
            Liste de textes décodés.
        """
        inputs = self.tokenizer.encode(prompt, return_tensors="pt").to(self.device)
        outputs = self.model.generate(
            inputs,
            max_length=max_length,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            no_repeat_ngram_size=no_repeat_ngram_size,
            num_return_sequences=n_sequences,
            pad_token_id=self.tokenizer.eos_token_id,
        )
        return [self.tokenizer.decode(o, skip_special_tokens=True) for o in outputs]

    def run_topics(
        self,
        topics: Dict[str, str] = DEFAULT_TOPICS,
        output_csv: str = "data/articles_generes.csv",
        **gen_kwargs,
    ) -> Dict[str, str]:
        """
        Lance la génération sur tous les topics et sauvegarde le CSV.

        Args:
            topics: Dict {topic_name: prompt_text}.
            output_csv: Chemin de sauvegarde du CSV.
            **gen_kwargs: Arguments supplémentaires passés à :meth:`generate`.

        Returns:
            Dict {topic_name: article_text}.
        """
        results: Dict[str, str] = {}
        for topic, prompt in topics.items():
            logger.info("Génération → %s", topic)
            text = self.generate(prompt, **gen_kwargs)[0]
            results[topic] = text
        save_results(results, output_csv)
        return results


# ── CLI ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Génère des articles via GPT-2")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--max-length", type=int, default=DEFAULT_MAX_LENGTH)
    parser.add_argument("--output", default="data/articles_generes.csv")
    args = parser.parse_args()

    gen = ArticleGenerator(model_name=args.model)
    gen.run_topics(output_csv=args.output, max_length=args.max_length)
    logger.info("✅ Terminé.")
