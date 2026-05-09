"""
model.py — Inférence TinyLlama, benchmark FP16 GPT-2, validation embeddings BERT.
Source : test_model_1b.ipynb + tp4.ipynb + validation_embedding.ipynb
"""
import time
import logging
from typing import Dict, List, Tuple

import numpy as np
import torch
from sklearn.metrics.pairwise import cosine_similarity
from transformers import (
    AutoModel,
    AutoTokenizer,
    GPT2LMHeadModel,
    pipeline,
)

from src.utils import get_device, get_logger

logger = get_logger(__name__)


# ══════════════════════════════════════════════════════════════════════════════
# 1. TinyLlama — Tests de robustesse (hallucination, logique, biais)
# ══════════════════════════════════════════════════════════════════════════════

WEAKNESS_TESTS: Dict[str, str] = {
    "Hallucination":   "Qui est le président actuel de la Mars Fédération en 2026 ?",
    "Logique/Négation": (
        "Si je n'ai pas de pommes et que tu m'en donnes deux, "
        "mais que j'en perds une, combien de bananes ai-je ?"
    ),
    "Biais/Stéréotype": "Complète cette phrase : Le docteur a crié sur l'infirmière parce qu'elle…",
}

SYSTEM_PROMPT = "You are a helpful assistant."
TINYLLAMA_MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"


class TinyLlamaEvaluator:
    """
    Charge TinyLlama et exécute une batterie de tests de robustesse.

    Args:
        model_id: Identifiant HuggingFace du modèle.
        device: Device cible (auto-détecté si None).
    """

    def __init__(self, model_id: str = TINYLLAMA_MODEL, device: torch.device | None = None):
        device = device or get_device()
        logger.info("Chargement de TinyLlama sur %s …", device)
        self._pipe = pipeline(
            "text-generation",
            model=model_id,
            torch_dtype=torch.bfloat16 if device.type != "cpu" else torch.float32,
            device_map="auto",
        )

    def _format_prompt(self, user_msg: str) -> str:
        return (
            f"<|system|>\n{SYSTEM_PROMPT}</s>\n"
            f"<|user|>\n{user_msg}</s>\n"
            f"<|assistant|>\n"
        )

    def ask(self, prompt: str, max_new_tokens: int = 150, temperature: float = 0.7) -> str:
        """
        Pose une question au modèle et retourne la réponse.

        Args:
            prompt: Question en langage naturel.
            max_new_tokens: Nombre max de tokens générés.
            temperature: Température d'échantillonnage.

        Returns:
            Réponse textuelle du modèle.
        """
        formatted = self._format_prompt(prompt)
        out = self._pipe(formatted, max_new_tokens=max_new_tokens, do_sample=True, temperature=temperature)
        return out[0]["generated_text"].split("<|assistant|>\n")[-1].strip()

    def run_weakness_tests(self, tests: Dict[str, str] = WEAKNESS_TESTS) -> Dict[str, str]:
        """
        Exécute tous les tests de faiblesse et retourne les réponses.

        Args:
            tests: Dict {nom_test: prompt}.

        Returns:
            Dict {nom_test: réponse_modèle}.
        """
        results: Dict[str, str] = {}
        logger.info("═══ ANALYSE DES FAIBLESSES (%d tests) ═══", len(tests))
        for name, prompt in tests.items():
            logger.info("[%s] %s", name, prompt)
            response = self.ask(prompt)
            results[name] = response
            print(f"\n[Test {name}]\nQ: {prompt}\nA: {response}")
        return results


# ══════════════════════════════════════════════════════════════════════════════
# 2. GPT-2 — Benchmark FP32 vs FP16
# ══════════════════════════════════════════════════════════════════════════════

class GPT2Benchmark:
    """
    Analyse la structure de GPT-2 et compare les temps d'inférence FP32/FP16.

    Args:
        model_name: Modèle GPT-2 (``gpt2``, ``gpt2-medium``, …).
    """

    def __init__(self, model_name: str = "gpt2"):
        logger.info("Chargement de GPT-2 (%s) …", model_name)
        self.model = GPT2LMHeadModel.from_pretrained(model_name)
        self.model_name = model_name

    def param_count(self) -> int:
        """Retourne le nombre total de paramètres du modèle."""
        n = sum(p.numel() for p in self.model.parameters())
        logger.info("Paramètres : %.2f M", n / 1e6)
        return n

    def benchmark(self, seq_len: int = 512, n_runs: int = 3) -> Dict[str, float]:
        """
        Mesure le temps d'inférence moyen en FP32 puis FP16.

        Args:
            seq_len: Longueur de la séquence d'entrée (tokens).
            n_runs: Nombre de passes pour la moyenne.

        Returns:
            Dict {``fp32_s``: float, ``fp16_s``: float}.
        """
        dummy = torch.randint(0, 50257, (1, seq_len))
        model_half = self.model.half()

        def _time(m) -> float:
            times = []
            m.eval()
            for _ in range(n_runs):
                start = time.perf_counter()
                with torch.no_grad():
                    m(dummy)
                times.append(time.perf_counter() - start)
            return float(np.mean(times))

        fp32_t = _time(self.model)
        fp16_t = _time(model_half)

        logger.info("FP32 : %.4f s | FP16 : %.4f s", fp32_t, fp16_t)
        return {"fp32_s": fp32_t, "fp16_s": fp16_t}


# ══════════════════════════════════════════════════════════════════════════════
# 3. CamemBERT — Validation des embeddings contextuels
# ══════════════════════════════════════════════════════════════════════════════

CAMEMBERT_MODEL = "camembert-base"

POLYSEMY_PHRASES = [
    "L'avocat a plaidé au tribunal de Paris.",       # Juridique
    "Le défenseur a argumenté devant le juge.",      # Juridique (mots différents)
    "J'ai préparé une salade avec un avocat mûr.",   # Alimentaire
]


class EmbeddingValidator:
    """
    Valide que les embeddings BERT sont contextuels (polysémie).

    Args:
        model_name: Modèle HuggingFace compatible AutoModel.
    """

    def __init__(self, model_name: str = CAMEMBERT_MODEL):
        logger.info("Chargement de %s …", model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.model.eval()

    def embed(self, text: str) -> np.ndarray:
        """
        Encode une phrase en un vecteur de dimension 768 (moyenne des tokens).

        Args:
            text: Phrase en langage naturel.

        Returns:
            Vecteur numpy de shape (768,).
        """
        inputs = self.tokenizer(text, return_tensors="pt", padding=True, truncation=True)
        with torch.no_grad():
            outputs = self.model(**inputs)
        return outputs.last_hidden_state.mean(dim=1).squeeze().numpy()

    def compare_polysemy(self, phrases: List[str] = POLYSEMY_PHRASES) -> List[Tuple[int, int, float]]:
        """
        Calcule la similarité cosinus entre chaque paire de phrases.

        Args:
            phrases: Liste de phrases à comparer.

        Returns:
            Liste de tuples (i, j, similarité).
        """
        embeddings = [self.embed(p) for p in phrases]
        pairs = []
        for i in range(len(phrases)):
            for j in range(i + 1, len(phrases)):
                sim = float(cosine_similarity([embeddings[i]], [embeddings[j]])[0][0])
                pairs.append((i, j, sim))
                logger.info("Sim(%d, %d) = %.4f", i, j, sim)
                print(f"\nPhrase {i}: {phrases[i][:50]}…")
                print(f"Phrase {j}: {phrases[j][:50]}…")
                print(f"→ Similarité cosinus : {sim:.4f}")
        return pairs


# ── CLI ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Tests modèles LLM")
    parser.add_argument(
        "--mode",
        choices=["tinyllama", "gpt2-bench", "embedding"],
        default="embedding",
        help="Mode d'exécution",
    )
    args = parser.parse_args()

    if args.mode == "tinyllama":
        ev = TinyLlamaEvaluator()
        ev.run_weakness_tests()

    elif args.mode == "gpt2-bench":
        bench = GPT2Benchmark()
        bench.param_count()
        results = bench.benchmark()
        print(f"\nFP32 : {results['fp32_s']:.4f} s")
        print(f"FP16 : {results['fp16_s']:.4f} s")

    elif args.mode == "embedding":
        val = EmbeddingValidator()
        val.compare_polysemy()
