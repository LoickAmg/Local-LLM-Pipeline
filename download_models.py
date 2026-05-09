"""
download_models.py — Télécharge tous les modèles nécessaires en une seule fois.
Lance ce script AVANT de couper internet ou de travailler hors-ligne.

Usage:
    python download_models.py
    python download_models.py --skip gpt2 camembert   # Ignore certains modèles
"""
import argparse
import logging

from transformers import (
    AutoModel,
    AutoModelForCausalLM,
    AutoTokenizer,
    GPT2LMHeadModel,
    GPT2Tokenizer,
    pipeline,
)

logging.basicConfig(format="[%(asctime)s] %(levelname)s — %(message)s", datefmt="%H:%M:%S", level=logging.INFO)
log = logging.getLogger("downloader")

MODELS = {
    "gpt2": {
        "desc": "GPT-2 base — génération d'articles + benchmark FP16",
        "fn": lambda: (
            GPT2Tokenizer.from_pretrained("gpt2"),
            GPT2LMHeadModel.from_pretrained("gpt2"),
        ),
    },
    "tinyllama": {
        "desc": "TinyLlama 1.1B Chat — tests de robustesse",
        "fn": lambda: pipeline("text-generation", model="TinyLlama/TinyLlama-1.1B-Chat-v1.0"),
    },
    "bart-mnli": {
        "desc": "BART-large-mnli — classification Zero-Shot",
        "fn": lambda: pipeline("zero-shot-classification", model="facebook/bart-large-mnli"),
    },
    "camembert": {
        "desc": "CamemBERT-base — validation des embeddings français",
        "fn": lambda: (
            AutoTokenizer.from_pretrained("camembert-base"),
            AutoModel.from_pretrained("camembert-base"),
        ),
    },
}


def main():
    parser = argparse.ArgumentParser(description="Télécharge les modèles du projet")
    parser.add_argument("--skip", nargs="*", default=[], help="Modèles à ignorer")
    parser.add_argument("--only", nargs="*", default=[], help="Télécharger uniquement ces modèles")
    args = parser.parse_args()

    targets = args.only if args.only else list(MODELS.keys())
    targets = [t for t in targets if t not in args.skip]

    log.info("═══ Téléchargement de %d modèle(s) ═══", len(targets))
    for key in targets:
        if key not in MODELS:
            log.warning("Modèle inconnu : %s — ignoré", key)
            continue
        m = MODELS[key]
        log.info("⬇  %s — %s", key, m["desc"])
        try:
            m["fn"]()
            log.info("✅ %s — OK", key)
        except Exception as exc:
            log.error("❌ %s — Échec : %s", key, exc)

    log.info("═══ Terminé. Tu peux maintenant travailler hors-ligne. ═══")


if __name__ == "__main__":
    main()
