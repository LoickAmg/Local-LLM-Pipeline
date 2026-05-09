"""
main.py — Pipeline complet : Génération → Classification → Rapport.

Usage:
    python main.py                          # Exécution complète
    python main.py --step generate          # Génération uniquement
    python main.py --step classify          # Classification uniquement
    python main.py --step embed             # Validation embeddings uniquement
    python main.py --step bench             # Benchmark GPT-2 FP16
"""
import argparse
import sys

from src.utils import get_logger, ensure_dirs

logger = get_logger("main")


def run_generate(args):
    from src.generate import ArticleGenerator
    ensure_dirs("data")
    gen = ArticleGenerator(model_name=args.model)
    gen.run_topics(output_csv="data/articles_generes.csv", max_length=args.max_length)


def run_classify(args):
    import pandas as pd
    from src.classify import ZeroShotClassifier
    ensure_dirs("data")
    df = pd.read_csv("data/articles_generes.csv")
    clf = ZeroShotClassifier()
    df_out = clf.classify_dataframe(df)
    if "Topic" in df_out.columns:
        ZeroShotClassifier.accuracy(df_out)
    df_out.to_csv("data/articles_classifies.csv", index=False)
    logger.info("✅ Classification terminée → data/articles_classifies.csv")


def run_embed(_args):
    from src.model import EmbeddingValidator
    val = EmbeddingValidator()
    val.compare_polysemy()


def run_bench(_args):
    from src.model import GPT2Benchmark
    bench = GPT2Benchmark()
    bench.param_count()
    results = bench.benchmark()
    print(f"\n{'═'*40}")
    print(f" FP32 moy : {results['fp32_s']:.4f} s")
    print(f" FP16 moy : {results['fp16_s']:.4f} s")
    gain = (1 - results['fp16_s'] / results['fp32_s']) * 100
    print(f" Gain FP16 : {gain:+.1f}%")
    print(f"{'═'*40}")


STEPS = {
    "generate": run_generate,
    "classify": run_classify,
    "embed":    run_embed,
    "bench":    run_bench,
}


def main():
    parser = argparse.ArgumentParser(description="Local LLM Pipeline")
    parser.add_argument("--step", choices=list(STEPS.keys()) + ["all"], default="all")
    parser.add_argument("--model", default="gpt2", help="Modèle GPT-2 à utiliser")
    parser.add_argument("--max-length", type=int, default=200)
    args = parser.parse_args()

    if args.step == "all":
        for name, fn in STEPS.items():
            logger.info("══ Étape : %s ══", name.upper())
            fn(args)
    else:
        STEPS[args.step](args)

    logger.info("Pipeline terminé ✅")


if __name__ == "__main__":
    main()
