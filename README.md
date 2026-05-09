# 🧠 Local LLM Pipeline

Pipeline complet d'expérimentation sur des LLMs locaux : génération d'articles, classification Zero-Shot, validation des embeddings et benchmark FP16.

**Modèles utilisés :** GPT-2 · TinyLlama-1.1B · BART-large-mnli · CamemBERT-base  
**Matériel cible :** CPU ou GPU (CUDA/MPS auto-détecté)  
**Environnement testé :** Python 3.8+ · Windows/Linux/macOS

---

## 📁 Structure

```
Local-LLM-Pipeline/
├── src/
│   ├── generate.py        # Génération d'articles (GPT-2)
│   ├── classify.py        # Classification Zero-Shot (BART)
│   ├── model.py           # TinyLlama tests · GPT-2 benchmark · CamemBERT embeddings
│   └── utils.py           # Device detection · Logging · Helpers CSV
├── notebooks/             # Versions originales des TPs (référence)
├── data/                  # Données générées (non versionné)
├── main.py                # Point d'entrée CLI
├── download_models.py     # Téléchargement offline
└── requirements.txt
```

---

## ⚙️ Installation

```bash
git clone https://github.com/TON_USERNAME/Local-LLM-Pipeline.git
cd Local-LLM-Pipeline
pip install -r requirements.txt

# Télécharger tous les modèles (à faire une fois avec internet)
python download_models.py
```

Pour ignorer certains modèles :
```bash
python download_models.py --skip tinyllama bart-mnli
```

---

## 🚀 Usage

```bash
# Pipeline complet (génération → classification → rapport)
python main.py

# Étapes individuelles
python main.py --step generate          # GPT-2 génère des articles → data/articles_generes.csv
python main.py --step classify          # BART classe les articles → data/articles_classifies.csv
python main.py --step embed             # CamemBERT valide la polysémie (avocat = juriste vs fruit)
python main.py --step bench             # Benchmark FP32 vs FP16 sur GPT-2

# Options
python main.py --step generate --model gpt2-medium --max-length 300
```

---

## 📊 Ce que fait chaque module

| Module | Modèle | Expérience |
|---|---|---|
| `generate.py` | GPT-2 | Génère des articles sur Health / Politics / Environment / Science |
| `classify.py` | BART-large-mnli | Classe sans entraînement spécifique (Zero-Shot) |
| `model.py` → `TinyLlamaEvaluator` | TinyLlama-1.1B | Tests : hallucination, logique, biais |
| `model.py` → `GPT2Benchmark` | GPT-2 | Compare inférence FP32 vs FP16 |
| `model.py` → `EmbeddingValidator` | CamemBERT | Vérifie que "avocat (juriste)" ≠ "avocat (fruit)" |

---

## 🔗 Liens

- Part of the **ARK-Brain** ecosystem — [repo principal](#)
- Notebooks source : `/notebooks/`
