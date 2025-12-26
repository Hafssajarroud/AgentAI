# 🤖 Agent IA pour la compréhension et synthèse de documents

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Un outil avancé d'analyse et de compréhension de documents utilisant l'IA pour l'extraction d'informations, le résumé automatique, le Q&A et le matching CV-offre.

## ✨ Fonctionnalités

- 📄 **Lecture de documents** : Support natif pour PDF, Word et fichiers texte
- 📝 **Résumé automatique** : Génération de résumés clairs et structurés
- 🔍 **Extraction de mots-clés** : Identification des termes et concepts clés
- 💬 **Question-Réponse** : Réponses précises basées sur le contenu des documents
- 🎯 **Matching CV-Offre** : Analyse de correspondance entre CV et offres d'emploi
- 📊 **Scores de pertinence** : Évaluation quantitative des correspondances
- 🎨 **Interface intuitive** : Application web moderne et facile à utiliser

## 🚀 Démarrage rapide

### Prérequis

- Python 3.10 ou supérieur
- pip (gestionnaire de paquets Python)
- Un modèle LLM (OpenAI, Gemini ou Ollama)

### Installation

1. Clonez le dépôt :
   ```bash
   git clone [URL_DU_DEPOT]
   cd pfa-5IIR
   ```

2. Créez un environnement virtuel (recommandé) :
   ```bash
   python -m venv venv
   source venv/bin/activate  # Sur Windows : .\venv\Scripts\activate
   ```

3. Installez les dépendances :
   ```bash
   pip install -r requirements.txt
   ```

4. Configurez vos clés API (si nécessaire) :
   ```bash
   # Créez un fichier .env à la racine du projet
   echo "OPENAI_API_KEY=votre_cle_api" > .env
   # OU
   echo "GOOGLE_API_KEY=votre_cle_api" > .env
   ```

## 🖥️ Utilisation

### Lancement de l'application

```bash
streamlit run interface/app.py
```

L'application sera accessible à l'adresse : [http://localhost:8501](http://localhost:8501)

### Guide d'utilisation

1. **Analyse de document** :
   - Sélectionnez un document (PDF, Word ou texte)
   - Générez un résumé automatique
   - Extrayez les mots-clés importants
   - Posez des questions sur le contenu

2. **Matching CV-Offre** :
   - Téléchargez une offre d'emploi
   - Ajoutez plusieurs CV à analyser
   - Lancez l'analyse pour obtenir un classement par pertinence
   - Consultez les compétences communes et manquantes

## 🏗️ Architecture du projet

```
pfa-5IIR/
├── modules/               # Modules principaux
│   ├── document_reader.py  # Lecture des documents
│   ├── embeddings.py       # Gestion des embeddings
│   ├── summarizer.py       # Génération de résumés
│   ├── qna.py             # Système de Q&A
│   ├── keyword_extractor.py # Extraction de mots-clés
│   └── cv_matching.py     # Matching CV-Offre
├── interface/
│   └── app.py            # Interface utilisateur Streamlit
├── requirements.txt       # Dépendances Python
└── README.md             # Ce fichier
```
