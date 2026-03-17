# Agent RAG local

Agent de Retrieval-Augmented Generation qui fonctionne 100% en local.
Il indexe des documents (.txt, .pdf), les decoupe en chunks, et utilise
un LLM local (via LM Studio) pour repondre a des questions en se basant
sur le contenu de ces documents.

## Stack technique

| Composant       | Outil                          |
|-----------------|--------------------------------|
| Embeddings      | sentence-transformers (all-MiniLM-L6-v2) |
| Vector store    | ChromaDB (persistant)          |
| LLM             | LM Studio (API locale)         |
| Interface       | Terminal avec rich              |
| Lecture PDF     | PyPDF2                         |

## Installation

```bash
# Creer un environnement virtuel (recommande)
python -m venv venv
source venv/bin/activate   # Linux / macOS
# venv\Scripts\activate    # Windows

# Installer les dependances
pip install -r requirements.txt
```

## Configurer LM Studio

1. Telecharger LM Studio : https://lmstudio.ai
2. Ouvrir LM Studio et telecharger un modele. Modeles recommandes :
   - **Mistral 7B Instruct** (bon equilibre performance / vitesse)
   - **Llama 3.1 8B Instruct** (plus recent, tres bon en francais)
3. Charger le modele dans LM Studio (onglet "Chat" ou "Server").
4. Demarrer le serveur local :
   - Aller dans l'onglet **"Developer"** (ou **"Local Server"** selon la version).
   - Cliquer sur **"Start Server"**.
   - Le serveur doit ecouter sur `http://localhost:1234`.

## Ajouter des documents

Placer les fichiers `.txt` et/ou `.pdf` dans le dossier `./documents/`.

Un fichier d'exemple (`exemple.txt`) est fourni pour tester directement.

## Lancer l'agent

```bash
python agent_rag.py
```

Au demarrage, l'agent :
1. Verifie que LM Studio est accessible.
2. Charge les documents depuis `./documents/`.
3. Decoupe les documents en chunks (~500 tokens, overlap de 50).
4. Calcule les embeddings et indexe les chunks dans ChromaDB.
5. Affiche un recapitulatif puis demarre la boucle de chat.

Taper une question puis Entree. Taper `quit` pour quitter.

## Structure du projet

```
mon-agent-rag/
  agent_rag.py          # Script principal
  requirements.txt      # Dependances Python
  README.md             # Ce fichier
  documents/            # Dossier des documents a indexer
    exemple.txt         # Fichier d'exemple
  chroma_db/            # Vector store (cree automatiquement)
```

## Exemple d'utilisation

```
Question > Qu'est-ce qu'un CNN ?

Reponse :
Un CNN (Convolutional Neural Network) est une architecture de deep learning
specialisee dans le traitement d'images...

Sources utilisees :
  exemple.txt -- "Les reseaux de neurones convolutifs, ou CNN..."
```
