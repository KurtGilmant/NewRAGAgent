"""
Agent RAG (Retrieval-Augmented Generation) local.

Utilise :
- sentence-transformers pour les embeddings (all-MiniLM-L6-v2)
- ChromaDB comme vector store persistant
- LM Studio comme backend LLM (API compatible OpenAI)
- rich pour l'affichage dans le terminal
"""

import os
import sys
import glob

import tiktoken
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DOCUMENTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "documents")
CHROMA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chroma_db")
LM_STUDIO_URL = "http://localhost:1234/v1"
CHUNK_SIZE = 500       # tokens
CHUNK_OVERLAP = 50     # tokens
TOP_K = 3              # nombre de chunks a recuperer
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
COLLECTION_NAME = "documents"

SYSTEM_PROMPT = """Tu es un assistant qui repond aux questions en te basant UNIQUEMENT sur le contexte fourni.
Si le contexte ne contient pas l'information, dis-le clairement.
Cite toujours les sources de ta reponse.

Contexte :
{context}"""

console = Console()

# ---------------------------------------------------------------------------
# Chargement des documents
# ---------------------------------------------------------------------------


def load_documents(directory: str) -> list[dict]:
    """Charge les fichiers .txt et .pdf depuis le dossier indique.

    Retourne une liste de dicts {"filename": ..., "content": ...}.
    """
    documents = []

    # Fichiers .txt
    for filepath in sorted(glob.glob(os.path.join(directory, "*.txt"))):
        with open(filepath, "r", encoding="utf-8") as f:
            content = f.read().strip()
        if content:
            documents.append({
                "filename": os.path.basename(filepath),
                "content": content,
            })

    # Fichiers .pdf
    for filepath in sorted(glob.glob(os.path.join(directory, "*.pdf"))):
        try:
            from PyPDF2 import PdfReader
            reader = PdfReader(filepath)
            pages = [page.extract_text() or "" for page in reader.pages]
            content = "\n".join(pages).strip()
            if content:
                documents.append({
                    "filename": os.path.basename(filepath),
                    "content": content,
                })
        except ImportError:
            console.print(
                "[yellow]PyPDF2 non installe -- les fichiers PDF sont ignores.[/yellow]"
            )
            break
        except Exception as exc:
            console.print(f"[yellow]Impossible de lire {filepath} : {exc}[/yellow]")

    return documents


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------


def chunk_text(text: str, filename: str, chunk_size: int = CHUNK_SIZE,
               overlap: int = CHUNK_OVERLAP) -> list[dict]:
    """Decoupe un texte en morceaux de `chunk_size` tokens avec un overlap.

    Utilise tiktoken (encodage cl100k_base) pour compter les tokens.
    Retourne une liste de dicts {"text": ..., "filename": ..., "chunk_id": ...}.
    """
    encoder = tiktoken.get_encoding("cl100k_base")
    tokens = encoder.encode(text)
    chunks = []
    start = 0

    while start < len(tokens):
        end = start + chunk_size
        chunk_tokens = tokens[start:end]
        chunk_text_decoded = encoder.decode(chunk_tokens)
        chunks.append({
            "text": chunk_text_decoded,
            "filename": filename,
            "chunk_id": f"{filename}::chunk_{len(chunks)}",
        })
        # Avance en tenant compte de l'overlap
        start += chunk_size - overlap

    return chunks


def chunk_documents(documents: list[dict]) -> list[dict]:
    """Applique le chunking sur tous les documents."""
    all_chunks = []
    for doc in documents:
        all_chunks.extend(chunk_text(doc["content"], doc["filename"]))
    return all_chunks


# ---------------------------------------------------------------------------
# Embeddings et Vector Store (ChromaDB)
# ---------------------------------------------------------------------------


def build_vector_store(chunks: list[dict]) -> "chromadb.Collection":
    """Cree (ou met a jour) la collection ChromaDB avec les chunks fournis.

    Utilise sentence-transformers pour calculer les embeddings localement.
    """
    import chromadb
    from sentence_transformers import SentenceTransformer

    console.print("[dim]Chargement du modele d'embeddings...[/dim]")
    model = SentenceTransformer(EMBEDDING_MODEL)

    # Client persistant -- les donnees survivent entre deux lancements
    client = chromadb.PersistentClient(path=CHROMA_DIR)

    # On repart d'une collection propre a chaque lancement pour refleter
    # l'etat actuel du dossier documents/
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    # Calcul des embeddings par batch
    texts = [c["text"] for c in chunks]
    console.print("[dim]Calcul des embeddings...[/dim]")
    embeddings = model.encode(texts, show_progress_bar=True).tolist()

    # Insertion dans ChromaDB
    collection.add(
        ids=[c["chunk_id"] for c in chunks],
        documents=texts,
        embeddings=embeddings,
        metadatas=[{"filename": c["filename"]} for c in chunks],
    )

    return collection


# ---------------------------------------------------------------------------
# Recherche semantique
# ---------------------------------------------------------------------------


def semantic_search(collection, query: str, top_k: int = TOP_K) -> list[dict]:
    """Recherche les chunks les plus proches de la question.

    Retourne une liste de dicts {"text": ..., "filename": ...}.
    """
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(EMBEDDING_MODEL)
    query_embedding = model.encode([query]).tolist()

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=top_k,
    )

    hits = []
    for i in range(len(results["documents"][0])):
        hits.append({
            "text": results["documents"][0][i],
            "filename": results["metadatas"][0][i]["filename"],
        })
    return hits


# ---------------------------------------------------------------------------
# Appel au LLM via LM Studio
# ---------------------------------------------------------------------------


def ask_llm(question: str, context_chunks: list[dict]) -> str:
    """Envoie la question et le contexte au LLM heberge par LM Studio.

    Utilise l'API compatible OpenAI exposee par LM Studio.
    """
    from openai import OpenAI

    # Construction du contexte a injecter dans le prompt systeme
    context_parts = []
    for i, chunk in enumerate(context_chunks, 1):
        context_parts.append(
            f"[Source : {chunk['filename']}]\n{chunk['text']}"
        )
    context = "\n\n---\n\n".join(context_parts)

    system_message = SYSTEM_PROMPT.format(context=context)

    client = OpenAI(base_url=LM_STUDIO_URL, api_key="lm-studio")

    try:
        response = client.chat.completions.create(
            model="local-model",
            messages=[
                {"role": "system", "content": system_message},
                {"role": "user", "content": question},
            ],
            temperature=0.3,
        )
        return response.choices[0].message.content
    except Exception as exc:
        return f"[Erreur LLM] {exc}"


def check_lm_studio() -> bool:
    """Verifie que LM Studio est accessible."""
    from openai import OpenAI

    client = OpenAI(base_url=LM_STUDIO_URL, api_key="lm-studio")
    try:
        client.models.list()
        return True
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Affichage
# ---------------------------------------------------------------------------


def display_sources(chunks: list[dict]) -> None:
    """Affiche les sources utilisees pour la reponse."""
    table = Table(title="Sources utilisees", show_lines=True)
    table.add_column("Fichier", style="cyan")
    table.add_column("Extrait", style="white", max_width=80)

    for chunk in chunks:
        # On affiche les 200 premiers caracteres du chunk comme apercu
        preview = chunk["text"][:200].replace("\n", " ")
        if len(chunk["text"]) > 200:
            preview += "..."
        table.add_row(chunk["filename"], preview)

    console.print(table)


def display_welcome(nb_docs: int, nb_chunks: int) -> None:
    """Affiche le message de bienvenue."""
    console.print(Panel(
        Text.from_markup(
            f"[bold]Agent RAG local[/bold]\n\n"
            f"Documents charges : [cyan]{nb_docs}[/cyan]\n"
            f"Chunks indexes    : [cyan]{nb_chunks}[/cyan]\n"
            f"LLM backend       : [cyan]LM Studio (localhost:1234)[/cyan]\n"
            f"Embeddings        : [cyan]{EMBEDDING_MODEL}[/cyan]\n\n"
            f"Tape ta question puis Entree. Tape [bold]quit[/bold] pour quitter."
        ),
        border_style="green",
    ))


# ---------------------------------------------------------------------------
# Boucle principale
# ---------------------------------------------------------------------------


def main() -> None:
    # -- Verification de LM Studio -------------------------------------------
    console.print("[dim]Verification de la connexion a LM Studio...[/dim]")
    if not check_lm_studio():
        console.print(Panel(
            "[bold red]LM Studio n'est pas accessible.[/bold red]\n\n"
            "Lance LM Studio et charge un modele avant de demarrer l'agent.\n"
            "Verifie que le serveur local est actif sur http://localhost:1234.",
            title="Erreur",
            border_style="red",
        ))
        sys.exit(1)
    console.print("[green]LM Studio connecte.[/green]\n")

    # -- Chargement des documents --------------------------------------------
    if not os.path.isdir(DOCUMENTS_DIR):
        os.makedirs(DOCUMENTS_DIR, exist_ok=True)

    documents = load_documents(DOCUMENTS_DIR)
    if not documents:
        console.print(Panel(
            "[bold red]Aucun document trouve.[/bold red]\n\n"
            "Ajoute des fichiers .txt ou .pdf dans le dossier ./documents/",
            title="Erreur",
            border_style="red",
        ))
        sys.exit(1)

    console.print(f"[green]{len(documents)} document(s) charge(s).[/green]")

    # -- Chunking ------------------------------------------------------------
    chunks = chunk_documents(documents)
    console.print(f"[green]{len(chunks)} chunk(s) cree(s).[/green]\n")

    # -- Construction du vector store ----------------------------------------
    collection = build_vector_store(chunks)
    console.print()

    # -- Bienvenue -----------------------------------------------------------
    display_welcome(len(documents), len(chunks))

    # -- Boucle de chat ------------------------------------------------------
    while True:
        console.print()
        try:
            question = console.input("[bold cyan]Question > [/bold cyan]").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Au revoir.[/dim]")
            break

        if not question:
            continue
        if question.lower() in ("quit", "exit", "q"):
            console.print("[dim]Au revoir.[/dim]")
            break

        # Recherche semantique
        with console.status("[bold green]Recherche dans les documents...[/bold green]"):
            results = semantic_search(collection, question, top_k=TOP_K)

        # Appel au LLM
        with console.status("[bold green]Reflexion en cours...[/bold green]"):
            answer = ask_llm(question, results)

        # Affichage de la reponse
        console.print(Panel(answer, title="Reponse", border_style="blue"))
        display_sources(results)


if __name__ == "__main__":
    main()
