KONNECT — Technical Knowledge RAG Platform

KONNECT is a local portfolio demo of a technical knowledge assistant. It answers questions using a small collection of technical documents and returns source references.

This is a local implementation for learning and interviews. It is not an enterprise production deployment.

## What it demonstrates

- FastAPI endpoints with Pydantic request validation
- Plain-text document loading and overlapping chunking
- Sentence Transformers embeddings and ChromaDB persistence
- BM25 keyword retrieval and vector search
- Reciprocal Rank Fusion (RRF) to combine ranked results
- CrossEncoder reranking
- Grounded answer generation through local Ollama with Qwen 2.5 3B
- A small browser interface with answer and source display
- Docker packaging with persistent Chroma and Hugging Face cache volumes

## Request flow

1. At app startup, KONNECT loads `.txt` documents from `data/sample_docs/`, chunks them, embeds the chunks, and stores them in ChromaDB.
2. For each question, it runs BM25 and vector retrieval.
3. RRF combines the ranked results.
4. A CrossEncoder reranks the candidates.
5. The selected passages go to Ollama with instructions to answer from the supplied context and cite the source.
6. The API returns the answer and source list.

## Requirements

- Python 3.13
- Ollama with the `qwen2.5:3b` model available
- Docker Desktop for the container setup

The embedding and reranker models download from Hugging Face the first time they are used. Docker Compose keeps the Hugging Face cache in a named volume.

## Run locally on Windows

Create a virtual environment and install the locked dependencies:

```powershell
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements-lock.txt
```

Make sure Ollama is running and that the model is available:

```powershell
ollama list
```

If needed, download the model:

```powershell
ollama pull qwen2.5:3b
```

Start the API:

```powershell
.\venv\Scripts\python.exe -m uvicorn app.main:app --reload
```

Open `http://127.0.0.1:8000` for the browser interface. The health endpoint is `http://127.0.0.1:8000/health`; the interactive API documentation is at `http://127.0.0.1:8000/docs`.

## Run with Docker Compose

Make sure Docker Desktop and Ollama are running. From the project root:

```powershell
docker compose build
docker compose up
```

Open `http://127.0.0.1:8000`. The Compose configuration connects the app container to Ollama on the host through `host.docker.internal:11434`.

Stop the running container with `Ctrl+C`. To stop and remove the Compose container and network while keeping named data volumes:

```powershell
docker compose down
```

## API request

`POST /ask` accepts a JSON body like this:

```json
{
  "query": "How does Reciprocal Rank Fusion combine ranked results?",
    "candidate_k": 5,
      "top_k": 3
      }
      ```

      The response contains an `answer` and a `sources` list.

      ## Checks and evaluation

      Run the automated checks:

      ```powershell
      .\venv\Scripts\python.exe -m pytest -v
      ```

      Run the sample retrieval evaluation from the project root:

      ```powershell
      .\venv\Scripts\python.exe -m evaluation.run_retrieval_eval
      ```

      The included evaluation has three questions and checks whether the expected chunk ranks first. The current sample run returned 3/3 hits. This is a small demonstration check, not a broad measure of retrieval quality.

      ## Current limitations

      - The sample collection contains one small `.txt` document.
      - PDF ingestion and user document uploads are not implemented.
      - The evaluation set has only three questions.
      - The application has no authentication or multi-user controls.
      - The models and vector store run locally; performance depends on the host machine.
      - A source citation points to retrieved evidence, but it does not guarantee that every answer claim is correct.
      - Azure OpenAI, AKS, CI/CD, and enterprise production deployment are not implemented or claimed.

      ## Project structure

      ```text
      app/
        api/
	  core/
	    retrieval/
	      schemas/
	        services/
		  static/
		    storage/
		    data/
		      sample_docs/
		      evaluation/
		      tests/
		      ```
