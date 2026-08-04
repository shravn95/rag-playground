# Advanced RAG Pipeline

The project currently implements the **indexing phase** only. It extracts text from PDFs, DOC/DOCX, Markdown/README, and text files; chunks it; creates OpenAI embeddings; and persists the vectors in Qdrant. BullMQ and Redis make indexing asynchronous.

## Setup

```bash
cp .env.example .env
# Add OPENAI_API_KEY to .env
bun install
docker compose up -d --build
```

## Index documents

Run the worker in one terminal:

```bash
bun run worker
```

Queue a single file or directory in another:

```bash
bun run index -- ./documents
```

Or use the terminal interface:

```bash
bun run cli
```

Inside it, use `/index ./documents`, `/status`, `/help`, and `/exit`. Natural-language queries deliberately return a placeholder until the query phase is built.

## Supported files

`.pdf`, `.doc`, `.docx`, `.md`, `.markdown`, and `.txt` are indexed recursively. Each stored Qdrant point includes the source path, filename, chunk index, original chunk text, and indexing time.
