# rag

To install dependencies:

```bash
bun install
```

Set your OpenAI key in `.env`:

```bash
OPENAI_API_KEY=your_key_here
```

Start Qdrant (if it is not already running):

```bash
docker compose up -d
```

To run the interactive PDF indexer:

```bash
bun run index.js
```

Paste the path to a PDF when prompted. Its text chunks and embeddings are stored
in the `documents` Qdrant collection. Set `QDRANT_COLLECTION`, `QDRANT_HOST`,
or `QDRANT_PORT` in `.env` to override the defaults.

`bun start` opens a menu where you can upload a PDF or chat with indexed
documents. Chat sessions retain recent questions and answers, so follow-up
questions work until you type `back` to return to the menu or `exit` to quit.
Each answer is based on the five most similar chunks retrieved from Qdrant. Set
`OPENAI_CHAT_MODEL` in `.env` to use a different chat model.

This project was created using `bun init` in bun v1.3.14. [Bun](https://bun.com) is a fast all-in-one JavaScript runtime.
