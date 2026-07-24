import OpenAI from "openai";
import "dotenv/config";
import { client as qdrant } from "./qdrant.js";

const DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small";
const DEFAULT_COLLECTION = process.env.QDRANT_COLLECTION ?? "documents";

const openai = new OpenAI({ apiKey: process.env.OPENAI_API_KEY });

async function createVectorEmbeddings(
  chunks,
  { model = DEFAULT_EMBEDDING_MODEL, client = openai } = {},
) {
  if (!Array.isArray(chunks) || chunks.length === 0) return [];

  const response = await client.embeddings.create({ model, input: chunks });
  return response.data.map((item) => item.embedding);
}

async function similaritySearch(
  query,
  options = {},
  legacyTopK,
) {
  if (typeof query !== "string" || !query.trim()) {
    throw new TypeError("A non-empty query is required.");
  }

  // Also support the original signature: similaritySearch(query, collectionName, topK).
  if (typeof options === "string") {
    options = { collectionName: options, topK: legacyTopK ?? 5 };
  }

  const {
    collectionName = DEFAULT_COLLECTION,
    topK = 5,
    embeddingModel = DEFAULT_EMBEDDING_MODEL,
    openaiClient = openai,
    qdrantClient = qdrant,
  } = options;

  const response = await openaiClient.embeddings.create({
    model: embeddingModel,
    input: query,
  });
  const queryEmbedding = response.data?.[0]?.embedding;
  if (!queryEmbedding) throw new Error("Failed to create an embedding for the question.");

  return qdrantClient.search(collectionName, {
    vector: queryEmbedding,
    limit: topK,
    with_payload: true,
  });
}

function buildContext(searchResults) {
  return searchResults
    .filter((result) => typeof result.payload?.text === "string")
    .map(
      (result, index) =>
        `[Source ${index + 1}: ${result.payload.fileName ?? result.payload.source ?? "unknown"}, ` +
        `chunk ${result.payload.chunkIndex ?? "unknown"}]\n${result.payload.text}`,
    )
    .join("\n\n");
}

export {
  buildContext,
  createVectorEmbeddings,
  similaritySearch,
};
