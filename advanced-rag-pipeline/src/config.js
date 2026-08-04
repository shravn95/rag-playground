import OpenAI from "openai";
import { QdrantClient } from "@qdrant/js-client-rest";

const collectionNames = (process.env.QDRANT_COLLECTIONS ?? process.env.QDRANT_COLLECTION ?? "rag_documents")
  .split(",")
  .map((name) => name.trim())
  .filter(Boolean);

export const config = {
  // Qdrant
  collectionName: collectionNames[0],
  collections: collectionNames,
  qdrantUrl: process.env.QDRANT_URL ?? "http://localhost:6333",

  // Embeddings
  embeddingModel: process.env.OPENAI_EMBEDDING_MODEL ?? "text-embedding-3-small",
  embeddingDimensions: Number(process.env.EMBEDDING_DIMENSIONS ?? 1536),

  // Chunking
  chunkSize: Number(process.env.CHUNK_SIZE ?? 1_000),
  chunkOverlap: Number(process.env.CHUNK_OVERLAP ?? 150),

  // Batching
  embedBatchSize: Number(process.env.EMBED_BATCH_SIZE ?? 96),
  upsertBatchSize: Number(process.env.UPSERT_BATCH_SIZE ?? 100),

  // Redis
  redisUrl: process.env.REDIS_URL ?? "redis://localhost:6379",

  // OpenAI Chat
  chatModel: process.env.OPENAI_CHAT_MODEL ?? "gpt-4o-mini",

  // OpenRouter (C-RAG scoring with NVIDIA Nemotron)
  openRouterBaseUrl: process.env.OPENROUTER_BASE_URL ?? "https://openrouter.ai/api/v1",
  scoringModel: process.env.SCORING_MODEL ?? "nvidia/llama-3.1-nemotron-70b-instruct:free",

  // Query pipeline
  retrievalLimit: Number(process.env.RETRIEVAL_LIMIT ?? 12),
  topK: Number(process.env.TOP_K ?? 6),
  rrfK: Number(process.env.RRF_K ?? 60),
  cragScoreThreshold: Number(process.env.CRAG_SCORE_THRESHOLD ?? 0.78),
  maxQueryRetries: Number(process.env.MAX_QUERY_RETRIES ?? 3),

  // Worker
  workerConcurrency: Number(process.env.WORKER_CONCURRENCY ?? 2),
};

/* ── Validation ──────────────────────────────────────────────────────────────── */

export function requirePositiveInteger(value, name) {
  if (!Number.isInteger(value) || value < 1) {
    throw new Error(`${name} must be a positive integer.`);
  }
}

export function assertConfiguration() {
  requirePositiveInteger(config.chunkSize, "CHUNK_SIZE");
  requirePositiveInteger(config.embeddingDimensions, "EMBEDDING_DIMENSIONS");
  requirePositiveInteger(config.embedBatchSize, "EMBED_BATCH_SIZE");
  requirePositiveInteger(config.upsertBatchSize, "UPSERT_BATCH_SIZE");
  if (
    !Number.isInteger(config.chunkOverlap) ||
    config.chunkOverlap < 0 ||
    config.chunkOverlap >= config.chunkSize
  ) {
    throw new Error("CHUNK_OVERLAP must be non-negative and smaller than CHUNK_SIZE.");
  }
}

/* ── Client factories (lazy singletons) ──────────────────────────────────────── */

let _openai;
let _qdrant;
let _router;

export function getOpenAIClient() {
  if (!_openai) {
    if (!process.env.OPENAI_API_KEY) throw new Error("OPENAI_API_KEY is required.");
    _openai = new OpenAI({ apiKey: process.env.OPENAI_API_KEY });
  }
  return _openai;
}

export function getQdrantClient() {
  if (!_qdrant) {
    _qdrant = new QdrantClient({ url: config.qdrantUrl, apiKey: process.env.QDRANT_API_KEY });
  }
  return _qdrant;
}

export function getOpenRouterClient() {
  if (!_router) {
    if (!process.env.OPENROUTER_API_KEY) {
      throw new Error("OPENROUTER_API_KEY is required for C-RAG scoring.");
    }
    _router = new OpenAI({
      apiKey: process.env.OPENROUTER_API_KEY,
      baseURL: config.openRouterBaseUrl,
    });
  }
  return _router;
}

/** Legacy helper kept for backward compat with indexer. */
export function createClients() {
  return { openai: getOpenAIClient(), qdrant: getQdrantClient() };
}

/* ── Redis connection ────────────────────────────────────────────────────────── */

export function redisConnection(forWorker = false) {
  const url = new URL(config.redisUrl);
  if (url.protocol !== "redis:") throw new Error("REDIS_URL must use the redis:// protocol.");
  const connection = {
    host: url.hostname,
    port: Number(url.port || 6379),
    ...(url.username ? { username: decodeURIComponent(url.username) } : {}),
    ...(url.password ? { password: decodeURIComponent(url.password) } : {}),
    ...(url.pathname.length > 1 ? { db: Number(url.pathname.slice(1)) } : {}),
  };
  return forWorker ? { ...connection, maxRetriesPerRequest: null } : connection;
}
