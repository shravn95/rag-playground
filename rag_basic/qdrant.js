import { QdrantClient } from "@qdrant/js-client-rest";
import { randomUUID } from "node:crypto";
import "dotenv/config";

const DEFAULT_COLLECTION = process.env.QDRANT_COLLECTION ?? "documents";
const DEFAULT_BATCH_SIZE = 64;

const client = new QdrantClient({
  host: process.env.QDRANT_HOST ?? "localhost",
  port: Number(process.env.QDRANT_PORT ?? 6333),
  // Qdrant may not be reachable until the user actually starts indexing.
  checkCompatibility: false,
});

/**
 * Creates the collection if it does not already exist. A collection has one
 * fixed vector size, so an incompatible embedding model is rejected clearly.
 */
async function ensureCollection(collectionName, vectorSize, qdrant = client) {
  try {
    const collection = await qdrant.getCollection(collectionName);
    const vectors = collection.config.params.vectors;
    const existingSize = vectors?.size;

    if (typeof existingSize === "number" && existingSize !== vectorSize) {
      throw new Error(
        `Collection "${collectionName}" expects ${existingSize}-dimension vectors, ` +
          `but received ${vectorSize}-dimension vectors. Use a different collection ` +
          `or recreate this one.`,
      );
    }
    return false;
  } catch (error) {
    // The REST client throws for a missing collection. Re-throw other errors.
    if (error?.status !== 404 && error?.statusCode !== 404) {
      throw error;
    }
  }

  await qdrant.createCollection(collectionName, {
    vectors: { size: vectorSize, distance: "Cosine" },
  });
  return true;
}

/**
 * Stores indexed text chunks and their embeddings in Qdrant.
 */
async function storeVectors(indexedChunks, options = {}) {
  if (!Array.isArray(indexedChunks) || indexedChunks.length === 0) {
    return { collectionName: options.collectionName ?? DEFAULT_COLLECTION, stored: 0, created: false };
  }

  const collectionName = options.collectionName ?? DEFAULT_COLLECTION;
  const batchSize = options.batchSize ?? DEFAULT_BATCH_SIZE;
  const qdrant = options.client ?? client;
  const vectorSize = indexedChunks[0]?.embedding?.length;

  if (!Number.isInteger(vectorSize) || vectorSize === 0) {
    throw new TypeError("Each indexed chunk must contain a non-empty embedding array.");
  }
  if (indexedChunks.some(({ embedding }) => !Array.isArray(embedding) || embedding.length !== vectorSize)) {
    throw new TypeError("All embeddings must be arrays with the same dimensions.");
  }

  const created = await ensureCollection(collectionName, vectorSize, qdrant);
  const indexedAt = new Date().toISOString();

  for (let offset = 0; offset < indexedChunks.length; offset += batchSize) {
    const points = indexedChunks.slice(offset, offset + batchSize).map((chunk) => ({
      id: randomUUID(),
      vector: chunk.embedding,
      payload: {
        text: chunk.text,
        source: chunk.source,
        fileName: chunk.source.split(/[\\/]/).pop(),
        chunkIndex: chunk.chunkIndex,
        indexedAt,
      },
    }));

    await qdrant.upsert(collectionName, { wait: true, points });
  }

  return { collectionName, stored: indexedChunks.length, created };
}

export { client, ensureCollection, storeVectors };
export default storeVectors;
