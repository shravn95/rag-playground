/**
 * Qdrant vector database operations.
 */
import { config, getQdrantClient } from "./config.js";

/** Create the collection if it does not already exist. */
export async function ensureCollection(collectionName = config.collectionName) {
  const qdrant = getQdrantClient();
  const exists = await qdrant.collectionExists(collectionName);
  if (!exists.exists) {
    try {
      await qdrant.createCollection(collectionName, {
        vectors: { size: config.embeddingDimensions, distance: "Cosine" },
      });
    } catch (error) {
      const retry = await qdrant.collectionExists(collectionName);
      if (!retry.exists) throw error;
    }
  }
}

/** Similarity search returning scored points with payloads. */
export async function searchSimilar(vector, collectionName = config.collectionName, limit = config.retrievalLimit) {
  const qdrant = getQdrantClient();
  const result = await qdrant.query(collectionName, {
    query: vector,
    limit,
    with_payload: true,
    with_vector: false,
  });
  return result.points;
}

/** Scroll points filtered by source path. */
export async function scrollBySource(source, collectionName = config.collectionName) {
  const qdrant = getQdrantClient();
  return qdrant.scroll(collectionName, {
    filter: { must: [{ key: "source", match: { value: source } }] },
    limit: 1,
    with_payload: ["content_hash"],
    with_vector: false,
  });
}

/** Delete all points matching a source path. */
export async function deleteBySource(source, collectionName = config.collectionName) {
  const qdrant = getQdrantClient();
  await qdrant.delete(collectionName, {
    wait: true,
    filter: { must: [{ key: "source", match: { value: source } }] },
  });
}

/** Upsert a batch of points. */
export async function upsertPoints(points, collectionName = config.collectionName) {
  const qdrant = getQdrantClient();
  await qdrant.upsert(collectionName, { wait: true, points });
}

/** List all collection names. */
export async function listCollections() {
  const qdrant = getQdrantClient();
  const result = await qdrant.getCollections();
  return result.collections.map((c) => c.name);
}
