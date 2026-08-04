/**
 * BullMQ queue and event helpers for the indexing pipeline.
 */
import { createHash, randomUUID } from "node:crypto";
import { Queue, QueueEvents } from "bullmq";
import { redisConnection } from "./config.js";

const QUEUE_NAME = "document-indexing";

export function createIndexQueue() {
  return new Queue(QUEUE_NAME, { connection: redisConnection() });
}

export function createQueueEvents() {
  return new QueueEvents(QUEUE_NAME, { connection: redisConnection() });
}

export function indexJobId(filePath) {
  return createHash("sha256").update(`${filePath}:${randomUUID()}`).digest("hex");
}
