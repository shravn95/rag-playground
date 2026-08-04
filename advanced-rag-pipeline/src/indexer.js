/**
 * Document indexing pipeline: read → chunk → embed → store.
 *
 * Run `bun run worker` to process jobs, then `bun run index -- ./documents`
 * to enqueue a file or a directory.
 */
import { createHash } from "node:crypto";
import { readdir, stat } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { Worker } from "bullmq";
import { parseOffice } from "officeparser";

import {
  config,
  requirePositiveInteger,
  assertConfiguration,
  redisConnection,
} from "./config.js";
import { ensureCollection, upsertPoints, scrollBySource, deleteBySource } from "./qdrant.js";
import { embedTexts } from "./openai.js";
import { createIndexQueue, createQueueEvents, indexJobId } from "./queue.js";

export const SUPPORTED_EXTENSIONS = new Set([
  ".pdf", ".doc", ".docx", ".md", ".markdown", ".txt",
]);

function normaliseText(text) {
  return text
    .replace(/\r\n?/g, "\n")
    .replace(/[^\S\n]+/g, " ")
    .replace(/\n{3,}/g, "\n\n")
    .trim();
}

/** Parse PDFs, DOC/DOCX files, Markdown, and plain text. */
export async function readDocument(filePath) {
  const extension = path.extname(filePath).toLowerCase();
  if (!SUPPORTED_EXTENSIONS.has(extension)) {
    throw new Error(`Unsupported document type: ${extension || "no extension"}`);
  }

  // Text formats: read directly to preserve Markdown headings for better chunking.
  if ([".txt", ".md", ".markdown"].includes(extension)) {
    const text = normaliseText(await Bun.file(filePath).text());
    if (!text) throw new Error(`No extractable text found in ${filePath}`);
    return text;
  }

  const document = await parseOffice(filePath, {
    ...(extension === ".doc" ? {} : { fileType: extension.slice(1) }),
    includeRawContent: false,
  });
  const text = normaliseText(document.toText());
  if (!text) throw new Error(`No extractable text found in ${filePath}`);
  return text;
}

/** Split text on natural boundaries with a fixed-size fallback. */
export function chunkText(text, chunkSize = config.chunkSize, chunkOverlap = config.chunkOverlap) {
  requirePositiveInteger(chunkSize, "chunkSize");
  if (!Number.isInteger(chunkOverlap) || chunkOverlap < 0 || chunkOverlap >= chunkSize) {
    throw new Error("chunkOverlap must be non-negative and smaller than chunkSize.");
  }

  const source = normaliseText(text);
  if (!source) return [];

  const chunks = [];
  let start = 0;
  while (start < source.length) {
    let end = Math.min(start + chunkSize, source.length);
    if (end < source.length) {
      const boundary = Math.max(
        source.lastIndexOf("\n\n", end),
        source.lastIndexOf(". ", end),
        source.lastIndexOf(" ", end),
      );
      if (boundary > start + Math.floor(chunkSize * 0.5)) end = boundary + 1;
    }

    const chunk = source.slice(start, end).trim();
    if (chunk) chunks.push(chunk);
    if (end >= source.length) break;
    start = end - chunkOverlap;
  }
  return chunks;
}

function stablePointId(sourcePath, chunkIndex) {
  const hex = createHash("sha256").update(`${sourcePath}:${chunkIndex}`).digest("hex");
  // A deterministic RFC 4122 UUID makes re-indexing an upsert rather than a duplicate.
  return `${hex.slice(0, 8)}-${hex.slice(8, 12)}-5${hex.slice(13, 16)}-a${hex.slice(17, 20)}-${hex.slice(20, 32)}`;
}

async function forEachBatch(items, size, callback) {
  for (let start = 0; start < items.length; start += size) {
    await callback(items.slice(start, start + size), start);
  }
}

async function fileContentHash(filePath) {
  return createHash("sha256")
    .update(new Uint8Array(await Bun.file(filePath).arrayBuffer()))
    .digest("hex");
}

async function isAlreadyIndexed(source, contentHash) {
  const result = await scrollBySource(source);
  return result.points[0]?.payload?.content_hash === contentHash;
}

/** Index one file, skip unchanged content, and replace all stale chunks when it changes. */
export async function indexFile(filePath, onProgress = async () => {}) {
  assertConfiguration();
  const absolutePath = path.resolve(filePath);
  const fileInfo = await stat(absolutePath);
  if (!fileInfo.isFile()) throw new Error(`Not a file: ${filePath}`);

  await onProgress({ phase: "reading" });
  const contentHash = await fileContentHash(absolutePath);
  const chunks = chunkText(await readDocument(absolutePath));
  await onProgress({ phase: "checking", completedChunks: 0, totalChunks: chunks.length });

  await ensureCollection();
  if (await isAlreadyIndexed(absolutePath, contentHash)) {
    await onProgress({ phase: "skipped", completedChunks: chunks.length, totalChunks: chunks.length });
    return { filePath: absolutePath, chunks: chunks.length, skipped: true };
  }

  await onProgress({ phase: "replacing", completedChunks: 0, totalChunks: chunks.length });
  await deleteBySource(absolutePath);
  const indexedAt = new Date().toISOString();

  await forEachBatch(chunks, config.embedBatchSize, async (chunkBatch, offset) => {
    const vectors = await embedTexts(chunkBatch);
    const points = vectors.map((vector, index) => ({
      id: stablePointId(absolutePath, offset + index),
      vector,
      payload: {
        source: absolutePath,
        filename: path.basename(absolutePath),
        chunk_index: offset + index,
        text: chunkBatch[index],
        indexed_at: indexedAt,
        content_hash: contentHash,
      },
    }));
    await forEachBatch(points, config.upsertBatchSize, (batch) => upsertPoints(batch));
    await onProgress({
      phase: "indexing",
      completedChunks: offset + chunkBatch.length,
      totalChunks: chunks.length,
    });
  });

  return { filePath: absolutePath, chunks: chunks.length };
}

/** Return supported files in a file or recursively in a directory. */
export async function collectFiles(targetPath) {
  const absolutePath = path.resolve(targetPath);
  const info = await stat(absolutePath);
  if (info.isFile()) {
    return SUPPORTED_EXTENSIONS.has(path.extname(absolutePath).toLowerCase()) ? [absolutePath] : [];
  }

  const files = [];
  for (const entry of await readdir(absolutePath, { withFileTypes: true })) {
    if (entry.name === "node_modules" || entry.name.startsWith(".")) continue;
    const child = path.join(absolutePath, entry.name);
    if (entry.isDirectory()) files.push(...await collectFiles(child));
    else if (entry.isFile() && SUPPORTED_EXTENSIONS.has(path.extname(entry.name).toLowerCase())) {
      files.push(child);
    }
  }
  return files;
}

export function startWorker() {
  const worker = new Worker(
    "document-indexing",
    async (job) => indexFile(job.data.filePath, (progress) => job.updateProgress(progress)),
    { connection: redisConnection(true), concurrency: config.workerConcurrency },
  );
  worker.on("completed", (job, result) =>
    console.log(
      result.skipped
        ? `Skipped unchanged ${job.data.filePath}`
        : `Indexed ${result.chunks} chunks from ${job.data.filePath}`,
    ),
  );
  worker.on("failed", (job, error) =>
    console.error(`Failed to index ${job?.data?.filePath ?? "job"}: ${error.message}`),
  );
  return worker;
}

export async function enqueuePath(targetPath) {
  const files = await collectFiles(targetPath);
  if (!files.length) throw new Error("No supported documents found.");
  const queue = createIndexQueue();
  try {
    await queue.addBulk(
      files.map((filePath) => ({
        name: "index-document",
        data: { filePath },
        opts: { jobId: indexJobId(filePath), attempts: 3, backoff: { type: "exponential", delay: 1_000 } },
      })),
    );
  } finally {
    await queue.close();
  }
  return files.length;
}

/** Queue a path and stream worker progress until every job finishes. */
export async function enqueuePathWithProgress(targetPath, onProgress = () => {}) {
  const files = await collectFiles(targetPath);
  if (!files.length) throw new Error("No supported documents found.");

  const jobs = new Map(files.map((filePath) => [indexJobId(filePath), filePath]));
  const pending = new Set(jobs.keys());
  const queue = createIndexQueue();
  const events = createQueueEvents();

  try {
    await events.waitUntilReady();
    const report = (type, event) => {
      const filePath = jobs.get(event.jobId);
      if (filePath) onProgress({ type, filePath, ...event });
    };

    const outcomes = { completed: [], failed: [] };
    const completion = new Promise((resolve) => {
      const finish = (type, event) => {
        if (!pending.delete(event.jobId)) return;
        outcomes[type === "completed" ? "completed" : "failed"].push(event);
        report(type, event);
        if (!pending.size) resolve();
      };
      events.on("active", (event) => report("active", event));
      events.on("progress", (event) => report("progress", event));
      events.on("completed", (event) => finish("completed", event));
      events.on("failed", (event) => finish("failed", event));
    });

    await queue.addBulk(
      [...jobs].map(([jobId, filePath]) => ({
        name: "index-document",
        data: { filePath },
        opts: { jobId, attempts: 3, backoff: { type: "exponential", delay: 1_000 } },
      })),
    );
    onProgress({ type: "queued", totalFiles: files.length, files });
    await completion;
    return { total: files.length, ...outcomes };
  } finally {
    await Promise.all([events.close(), queue.close()]);
  }
}

async function main() {
  const [command, targetPath] = process.argv.slice(2);
  if (command === "worker") {
    startWorker();
    console.log("Index worker is listening for document-indexing jobs.");
    return;
  }
  if (command === "index" && targetPath) {
    const count = await enqueuePath(targetPath);
    console.log(`Queued ${count} document${count === 1 ? "" : "s"}.`);
    return;
  }
  console.error("Usage: bun run indexer.js worker | bun run indexer.js index <file-or-directory>");
  process.exitCode = 1;
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  main().catch((error) => {
    console.error(error.message);
    process.exitCode = 1;
  });
}
