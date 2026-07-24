import OpenAI from "openai";
import { PDFParse } from "pdf-parse";
import "dotenv/config";

const DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small";

const openai = new OpenAI({
  apiKey: process.env.OPENAI_API_KEY,
});

function chunkText(text, { chunkSize = 1200, chunkOverlap = 200 } = {}) {
  if (typeof text !== "string" || text.trim().length === 0) {
    return [];
  }

  const chunks = [];
  let start = 0;

  while (start < text.length) {
    const end = Math.min(start + chunkSize, text.length);
    const chunk = text.slice(start, end).trim();

    if (chunk) {
      chunks.push(chunk);
    }

    if (end >= text.length) {
      break;
    }

    start = Math.max(end - chunkOverlap, start + 1);
  }

  return chunks;
}

async function extractTextFromFile(filePath) {
  const file = Bun.file(filePath);
  const extension = filePath.toLowerCase().split(".").pop();

  if (extension === "pdf") {
    const buffer = await file.arrayBuffer();
    const parser = new PDFParse({ data: Buffer.from(buffer) });

    try {
      const result = await parser.getText();
      return result.text ?? "";
    } finally {
      await parser.destroy(); // always free memory
    }
  }

  return await file.text();
}

async function createVectorEmbeddings(
  chunks,
  { model = DEFAULT_EMBEDDING_MODEL } = {},
) {
  if (!Array.isArray(chunks) || chunks.length === 0) {
    return [];
  }
  const response = await openai.embeddings.create({
    model,
    input: chunks,
  });

  return response.data.map((item, index) => ({
    chunkIndex: index,
    embedding: item.embedding,
    text: chunks[index],
  }));
}

async function indexData(filePaths, options = {}) {
  if (!Array.isArray(filePaths)) {
    throw new TypeError("indexData expects an array of file paths.");
  }

  const {
    chunkSize = 1200,
    chunkOverlap = 200,
    model = DEFAULT_EMBEDDING_MODEL,
  } = options;
  const indexedChunks = [];

  for (const filePath of filePaths) {
    const sourceText = await extractTextFromFile(filePath);
    const chunks = chunkText(sourceText, { chunkSize, chunkOverlap });

    if (chunks.length === 0) {
      continue;
    }

    const embeddings = await createVectorEmbeddings(chunks, { model });

    for (const item of embeddings) {
      indexedChunks.push({
        chunkIndex: item.chunkIndex,
        embedding: item.embedding,
        source: filePath,
        text: item.text,
      });
    }
  }

  return indexedChunks;
}

export { chunkText, createVectorEmbeddings, extractTextFromFile, indexData };
export default indexData;
