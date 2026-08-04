/**
 * OpenAI and OpenRouter (NVIDIA Nemotron) operations.
 */
import { config, getOpenAIClient, getOpenRouterClient } from "./config.js";

/* ── Embeddings ──────────────────────────────────────────────────────────────── */

/** Embed a single text and return the vector. */
export async function embedText(text) {
  const client = getOpenAIClient();
  const response = await client.embeddings.create({
    model: config.embeddingModel,
    input: text,
    dimensions: config.embeddingDimensions,
    encoding_format: "float",
  });
  return response.data[0].embedding;
}

/** Embed multiple texts and return vectors in input order. */
export async function embedTexts(texts) {
  const client = getOpenAIClient();
  const response = await client.embeddings.create({
    model: config.embeddingModel,
    input: texts,
    dimensions: config.embeddingDimensions,
    encoding_format: "float",
  });
  return response.data
    .sort((a, b) => a.index - b.index)
    .map(({ embedding }) => embedding);
}

/* ── Chat (OpenAI) ───────────────────────────────────────────────────────────── */

/** Structured JSON response via the Responses API. */
export async function structuredChat(name, schema, instructions, input) {
  const client = getOpenAIClient();
  const response = await client.responses.create({
    model: config.chatModel,
    instructions,
    input,
    text: {
      format: {
        type: "json_schema",
        name,
        strict: true,
        schema,
      },
    },
  });
  return JSON.parse(response.output_text);
}

/** Plain chat completion returning text. */
export async function chat(messages, { model, temperature } = {}) {
  const client = getOpenAIClient();
  const response = await client.chat.completions.create({
    model: model ?? config.chatModel,
    messages,
    temperature: temperature ?? 0.3,
  });
  return response.choices[0].message.content;
}

/** Streaming chat completion — returns an async iterator. */
export async function chatStream(messages, { model, temperature } = {}) {
  const client = getOpenAIClient();
  return client.chat.completions.create({
    model: model ?? config.chatModel,
    messages,
    temperature: temperature ?? 0.3,
    stream: true,
  });
}

/* ── Scoring (OpenRouter / NVIDIA Nemotron) ──────────────────────────────────── */

/** Check whether an OpenRouter API key is configured. */
export function isScoringAvailable() {
  return Boolean(process.env.OPENROUTER_API_KEY);
}

/** C-RAG scoring via OpenRouter Nemotron. */
export async function scoringChat(messages, { temperature } = {}) {
  const client = getOpenRouterClient();
  const response = await client.chat.completions.create({
    model: config.scoringModel,
    messages,
    temperature: temperature ?? 0.1,
  });
  return response.choices[0].message.content;
}
