/**
 * Query pipeline: understand → route → retrieve → rank → generate → score → retry.
 *
 * Uses OpenAI gpt-4o-mini for understanding and generation,
 * OpenRouter NVIDIA Nemotron for C-RAG scoring.
 */
import { config } from "./config.js";
import {
  embedTexts,
  structuredChat,
  chatStream,
  isScoringAvailable,
  scoringChat,
} from "./openai.js";
import { ensureCollection, searchSimilar } from "./qdrant.js";

/* ── Schemas for structured outputs ──────────────────────────────────────────── */

const analysisSchema = {
  type: "object",
  additionalProperties: false,
  properties: {
    stepBackQuestion: { type: "string" },
    rewrittenQuery: { type: "string" },
    hydeDocument: { type: "string" },
    subQuestions: { type: "array", items: { type: "string" } },
    collection: { type: "string" },
  },
  required: [
    "stepBackQuestion",
    "rewrittenQuery",
    "hydeDocument",
    "subQuestions",
    "collection",
  ],
};

const evaluationSchema = {
  type: "object",
  additionalProperties: false,
  properties: {
    score: { type: "number" },
    faithfulness: { type: "number" },
    relevance: { type: "number" },
    completeness: { type: "number" },
    valid: { type: "boolean" },
    reasoning: { type: "string" },
    suggestions: { type: "array", items: { type: "string" } },
  },
  required: [
    "score",
    "faithfulness",
    "relevance",
    "completeness",
    "valid",
    "reasoning",
    "suggestions",
  ],
};

/* ── Phase 1: Query Understanding ────────────────────────────────────────────── */

/**
 * Analyse the user query in one structured call:
 * step-back prompting, prompt rewriting, HyDE, sub-question decomposition,
 * and collection routing.
 */
export async function analyzeQuery(question, suggestions = []) {
  const collections = config.collections.join(", ");
  const analysis = await structuredChat(
    "query_analysis",
    analysisSchema,
    [
      "You are an advanced RAG query optimizer. Given a user question, produce ALL of these:",
      "1. stepBackQuestion — a broader, more abstract version that retrieves wider context.",
      "2. rewrittenQuery — a precise, search-optimized rewrite of the original question.",
      "3. hydeDocument — a short (2-3 sentence) hypothetical passage that directly answers the question, written as if extracted from a real document.",
      "4. subQuestions — up to 3 independent sub-questions that together cover the original.",
      "5. collection — route to the single best collection from the list.",
      "Do NOT answer the user question itself.",
    ].join(" "),
    `Question: ${question}\nAvailable collections: ${collections}\nPrevious evaluator suggestions: ${suggestions.join("; ") || "none"}`,
  );
  return {
    ...analysis,
    collection: config.collections.includes(analysis.collection)
      ? analysis.collection
      : config.collectionName,
  };
}

/* ── Phase 2: Multi-Query Retrieval ──────────────────────────────────────────── */

/**
 * Run similarity search with every query variant against the target collection.
 * Returns an array of result-sets (one per query variant).
 */
async function multiRetrieve(analysis) {
  const queryTexts = [
    analysis.rewrittenQuery,
    analysis.hydeDocument,
    analysis.stepBackQuestion,
    ...analysis.subQuestions,
  ].filter(Boolean);

  await ensureCollection(analysis.collection);
  const vectors = await embedTexts(queryTexts);

  const resultSets = await Promise.all(
    vectors.map((vector) =>
      searchSimilar(vector, analysis.collection, config.retrievalLimit),
    ),
  );
  return { queryTexts, resultSets };
}

/* ── Phase 3: Reciprocal Rank Fusion ─────────────────────────────────────────── */

export function reciprocalRankFusion(resultSets, topK = config.topK) {
  const fused = new Map();
  for (const results of resultSets) {
    results.forEach((point, rank) => {
      const id = String(point.id);
      const current = fused.get(id) ?? { ...point, rrfScore: 0 };
      current.rrfScore += 1 / (config.rrfK + rank + 1);
      fused.set(id, current);
    });
  }
  return [...fused.values()]
    .sort((a, b) => b.rrfScore - a.rrfScore)
    .slice(0, topK);
}

/* ── Phase 4: Response Generation ────────────────────────────────────────────── */

function buildContext(points) {
  return points
    .map((point, i) => {
      const p = point.payload ?? {};
      return `[${i + 1}] ${p.filename ?? p.source ?? "document"}\n${p.text ?? ""}`;
    })
    .join("\n\n");
}

/**
 * Generate a streaming response grounded in the retrieved context.
 * Returns an async iterator of text deltas.
 */
async function generateStream(question, points, suggestions) {
  const context = buildContext(points);
  return chatStream([
    {
      role: "system",
      content: [
        "You are a precise, knowledgeable assistant.",
        "Answer ONLY from the supplied context documents.",
        "Cite references using bracketed numbers like [1].",
        "If the context is insufficient, say so clearly.",
        suggestions.length
          ? `\nIMPORTANT — apply these evaluator suggestions to improve your answer:\n${suggestions.map((s, i) => `${i + 1}. ${s}`).join("\n")}`
          : "",
      ].join(" "),
    },
    {
      role: "user",
      content: `Question: ${question}\n\nContext:\n${context}`,
    },
  ]);
}

/* ── Phase 5: C-RAG Scoring ──────────────────────────────────────────────────── */

/**
 * Score the response with the Nemotron model on four dimensions:
 * faithfulness, relevance, completeness, and overall score (0-1 each).
 */
async function scoreWithNemotron(question, response, points) {
  const contextExcerpt = points
    .slice(0, 4)
    .map((p, i) => `[${i + 1}] ${(p.payload?.text ?? "").slice(0, 300)}`)
    .join("\n");

  const raw = await scoringChat([
    {
      role: "system",
      content: [
        "You are a Corrective-RAG evaluator. Score the AI response on four dimensions, each from 0.0 to 1.0:",
        "• faithfulness — is it grounded in the provided context?",
        "• relevance — does it actually answer the question?",
        "• completeness — does it cover all aspects?",
        "• score — overall quality (weighted average of above).",
        '"Set "valid" to true only when score >= 0.78.',
        "Provide specific, actionable suggestions to improve retrieval and response on the next attempt.",
        "Respond with ONLY valid JSON matching this schema (no markdown fences):",
        JSON.stringify(evaluationSchema),
      ].join("\n"),
    },
    {
      role: "user",
      content: `Question: ${question}\n\nAI Response:\n${response}\n\nContext excerpts:\n${contextExcerpt}`,
    },
  ]);

  try {
    const cleaned = raw.replace(/```json\n?|\n?```/g, "").trim();
    return JSON.parse(cleaned);
  } catch {
    return {
      score: 0.5,
      faithfulness: 0.5,
      relevance: 0.5,
      completeness: 0.5,
      valid: false,
      reasoning: "Could not parse evaluator response.",
      suggestions: ["Retry with clearer context."],
    };
  }
}

/**
 * Fallback: score using OpenAI when OpenRouter is not configured.
 */
async function scoreWithOpenAI(question, response, points) {
  return structuredChat(
    "rag_evaluation",
    evaluationSchema,
    [
      "You are a corrective RAG evaluator.",
      "Score grounding (faithfulness), relevance, and completeness from 0 to 1.",
      "Compute an overall score as the weighted average.",
      "Mark valid only when score >= 0.78.",
      "Give specific, actionable suggestions to improve the next attempt.",
    ].join(" "),
    `Question: ${question}\nResponse: ${response}\n\nContext:\n${buildContext(points)}`,
  );
}

/* ── Main Pipeline ───────────────────────────────────────────────────────────── */

/**
 * Execute the full query pipeline with C-RAG retry loop.
 *
 * @param {string} question — the user's question
 * @param {(event: object) => void} onProgress — callback for CLI visualization
 * @returns {Promise<object>} — final result with response, score, attempts
 */
export async function answerQuery(question, onProgress = () => {}) {
  if (!question.trim()) throw new Error("Enter a question.");

  const useNemotron = isScoringAvailable();
  let suggestions = [];
  let last;

  for (let attempt = 1; attempt <= config.maxQueryRetries + 1; attempt++) {
    // ── 1. Query Understanding ──────────────────────────────────────────────
    onProgress({
      phase: "analyzing",
      detail: attempt > 1
        ? `Re-analyzing with evaluator feedback (attempt ${attempt})…`
        : "Analyzing your question…",
      attempt,
    });
    const analysis = await analyzeQuery(question, suggestions);
    onProgress({
      phase: "analyzed",
      detail: "Query analysis complete",
      analysis,
      attempt,
    });

    // ── 2. Retrieval ────────────────────────────────────────────────────────
    onProgress({
      phase: "retrieving",
      detail: `Searching ${analysis.collection}…`,
      collection: analysis.collection,
      attempt,
    });
    const { queryTexts, resultSets } = await multiRetrieve(analysis);

    // ── 3. Reciprocal Rank Fusion ───────────────────────────────────────────
    onProgress({
      phase: "ranking",
      detail: `Ranking across ${queryTexts.length} query variants…`,
      attempt,
    });
    const topDocs = reciprocalRankFusion(resultSets);

    if (!topDocs.length) {
      onProgress({ phase: "no_results", detail: "No relevant documents found.", attempt });
      throw new Error("No relevant documents found. Try indexing more files.");
    }
    onProgress({
      phase: "ranked",
      detail: `Selected top ${topDocs.length} documents`,
      documents: topDocs,
      attempt,
    });

    // ── 4. Streaming Response ───────────────────────────────────────────────
    onProgress({
      phase: "generating",
      detail: `Generating response (attempt ${attempt})…`,
      attempt,
    });
    const stream = await generateStream(question, topDocs, suggestions);
    let responseText = "";
    for await (const chunk of stream) {
      const delta = chunk.choices[0]?.delta?.content ?? "";
      if (delta) {
        responseText += delta;
        onProgress({ phase: "streaming", delta, fullText: responseText, attempt });
      }
    }
    onProgress({ phase: "stream_end", fullText: responseText, attempt });

    // ── 5. C-RAG Scoring ────────────────────────────────────────────────────
    onProgress({
      phase: "scoring",
      detail: useNemotron
        ? "Scoring with NVIDIA Nemotron…"
        : "Scoring response quality…",
      attempt,
    });

    let evaluation;
    try {
      evaluation = useNemotron
        ? await scoreWithNemotron(question, responseText, topDocs)
        : await scoreWithOpenAI(question, responseText, topDocs);
    } catch (err) {
      evaluation = {
        score: 0.7,
        faithfulness: 0.7,
        relevance: 0.7,
        completeness: 0.7,
        valid: true,
        reasoning: `Scoring unavailable: ${err.message}`,
        suggestions: [],
      };
      onProgress({ phase: "scoring_failed", detail: err.message, attempt });
    }

    last = {
      response: responseText,
      analysis,
      documents: topDocs,
      evaluation,
      attempt,
    };

    onProgress({
      phase: "scored",
      evaluation,
      attempt,
    });

    // ── Accept or Retry ─────────────────────────────────────────────────────
    if (evaluation.valid && evaluation.score >= config.cragScoreThreshold) {
      onProgress({ phase: "complete", accepted: true, attempt });
      return { ...last, accepted: true };
    }

    if (attempt <= config.maxQueryRetries) {
      suggestions = evaluation.suggestions ?? [];
      onProgress({
        phase: "retrying",
        detail: `Score ${(evaluation.score * 100).toFixed(0)}% below threshold ${(config.cragScoreThreshold * 100).toFixed(0)}%. Retrying…`,
        evaluation,
        attempt,
        nextAttempt: attempt + 1,
      });
    }
  }

  onProgress({ phase: "complete", accepted: false, attempt: last.attempt });
  return { ...last, accepted: false };
}
