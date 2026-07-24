import { access } from "node:fs/promises";
import { constants } from "node:fs";
import { resolve } from "node:path";
import { createInterface } from "node:readline/promises";
import { stdin as input, stdout as output } from "node:process";
import OpenAI from "openai";
import "dotenv/config";
import { indexData } from "./indexer.js";
import { storeVectors } from "./qdrant.js";
import { buildContext, similaritySearch } from "./retriver.js";

const DEFAULT_CHAT_MODEL = process.env.OPENAI_CHAT_MODEL ?? "gpt-4o-mini";
const openai = new OpenAI({ apiKey: process.env.OPENAI_API_KEY });

function cleanPath(value) {
  return value.trim().replace(/^['"]|['"]$/g, "");
}

async function validatePdf(filePath) {
  const absolutePath = resolve(filePath);
  if (!absolutePath.toLowerCase().endsWith(".pdf")) {
    throw new Error("Please provide a PDF file (.pdf).");
  }
  await access(absolutePath, constants.R_OK);
  return absolutePath;
}

async function indexPdf(filePath) {
  const indexedChunks = await indexData([filePath]);
  if (indexedChunks.length === 0) {
    throw new Error("No indexable text was found in this PDF.");
  }
  return storeVectors(indexedChunks);
}

/**
 * Consumes a Responses API stream, calling onToken for each text delta,
 * and returns the full accumulated text once the stream completes.
 */
async function consumeStream(stream, onToken) {
  let answer = "";

  for await (const event of stream) {
    switch (event.type) {
      case "response.output_text.delta": {
        const delta = event.delta ?? "";
        answer += delta;
        if (delta && onToken) onToken(delta);
        break;
      }
      case "response.error": {
        throw new Error(event.error?.message ?? "Streaming error from model.");
      }
      // response.created, response.output_text.done, response.completed, etc.
      // don't need special handling here — we just accumulate deltas.
      default:
        break;
    }
  }

  return answer.trim();
}

async function answerQuestion(
  question,
  {
    history = [],
    openaiClient = openai,
    qdrantClient,
    chatModel = DEFAULT_CHAT_MODEL,
    onToken, // optional: (chunk: string) => void, called as tokens stream in
  } = {},
) {
  const recentHistory = history.slice(-6);
  const previousQuestion = recentHistory.at(-1)?.question;
  const retrievalQuery = previousQuestion
    ? `${previousQuestion}\nFollow-up question: ${question}`
    : question;
  const results = await similaritySearch(retrievalQuery, {
    openaiClient,
    qdrantClient,
  });
  const context = buildContext(results);

  if (!context) {
    const answer = "I couldn't find indexed content relevant to that question.";
    if (onToken) onToken(answer);
    return { answer, sources: [] };
  }

  const stream = await openaiClient.responses.create({
    model: chatModel,
    input: [
      {
        role: "system",
        content:
          "You are study buddy who helps with smaller doubts that comes while studying. your answers are precise and always based on the provided sources.",
      },
      {
        role: "user",
        content:
          `Document context:\n${context}\n\n` +
          (recentHistory.length
            ? `Conversation so far:\n${recentHistory
                .map(
                  (turn) => `User: ${turn.question}\nAssistant: ${turn.answer}`,
                )
                .join("\n\n")}\n\n`
            : "") +
          `Question: ${question}`,
      },
    ],
    stream: true,
  });

  const answer = await consumeStream(stream, onToken);
  if (!answer) throw new Error("The model returned an empty answer.");

  return {
    answer,
    sources: results.map((result) => ({
      fileName: result.payload?.fileName ?? result.payload?.source ?? "unknown",
      chunkIndex: result.payload?.chunkIndex,
      score: result.score,
    })),
  };
}

async function uploadPdf(rl) {
  const answer = await rl.question("\nPDF path (or type 'back'): ");
  if (answer.trim().toLowerCase() === "back") return;
  if (!answer.trim()) return;

  try {
    const filePath = await validatePdf(cleanPath(answer));
    console.log("Extracting text and creating embeddings...");
    const result = await indexPdf(filePath);
    console.log(
      `✓ Stored ${result.stored} chunks in Qdrant collection "${result.collectionName}"` +
        (result.created ? " (created)" : ""),
    );
  } catch (error) {
    console.error(`Could not index this PDF: ${error.message}`);
  }
}

async function chatWithDocuments(rl) {
  const history = [];
  console.log("\nRAG chat — ask questions about your indexed PDFs.");
  console.log('Type "back" for the main menu or "exit" to quit.\n');

  while (true) {
    const question = await rl.question("You: ");
    if (question.trim().toLowerCase() === "back") return;
    if (["exit", "quit"].includes(question.trim().toLowerCase())) return "exit";
    if (!question.trim()) continue;

    try {
      console.log("Searching your documents...");
      process.stdout.write("\nAssistant: ");

      const { answer, sources } = await answerQuestion(question, {
        history,
        onToken: (chunk) => process.stdout.write(chunk),
      });

      console.log(); // newline after streamed answer

      if (sources.length) {
        console.log("\nRetrieved sources:");
        for (const source of sources) {
          const score =
            typeof source.score === "number" ? source.score.toFixed(3) : "n/a";
          console.log(
            `- ${source.fileName}, chunk ${source.chunkIndex} (score: ${score})`,
          );
        }
      }
      history.push({ question, answer });
      console.log("");
    } catch (error) {
      console.log(); // close out the "Assistant: " line if it errored mid-stream
      console.error(`Could not answer that question: ${error.message}\n`);
    }
  }
}

async function main() {
  if (!process.env.OPENAI_API_KEY) {
    throw new Error(
      "OPENAI_API_KEY is missing. Add it to your .env file before indexing.",
    );
  }

  const rl = createInterface({ input, output });
  console.log("\nRAG document assistant");

  try {
    while (true) {
      console.log(
        "\n1. Upload and index a PDF\n2. Chat with indexed documents\n3. Exit",
      );
      const choice = (await rl.question("Choose an option: ")).trim();

      if (choice === "1") await uploadPdf(rl);
      else if (choice === "2" && (await chatWithDocuments(rl)) === "exit")
        break;
      else if (
        choice === "3" ||
        ["exit", "quit"].includes(choice.toLowerCase())
      )
        break;
      else console.log("Please enter 1, 2, or 3.");
    }
  } finally {
    rl.close();
  }
}

if (import.meta.main) {
  main().catch((error) => {
    console.error(`\nIndexer stopped: ${error.message}`);
    process.exitCode = 1;
  });
}

export {
  answerQuestion,
  chatWithDocuments,
  indexPdf,
  main,
  uploadPdf,
  validatePdf,
};
