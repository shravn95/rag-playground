// ─── Advanced RAG CLI ──────────────────────────────────────────────────────────
//
// A polished terminal interface for indexing and querying a knowledge base.
//
//   /index ./documents  — queue supported documents for indexing
//   /collections        — list indexed collections
//   /clear              — clear the screen
//   /help               — show available commands
//   /exit               — close the interface
//   <any other text>    — query the knowledge base
//
// ────────────────────────────────────────────────────────────────────────────────

import { createInterface } from "node:readline/promises";
import { stdin as input, stdout as output } from "node:process";
import path from "node:path";
import { enqueuePathWithProgress } from "./indexer.js";
import { answerQuery } from "./query.js";
import { listCollections } from "./qdrant.js";
import { isScoringAvailable } from "./openai.js";

/* ── Colour helpers ──────────────────────────────────────────────────────────── */

const color = output.isTTY && !process.env.NO_COLOR;
const paint = (code, text) => (color ? `\x1b[${code}m${text}\x1b[0m` : text);
const ui = {
  accent:    (t) => paint("38;5;111", t),
  success:   (t) => paint("38;5;78",  t),
  danger:    (t) => paint("38;5;203", t),
  warning:   (t) => paint("38;5;220", t),
  muted:     (t) => paint("38;5;245", t),
  dim:       (t) => paint("2",        t),
  bold:      (t) => paint("1",        t),
  italic:    (t) => paint("3",        t),
  cyan:      (t) => paint("38;5;81",  t),
  magenta:   (t) => paint("38;5;177", t),
  violet:    (t) => paint("38;5;141", t),
  orange:    (t) => paint("38;5;215", t),
  bg_dim:    (t) => paint("48;5;236", t),
};

const FRAMES = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];
const interactive = output.isTTY;

/* ── Command registry ────────────────────────────────────────────────────────── */

const commands = {
  "/help":                        "Show available commands",
  "/index <file-or-directory>":   "Queue supported documents for indexing",
  "/collections":                 "List indexed Qdrant collections",
  "/clear":                       "Clear the terminal",
  "/exit":                        "Close the interface",
};

/* ── UI components ───────────────────────────────────────────────────────────── */

function showHelp() {
  console.log(`\n${ui.bold("Commands")}`);
  for (const [cmd, desc] of Object.entries(commands)) {
    console.log(`  ${ui.accent(cmd.padEnd(32))}${ui.muted(desc)}`);
  }
  console.log(`\n  ${ui.muted("Or just type a question to query your knowledge base.")}`);
  console.log(`  ${ui.muted("Supported file types: PDF, DOC, DOCX, Markdown, and text files.")}\n`);
}

function showWelcome() {
  const scoring = isScoringAvailable()
    ? ui.success("● Nemotron C-RAG")
    : ui.warning("○ C-RAG (set OPENROUTER_API_KEY)");
  console.log(`
  ${ui.accent("◆")} ${ui.bold("Advanced RAG")} ${ui.muted("pipeline")}  ${ui.dim("│")}  ${scoring}
  ${ui.muted("Index docs, then ask questions — powered by retrieval-augmented generation.")}

  ${ui.muted("/index ./docs")}  ${ui.dim("·")}  ${ui.muted("/help for commands")}  ${ui.dim("·")}  ${ui.muted("or just ask a question")}
`);
}

/* ── Index progress renderer (from original) ─────────────────────────────────── */

function createIndexProgressRenderer() {
  const documents = new Map();
  let frame = 0;
  let renderedLines = 0;
  let timer;

  const render = () => {
    const entries = [...documents.values()];
    const completed = entries.filter(({ status }) => status === "completed").length;
    const lines = [
      `  ${ui.accent(FRAMES[frame++ % FRAMES.length])} ${ui.bold("Indexing")}  ${ui.muted(`${completed}/${entries.length} complete`)}`,
    ];

    for (const doc of entries) {
      const icon =
        doc.status === "completed" ? "✓" :
        doc.status === "failed"    ? "✗" :
        FRAMES[frame % FRAMES.length];
      const detail =
        doc.status === "active"
          ? doc.totalChunks === undefined
            ? ` ${doc.phase ?? "starting"}`
            : ` ${doc.phase ?? "indexing"} · ${doc.completedChunks}/${doc.totalChunks} chunks`
          : doc.status === "queued"    ? " waiting"
          : doc.status === "failed"   ? ` ${doc.error}`
          : " done";
      const styled =
        doc.status === "completed" ? ui.success(icon) :
        doc.status === "failed"    ? ui.danger(icon)  :
        ui.accent(icon);
      lines.push(`    ${styled} ${doc.name}${ui.muted(detail)}`);
    }

    if (!interactive) { console.log(lines.join("\n")); return; }
    if (renderedLines) output.write(`\x1b[${renderedLines}A`);
    output.write("\x1b[J" + lines.join("\n") + "\n");
    renderedLines = lines.length;
  };

  return {
    update(event) {
      if (event.type === "queued") {
        for (const filePath of event.files) {
          documents.set(filePath, { name: path.basename(filePath), status: "queued" });
        }
        if (interactive) {
          output.write("\x1b[?25l\n");
          timer = setInterval(render, 80);
        }
      } else {
        const doc = documents.get(event.filePath);
        if (!doc) return;
        if (event.type === "active") doc.status = "active";
        if (event.type === "progress") {
          doc.status = "active";
          doc.phase = event.data.phase;
          doc.completedChunks = event.data.completedChunks;
          doc.totalChunks = event.data.totalChunks;
        }
        if (event.type === "completed") doc.status = "completed";
        if (event.type === "failed") {
          doc.status = "failed";
          doc.error = event.failedReason;
        }
      }
      if (!interactive) render();
    },
    stop() {
      if (timer) clearInterval(timer);
      if (interactive && documents.size) {
        render();
        output.write("\x1b[?25h");
      }
    },
  };
}

/* ── Query progress renderer ─────────────────────────────────────────────────── */

function createQueryRenderer() {
  let frame = 0;
  let timer;
  let currentPhase = "";
  let phaseDetail = "";
  let renderedPhaseLines = 0;
  let streamStarted = false;
  let firstDelta = true;

  const spin = () => FRAMES[frame++ % FRAMES.length];

  // Clear the spinner line and rewrite it
  const clearPhase = () => {
    if (interactive && renderedPhaseLines) {
      output.write(`\x1b[${renderedPhaseLines}A\x1b[J`);
      renderedPhaseLines = 0;
    }
  };

  const writePhase = (icon, label, detail, sub) => {
    clearPhase();
    const lines = [`  ${icon} ${ui.bold(label)}  ${ui.muted(detail ?? "")}`];
    if (sub) {
      for (const s of sub) lines.push(`    ${s}`);
    }
    output.write(lines.join("\n") + "\n");
    renderedPhaseLines = lines.length;
  };

  const startSpinner = (label, detail) => {
    currentPhase = label;
    phaseDetail = detail;
    if (interactive) {
      output.write("\x1b[?25l");
      timer = setInterval(() => {
        clearPhase();
        writePhase(ui.accent(spin()), currentPhase, phaseDetail);
      }, 80);
    } else {
      writePhase(ui.accent("…"), label, detail);
    }
  };

  const stopSpinner = (icon, label, detail, sub) => {
    if (timer) { clearInterval(timer); timer = null; }
    writePhase(icon, label, detail, sub);
    renderedPhaseLines = 0; // Don't overwrite completed phases
  };

  return {
    update(event) {
      switch (event.phase) {
        case "analyzing":
          startSpinner("Query Analysis", event.detail);
          break;

        case "analyzed": {
          const a = event.analysis;
          stopSpinner(ui.success("✓"), "Query Analysis", "complete", [
            `${ui.cyan("↶")} ${ui.muted("Step-back:")}  ${ui.dim(truncate(a.stepBackQuestion, 70))}`,
            `${ui.cyan("✎")} ${ui.muted("Rewritten:")}  ${ui.dim(truncate(a.rewrittenQuery, 70))}`,
            `${ui.cyan("◇")} ${ui.muted("HyDE doc:")}   ${ui.dim(truncate(a.hydeDocument, 70))}`,
            ...(a.subQuestions.length
              ? [`${ui.cyan("?")} ${ui.muted("Sub-Qs:")}     ${ui.dim(a.subQuestions.map((q) => truncate(q, 50)).join(" │ "))}`]
              : []),
            `${ui.cyan("→")} ${ui.muted("Collection:")} ${ui.accent(a.collection)}`,
          ]);
          break;
        }

        case "retrieving":
          startSpinner("Retrieval", event.detail);
          break;

        case "ranking":
          if (timer) { clearInterval(timer); timer = null; }
          clearPhase();
          writePhase(ui.success("✓"), "Retrieval", event.detail);
          renderedPhaseLines = 0;
          startSpinner("Ranking", event.detail);
          break;

        case "ranked": {
          const docs = event.documents ?? [];
          const sources = [...new Set(docs.map((d) => d.payload?.filename).filter(Boolean))];
          stopSpinner(ui.success("✓"), "Ranking", `${docs.length} documents selected via RRF`, [
            `${ui.muted("Sources:")} ${sources.map((s) => ui.dim(s)).join(ui.muted(", "))}`,
          ]);
          break;
        }

        case "generating":
          if (timer) { clearInterval(timer); timer = null; }
          clearPhase();
          renderedPhaseLines = 0;
          // Print section header
          const attemptLabel = event.attempt > 1 ? ui.warning(` (retry ${event.attempt})`) : "";
          console.log(`\n  ${ui.accent("▍")} ${ui.bold("Response")}${attemptLabel}`);
          console.log(ui.dim("  ──────────────────────────────────────────────────"));
          streamStarted = false;
          firstDelta = true;
          break;

        case "streaming":
          if (!streamStarted) {
            streamStarted = true;
            output.write("  ");
          }
          if (event.delta) {
            // Word-wrap: insert indentation after newlines
            const formatted = event.delta.replace(/\n/g, "\n  ");
            output.write(formatted);
          }
          break;

        case "stream_end":
          output.write("\n");
          console.log(ui.dim("  ──────────────────────────────────────────────────"));
          break;

        case "scoring":
          startSpinner("C-RAG Evaluation", event.detail);
          break;

        case "scoring_failed":
          stopSpinner(ui.warning("⚠"), "C-RAG Evaluation", `unavailable — ${event.detail}`);
          break;

        case "scored": {
          const ev = event.evaluation;
          const pct = Math.round((ev.score ?? 0) * 100);
          const bar = renderScoreBar(pct);
          const icon = ev.valid ? ui.success("✓") : ui.danger("✗");
          const scoreColor = pct >= 78 ? ui.success : pct >= 50 ? ui.warning : ui.danger;
          stopSpinner(icon, "C-RAG Score", `${scoreColor(`${pct}%`)} ${bar}`, [
            `${ui.muted("Faith:")} ${pctLabel(ev.faithfulness)}  ${ui.muted("Relev:")} ${pctLabel(ev.relevance)}  ${ui.muted("Compl:")} ${pctLabel(ev.completeness)}`,
            ...(ev.reasoning ? [`${ui.muted("Reason:")} ${ui.dim(truncate(ev.reasoning, 80))}`] : []),
          ]);
          break;
        }

        case "retrying":
          console.log(`\n  ${ui.warning("↻")} ${ui.bold("Retrying")} ${ui.muted(event.detail)}`);
          if (event.evaluation?.suggestions?.length) {
            for (const s of event.evaluation.suggestions) {
              console.log(`    ${ui.dim("•")} ${ui.dim(truncate(s, 80))}`);
            }
          }
          console.log();
          break;

        case "complete":
          if (interactive) output.write("\x1b[?25h");
          break;
      }
    },
    cleanup() {
      if (timer) clearInterval(timer);
      if (interactive) output.write("\x1b[?25h");
    },
  };
}

function truncate(str, max = 60) {
  if (!str) return "";
  return str.length > max ? str.slice(0, max - 1) + "…" : str;
}

function pctLabel(value) {
  if (value == null) return ui.dim("—");
  const pct = Math.round(value * 100);
  const fn = pct >= 78 ? ui.success : pct >= 50 ? ui.warning : ui.danger;
  return fn(`${pct}%`);
}

function renderScoreBar(pct) {
  const total = 20;
  const filled = Math.round((pct / 100) * total);
  const empty = total - filled;
  const fn = pct >= 78 ? ui.success : pct >= 50 ? ui.warning : ui.danger;
  return `${fn("█".repeat(filled))}${ui.dim("░".repeat(empty))}`;
}

/* ── Command handlers ────────────────────────────────────────────────────────── */

async function handleCommand(line) {
  const [command, ...args] = line.trim().split(/\s+/);

  if (command === "/help") {
    showHelp();
    return true;
  }

  if (command === "/exit" || command === "/quit") return false;

  if (command === "/clear") {
    if (interactive) output.write("\x1b[2J\x1b[H");
    return true;
  }

  if (command === "/collections") {
    try {
      const cols = await listCollections();
      if (!cols.length) {
        console.log(`\n  ${ui.muted("No collections yet.")} Use ${ui.accent("/index <path>")} to create one.\n`);
      } else {
        console.log(`\n  ${ui.bold("Collections")}`);
        for (const c of cols) {
          console.log(`    ${ui.accent("●")} ${c}`);
        }
        console.log();
      }
    } catch (err) {
      console.error(`  ${ui.danger("✗")} Could not list collections: ${err.message}`);
    }
    return true;
  }

  if (command === "/index") {
    const targetPath = args.join(" ");
    if (!targetPath) {
      console.log(`  ${ui.danger("!")} Usage: ${ui.accent("/index <file-or-directory>")}`);
      return true;
    }

    const progress = createIndexProgressRenderer();
    try {
      const result = await enqueuePathWithProgress(targetPath, (event) => progress.update(event));
      progress.stop();
      if (result.failed.length) {
        console.error(
          `  ${ui.danger("✗")} ${result.failed.length}/${result.total} document${result.total === 1 ? "" : "s"} failed.`,
        );
      } else {
        console.log(
          `  ${ui.success("✓")} Indexed ${ui.bold(String(result.total))} document${result.total === 1 ? "" : "s"}.`,
        );
      }
    } catch (err) {
      progress.stop();
      console.error(`  ${ui.danger("✗")} Indexing failed: ${err.message}`);
    }
    return true;
  }

  console.log(
    `  ${ui.danger("!")} Unknown command: ${ui.accent(command)}. Type ${ui.accent("/help")} for options.`,
  );
  return true;
}

/* ── Query handler ───────────────────────────────────────────────────────────── */

async function handleQuery(question) {
  const renderer = createQueryRenderer();
  try {
    const result = await answerQuery(question, (event) => renderer.update(event));
    console.log();
    if (!result.accepted) {
      console.log(
        `  ${ui.warning("⚠")} ${ui.muted(`Response accepted after ${result.attempt} attempt${result.attempt === 1 ? "" : "s"} (below quality threshold).`)}`,
      );
    }
    console.log();
  } catch (err) {
    renderer.cleanup();
    console.error(`\n  ${ui.danger("✗")} Query failed: ${err.message}\n`);
  }
}

/* ── Main loop ───────────────────────────────────────────────────────────────── */

async function main() {
  const terminal = createInterface({ input, output, terminal: true });
  showWelcome();

  try {
    while (true) {
      const line = await terminal.question(`${ui.accent("❯")} `);
      if (!line.trim()) continue;

      if (line.startsWith("/")) {
        if (!(await handleCommand(line))) break;
      } else {
        await handleQuery(line.trim());
      }
    }
  } catch (err) {
    if (err.code !== "ERR_USE_AFTER_CLOSE") throw err;
  } finally {
    terminal.close();
  }
}

main().catch((err) => {
  console.error(err.message);
  process.exitCode = 1;
});
