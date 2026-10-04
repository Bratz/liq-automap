import { useEffect, useRef, useState } from "react";
import { Loader2, Sparkles } from "lucide-react";
import { getDescribed, getHealth, startDescribe } from "./api";
import type { Described } from "./api";
import type { Editor, TableState } from "./planState";
import { describe as ruleText } from "./ruleText";
import { Alert, Button, Help } from "./ui";

const POLL_MS = 2000;

/** Rules from instructions in words, one per line, for one target table. Each answer fills the rule's
 *  row for the reviewer to confirm; nothing is saved or approved here. Hidden where no model is set up. */
export default function Describe({ file, state, ed }: { file: File; state: TableState; ed: Editor }) {
  const [enabled, setEnabled] = useState(false);
  const [text, setText] = useState("");
  const [job, setJob] = useState<{ id: string; applied: number } | null>(null);
  const [answers, setAnswers] = useState<Described["lines"]>([]);
  const [total, setTotal] = useState(0);
  const [error, setError] = useState("");
  const editor = useRef(ed);
  editor.current = ed; // answers arrive later: apply them with the editor of the latest render
  const request = { table: state.table, ...state.structure, assignments: [] };
  const structure = JSON.stringify(state.structure);
  const column = (target: string) => target.slice(state.table.length + 1);

  useEffect(() => {
    getHealth().then((h) => setEnabled(h.describe)).catch(() => undefined);
  }, []);
  // the model reads the table's specification and the file's columns once; start that before anyone types
  useEffect(() => {
    if (enabled) startDescribe(file, request, "").catch(() => undefined);
  }, [enabled, file, state.table, structure]);

  useEffect(() => {
    if (!job) return;
    const timer = setInterval(async () => {
      try {
        const got = await getDescribed(job.id);
        got.lines.slice(job.applied).forEach((line) => line.assignment && editor.current.apply(line.assignment));
        setAnswers(got.lines);
        if (got.done) setJob(null);
        else if (got.lines.length > job.applied) setJob({ id: job.id, applied: got.lines.length });
      } catch (e) {
        setError((e as Error).message);
        setJob(null);
      }
    }, POLL_MS);
    return () => clearInterval(timer);
  }, [job]);

  if (!enabled) return null;
  const lines = text.split("\n").filter((l) => l.trim()).length;
  const start = async () => {
    setError("");
    setAnswers([]);
    setTotal(lines);
    try {
      setJob({ id: (await startDescribe(file, request, text)).id, applied: 0 });
    } catch (e) {
      setError((e as Error).message);
    }
  };

  return (
    <details className="border-b border-edge-subtle px-4 py-3">
      <summary className="flex cursor-pointer items-center gap-2 text-caption font-medium text-neutral-700 dark:text-neutral-200">
        <Sparkles className="h-3.5 w-3.5" aria-hidden /> Describe rules in words
      </summary>
      <div className="mt-3 space-y-2">
        <div className="flex items-start gap-2">
          <textarea
            className="control h-auto min-h-24 flex-1 py-2 font-mono text-caption" aria-label={`Instructions for ${state.table}, one per line`} value={text}
            placeholder={"One instruction per line, for example:\nIssue date from ISSUE_DATE\nDocument level type is always 41"} onChange={(e) => setText(e.target.value)}
          />
          <Help label="About describing rules">
            A language model on the server turns each line into a rule and fills that target's row. It can be wrong: check each row it
            fills. Conditions, arithmetic and lookups are not rules it can build. The first answer for a file can take a few minutes.
          </Help>
        </div>
        <div className="flex items-center gap-3">
          <Button size="xs" variant="primary" disabled={!!job || lines === 0} onClick={() => void start()}>
            {job ? <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden /> : null} Build {lines > 1 ? `${lines} rules` : "rule"}
          </Button>
          {job && <span className="caption" role="status">{answers.length} of {total} done</span>}
        </div>
        {error && <Alert tone="error" role="alert">{error}</Alert>}
        {answers.length > 0 && (
          <ul className="space-y-1 text-caption">
            {answers.map((a, i) => (
              <li key={i} className="flex flex-wrap gap-x-2">
                <span className="text-neutral-500">{a.line}</span>
                {a.assignment ? (
                  <span>
                    → <span className="ident font-medium">{column(a.assignment.target)}</span>: {ruleText(a.assignment)}
                  </span>
                ) : (
                  <span className="text-warning-700 dark:text-warning-300">→ {a.message}</span>
                )}
              </li>
            ))}
          </ul>
        )}
      </div>
    </details>
  );
}
