import { FileUp } from "lucide-react";
import { useState } from "react";
import { getDescribed, getHealth, readSpecification, startDescribe } from "./api";
import type { SpecRead, SpecRow, TargetTable } from "./api";
import { canonical, editor, IMPORTED, type TableState, type Update } from "./planState";
import { Alert, Button, Help } from "./ui";

const ROLES: [string, string][] = [["table", "Target table"], ["target", "Target column"], ["sources", "Source column(s)"], ["transformation", "Transformation"]];
const LINES = 40; // instructions the rule builder takes in one request
const POLL_MS = 2000;
const same = (a: string, b: string) => a.trim().toLowerCase() === b.trim().toLowerCase();

type Props = {
  file: File;
  states: TableState[];
  info: (table: string) => TargetTable;
  update: Update;
  arity: (rule: string) => number | null;
  busy: boolean;
  run: (action: () => Promise<string>) => void;
};

/** An existing mapping specification brought into the page: this app's own workbook exactly, any other layout by
 *  the headings the reviewer confirms. Every rule it fills is marked to check; nothing is saved here. */
export default function ImportSpec({ file, states, info, update, arity, busy, run }: Props) {
  const [read, setRead] = useState<{ file: File; got: SpecRead } | null>(null);
  const [left, setLeft] = useState<string[]>([]); // rows not brought in, each with why

  const load = (f: File, roles?: Record<string, string>, sheet?: string) =>
    run(async () => {
      const got = await readSpecification(f, roles, sheet);
      setRead({ file: f, got });
      setLeft([]);
      return got.own ? `${f.name}: written by this app; ${got.rows.length} rules read exactly.` : `${f.name}: ${got.rows.length} rows read. Check which heading is which, then bring them in.`;
    });

  const bring = () =>
    run(async () => {
      const out: string[] = [];
      const words = new Map<string, { row: SpecRow; target: string }[]>(); // per table: the rows whose transformation is in words
      const describes = (await getHealth()).describe;
      let exact = 0, built = 0;
      for (const row of read!.got.rows) {
        const name = `${row.table || "?"}.${row.column}`;
        const s = states.find((x) => same(x.table, row.table)) ?? (states.length === 1 && !row.table ? states[0] : undefined);
        if (!s) { out.push(`${name}: its table is not among those being mapped`); continue; }
        const target = info(s.table).targets.find((t) => same(t, `${s.table}.${row.column}`));
        if (!target) { out.push(`${name}: ${s.table} has no such column`); continue; }
        const ed = editor(file, s, update, arity);
        if (row.note) ed.note(target, row.note);
        const sources = row.sources.map((c) => s.plan.sources.find((x) => same(x.name, canonical(s.structure, c)))?.name);
        const missing = row.sources.filter((_, i) => !sources[i]);
        if (missing.length) { out.push(`${name}: ${missing.join(", ")} is not a column of the file`); continue; }
        if (row.rule) {
          await ed.apply({ target, rule: row.rule, sources: sources as string[], params: row.params }, IMPORTED); // one at a time: each asks the server what it writes
          exact++;
        } else if (row.instruction && describes) words.set(s.table, [...(words.get(s.table) ?? []), { row, target }]);
        else out.push(`${name}: ${row.instruction ? "its transformation is in words, and the rule builder is not set up here" : "several source columns and no transformation"}`);
      }
      for (const [table, rows] of words) {
        const s = states.find((x) => x.table === table)!;
        const ed = editor(file, s, update, arity);
        for (let at = 0; at < rows.length; at += LINES) {
          const { id } = await startDescribe(file, { table, ...s.structure, assignments: [] }, rows.slice(at, at + LINES).map((r) => r.row.instruction).join("\n"));
          let got = await getDescribed(id);
          while (!got.done) {
            await new Promise((r) => setTimeout(r, POLL_MS));
            got = await getDescribed(id);
          }
          for (const [i, { row, target }] of rows.slice(at, at + LINES).entries()) {
            const line = got.lines[i];
            // the model is told the column; an answer for another one is not what the specification says
            if (line?.assignment?.target === target) { await ed.apply(line.assignment, IMPORTED); built++; }
            else out.push(`${table}.${row.column}: ${line?.assignment ? "the rule builder answered for another column" : line?.message ?? "no answer"} (“${row.instruction}”)`);
          }
        }
      }
      setLeft(out);
      return `${exact} ${exact === 1 ? "rule" : "rules"} brought in as written${built ? `, ${built} built from words` : ""}${out.length ? `; ${out.length} not brought in` : ""}. Those that differ from what was suggested are marked Imported: check them.`;
    });

  const got = read?.got;
  const inWords = got?.rows.filter((r) => !r.rule && r.instruction).length ?? 0;
  return (
    <details className="card-base mb-4">
      <summary className="flex cursor-pointer items-center gap-2 px-4 py-3 text-caption font-medium text-neutral-700 dark:text-neutral-200">
        <FileUp className="h-3.5 w-3.5" aria-hidden /> Import a specification
      </summary>
      <div className="space-y-3 border-t border-edge-subtle px-4 py-3">
        <div className="flex flex-wrap items-center gap-3">
          <input type="file" accept=".csv,.xlsx" className="text-caption" aria-label="Mapping specification to import" disabled={busy}
                 onChange={(e) => e.target.files?.[0] && load(e.target.files[0])} />
          <Help label="About importing a specification">
            A workbook this app wrote (Saved mappings, Specification) is read back exactly. Any other CSV or Excel sheet is read by its
            headings: say which is the target column, the source column and the transformation. A row with no transformation is a copy;
            a transformation in words goes to the rule builder. Every rule brought in is marked to check, and nothing is saved until you save.
          </Help>
        </div>
        {got && !got.own && (
          <div className="flex flex-wrap items-center gap-x-4 gap-y-2 caption">
            {got.sheets.length > 1 && (
              <label className="flex items-center gap-1">
                Sheet
                <select className="control-sm w-auto" aria-label="Sheet of the workbook" value={got.sheet} disabled={busy} onChange={(e) => load(read!.file, undefined, e.target.value)}>
                  {got.sheets.map((s) => <option key={s}>{s}</option>)}
                </select>
              </label>
            )}
            {ROLES.map(([role, label]) => (
              <label key={role} className="flex items-center gap-1">
                {label}
                <select className="control-sm w-auto max-w-[14rem]" aria-label={`The heading that gives the ${label.toLowerCase()}`} value={got.roles[role] ?? ""} disabled={busy}
                        onChange={(e) => load(read!.file, { ...got.roles, [role]: e.target.value }, got.sheet)}>
                  <option value="">(none)</option>
                  {got.headings.map((h) => <option key={h}>{h}</option>)}
                </select>
              </label>
            ))}
          </div>
        )}
        {got && (
          <div className="flex flex-wrap items-center gap-3">
            <Button size="xs" variant="primary" disabled={busy || got.rows.length === 0} onClick={bring}>
              Bring in {got.rows.length} {got.rows.length === 1 ? "row" : "rows"}
            </Button>
            <span className="caption">
              {got.rows.filter((r) => r.rule).length} as written{inWords > 0 && ` · ${inWords} in words, for the rule builder (it takes a while)`}
            </span>
          </div>
        )}
        {left.length > 0 && (
          <Alert tone="warning">
            <strong>Not brought in.</strong>
            <ul className="mt-1 list-disc pl-5">
              {left.map((line, i) => <li key={i}>{line}</li>)}
            </ul>
          </Alert>
        )}
      </div>
    </details>
  );
}
