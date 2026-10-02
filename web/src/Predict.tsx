import { useEffect, useRef, useState, type FormEvent } from "react";
import { predict, saveMappings, type Suggestion, type TargetTable } from "./api";

/** Split one CSV record into fields, honouring quotes. */
function splitCsvLine(line: string): string[] {
  const out: string[] = [];
  let field = "";
  let quoted = false;
  for (let i = 0; i < line.length; i++) {
    const c = line[i];
    if (quoted) {
      if (c === '"' && line[i + 1] === '"') field += line[i++];
      else if (c === '"') quoted = false;
      else field += c;
    } else if (c === '"') quoted = true;
    else if (c === ",") {
      out.push(field);
      field = "";
    } else field += c;
  }
  return [...out, field];
}

const quote = (s: string) => (/[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s);

/** Replace header i with targets[i]. By position, so duplicate headers are safe.
 *  ponytail: assumes the header record has no line break inside a quoted name. */
function renameHeaders(text: string, targets: string[]): string {
  const nl = text.indexOf("\n");
  const head = (nl < 0 ? text : text.slice(0, nl)).replace(/\r$/, "");
  const renamed = splitCsvLine(head).map((h, i) => targets[i] ?? h);
  return renamed.map(quote).join(",") + (nl < 0 ? "" : text.slice(nl));
}

const pct = (x: number) => `${Math.round(x * 100)}%`;

// ponytail: hand-set bands for the label shown to reviewers; tune once real sources show where mistakes sit
type Level = "approved" | "high" | "medium" | "low";
const LEVEL_LABEL: Record<Level, string> = { approved: "Approved rule", high: "High", medium: "Medium", low: "Low — check" };
const levelOf = (r: Suggestion): Level =>
  r.basis === "approved earlier" ? "approved" : r.confidence >= 0.8 ? "high" : r.confidence >= 0.5 ? "medium" : "low";

type Row = Suggestion & { suggested: string }; // suggested = what the model proposed, before any edit
type Status = { kind: "" | "ok" | "error"; text: string };
// A change the user asked for while they had unsaved edits, held until they confirm or cancel.
type Pending = { table: string } | { file: File | null } | { rerun: true };

export default function Predict({ tables, writes }: { tables: TargetTable[]; writes: boolean }) {
  const [file, setFile] = useState<File | null>(null);
  const [table, setTable] = useState("");
  const [header, setHeader] = useState(true);
  const [rows, setRows] = useState<Row[]>([]);
  const [usedTable, setUsedTable] = useState(""); // the table the rows on screen were predicted for
  const [hadHeader, setHadHeader] = useState(true);
  const [onlyCheck, setOnlyCheck] = useState(false);
  const [status, setStatus] = useState<Status>({ kind: "", text: "" });
  const [busy, setBusy] = useState(false);
  const [kept, setKept] = useState(""); // the targets as last saved or downloaded
  const [pending, setPending] = useState<Pending | null>(null);
  const fileInput = useRef<HTMLInputElement>(null);

  const chosen = tables.find((t) => t.table === table);
  const used = tables.find((t) => t.table === usedTable);
  const column = (target: string) => target.slice(usedTable.length + 1); // "loan.status" -> "status"

  const run = async (action: () => Promise<string>) => {
    setBusy(true);
    setStatus({ kind: "", text: "Working…" });
    try {
      setStatus({ kind: "ok", text: await action() });
    } catch (e) {
      setStatus({ kind: "error", text: (e as Error).message });
    } finally {
      setBusy(false);
    }
  };

  const suggest = (f: File, t: string) =>
    run(async () => {
      const got = await predict(f, t, header);
      setRows(got.map((r) => ({ ...r, suggested: r.target })));
      setUsedTable(t);
      setHadHeader(header);
      setOnlyCheck(false);
      setKept("");
      return `Suggestions ready for ${got.length} columns. Review them below, then save or download.`;
    });

  const submit = (e: FormEvent) => {
    e.preventDefault();
    if (!file || !table) return;
    if (dirty) setPending({ rerun: true });
    else suggest(file, table);
  };

  // Changing the table or file throws the suggestions away, so with unsaved edits it asks first.
  const apply = (change: Pending) => {
    setPending(null);
    if ("rerun" in change) return void suggest(file!, table);
    if ("table" in change) setTable(change.table);
    else setFile(change.file);
    setRows([]);
    setStatus({ kind: "", text: "" });
  };
  const request = (change: Pending) => (dirty ? setPending(change) : apply(change));
  const keepEditing = () => {
    // the file picker already shows the new file; put the one being edited back
    if (pending && "file" in pending && fileInput.current && file) {
      const dt = new DataTransfer();
      dt.items.add(file);
      fileInput.current.files = dt.files;
    }
    setPending(null);
  };

  const setTarget = (i: number, target: string) => setRows(rows.map((x, j) => (j === i ? { ...x, target } : x)));

  const edited = (r: Row) => r.target !== r.suggested;
  const targetsKey = rows.map((r) => r.target).join("|");
  const editedCount = rows.filter(edited).length;
  const dirty = editedCount > 0 && targetsKey !== kept; // edits that were neither saved nor downloaded

  useEffect(() => {
    if (!dirty) return;
    const warn = (e: BeforeUnloadEvent) => e.preventDefault(); // browser's own "leave site?" prompt
    window.addEventListener("beforeunload", warn);
    return () => window.removeEventListener("beforeunload", warn);
  }, [dirty]);
  const needsCheck = (r: Row) => !edited(r) && ["medium", "low"].includes(levelOf(r));
  const sharedWith = (r: Row) => rows.filter((x) => x !== r && x.target === r.target).map((x) => x.source_column);
  const toCheck = rows.filter(needsCheck).length;
  const clashes = rows.filter((r) => sharedWith(r).length > 0).length;
  const shown = rows.map((r, i) => ({ r, i })).filter(({ r }) => !onlyCheck || needsCheck(r) || sharedWith(r).length > 0);

  const save = () =>
    run(async () => {
      const pairs = rows.map(({ source_column, target }) => ({ source_column, target }));
      const { added } = await saveMappings(file!, usedTable, hadHeader, pairs);
      const already = pairs.length - added;
      setKept(targetsKey);
      return `Saved ${added} mapping${added === 1 ? "" : "s"} for an admin to review${already ? ` (${already} were already saved)` : ""}.`;
    });

  const download = async () => {
    const text = renameHeaders(await file!.text(), rows.map((r) => column(r.target)));
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([text], { type: "text/csv" }));
    a.download = `mapped_${file!.name}`;
    a.click();
    URL.revokeObjectURL(a.href);
    setKept(targetsKey);
    setStatus({ kind: "ok", text: `Downloaded mapped_${file!.name} with the target column names as headers.` });
  };

  return (
    <>
      <form className="card" onSubmit={submit}>
        <h2>1. Choose the target table and the source file</h2>
        <p>Each column of the file is matched to a column of the table you pick.</p>
        <div className="fields">
          <label className="field">
            Target table
            <select required value={table} onChange={(e) => request({ table: e.target.value })}>
              <option value="">Choose a table…</option>
              {tables.map((t) => (
                <option key={t.table} value={t.table}>
                  {t.table} ({t.targets.length} columns)
                </option>
              ))}
            </select>
          </label>
          <label className="field">
            Source file <small>CSV, up to 5 MB</small>
            <input ref={fileInput} type="file" accept=".csv" required onChange={(e) => request({ file: e.target.files?.[0] ?? null })} />
          </label>
          <label className="check">
            <input type="checkbox" checked={header} onChange={(e) => setHeader(e.target.checked)} /> First row contains column names
          </label>
          <button className="primary" disabled={busy || !file || !table || pending !== null}>
            Suggest mappings
          </button>
        </div>
        {pending && (
          <div className="banner warn" role="alertdialog" aria-label="Unsaved changes" style={{ marginTop: 12, marginBottom: 0 }}>
            You changed {editedCount} target{editedCount === 1 ? "" : "s"} and haven't saved or downloaded the result.{" "}
            {"rerun" in pending ? "Asking for suggestions again" : "table" in pending ? "Switching table" : "Choosing another file"} will discard{" "}
            {editedCount === 1 ? "that change" : "those changes"}.
            <div className="actions" style={{ marginTop: 8 }}>
              <button type="button" className="small danger" onClick={() => apply(pending)}>
                Discard changes
              </button>
              <button type="button" className="small" onClick={keepEditing}>
                Keep editing
              </button>
            </div>
          </div>
        )}
        {chosen && (
          <details>
            <summary>How reliable are suggestions for “{chosen.table}”?</summary>
            Tested on single values held back from training, the model named the right column for {pct(chosen.value_accuracy.column)} of
            them and the right datatype for {pct(chosen.value_accuracy.datatype)}. A column's suggestion is a vote over many of its
            values, so it is usually better than that; files that look different from the target data will do worse.
          </details>
        )}
      </form>

      {status.text && (
        <p className={`banner ${status.kind}`} role={status.kind === "error" ? "alert" : "status"}>
          {status.text}
        </p>
      )}

      {rows.length > 0 && used && (
        <section className="card">
          <h2>2. Review the suggestions</h2>
          <p>Change any target that is wrong. Low-confidence suggestions deserve a second look.</p>
          <div className="toolbar">
            <span>
              <strong>{rows.length}</strong> columns · <strong>{toCheck}</strong> to check
              {clashes > 0 && (
                <>
                  {" "}
                  · <strong>{clashes}</strong> sharing a target
                </>
              )}
            </span>
            <span className="spacer" />
            <label className="check" style={{ paddingBottom: 0 }}>
              <input type="checkbox" checked={onlyCheck} onChange={(e) => setOnlyCheck(e.target.checked)} /> Show only columns that need attention
            </label>
          </div>
          <div className="wrap">
            <table>
              <thead>
                <tr>
                  <th scope="col">Source column</th>
                  <th scope="col">Target column in {usedTable}</th>
                  <th scope="col">Confidence</th>
                  <th scope="col">Datatype</th>
                  <th scope="col">Other likely targets</th>
                </tr>
              </thead>
              <tbody>
                {shown.map(({ r, i }) => {
                  const level = levelOf(r);
                  const shared = sharedWith(r);
                  return (
                    <tr key={r.source_column} className={needsCheck(r) || shared.length ? "flag" : undefined}>
                      <td data-label="Source column">
                        <div className="name">{r.source_column}</div>
                        <div className="sample">e.g. {r.sample}</div>
                      </td>
                      <td data-label="Target column">
                        <select aria-label={`Target for ${r.source_column}`} value={r.target} onChange={(e) => setTarget(i, e.target.value)}>
                          {used.targets.map((t) => (
                            <option key={t} value={t}>
                              {column(t)}
                            </option>
                          ))}
                        </select>
                        {shared.length > 0 && <div className="note">Also chosen for: {shared.join(", ")}</div>}
                      </td>
                      <td data-label="Confidence">
                        {edited(r) ? (
                          <>
                            <span className="badge">Changed by you</span>{" "}
                            <button type="button" className="small" onClick={() => setTarget(i, r.suggested)}>
                              Undo
                            </button>
                          </>
                        ) : (
                          <>
                            <span className={`badge ${level}`}>{LEVEL_LABEL[level]}</span>
                            {level !== "approved" && <span className="pct">{pct(r.confidence)}</span>}
                          </>
                        )}
                      </td>
                      <td data-label="Datatype">{r.datatype}</td>
                      <td data-label="Other likely targets">
                        <div className="chips">
                          {r.candidates.filter((c) => c.target !== r.target && c.score > 0).length === 0 && <span>—</span>}
                          {r.candidates
                            .filter((c) => c.target !== r.target && c.score > 0)
                            .map((c) => (
                              <button type="button" key={c.target} title={`Use ${column(c.target)} instead`} onClick={() => setTarget(i, c.target)}>
                                {column(c.target)} <span>{pct(c.score)}</span>
                              </button>
                            ))}
                        </div>
                      </td>
                    </tr>
                  );
                })}
                {shown.length === 0 && (
                  <tr>
                    <td colSpan={5} className="muted">
                      Nothing needs attention.
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>

          <h2 style={{ marginTop: 20 }}>3. Finish</h2>
          <div className="actions">
            <button className="primary" onClick={save} disabled={busy || !writes}>
              Save for admin review
            </button>
            {/* renaming needs a header line to replace */}
            <button onClick={download} disabled={!hadHeader}>
              Download file with target headers
            </button>
          </div>
          {!writes && <p className="muted">Saving is switched off on this site, so mappings can't be sent for review here. You can still download the renamed file.</p>}
          {!hadHeader && <p className="muted">Download needs a file whose first row contains column names.</p>}
        </section>
      )}
    </>
  );
}
