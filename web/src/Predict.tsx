import { useEffect, useRef, useState, type FormEvent } from "react";
import { exportFile, predict, saveMappings, valueSuggestions } from "./api";
import type { ColumnValues, Suggestion, TargetTable, ValuePair, ValueRow } from "./api";

const pct = (x: number) => `${Math.round(x * 100)}%`;

type Level = "approved" | "high" | "medium" | "low";
const LEVEL_LABEL: Record<Level, string> = { approved: "Approved rule", high: "High", medium: "Medium", low: "Low — check" };
const band = (approved: boolean, confidence: number, high: number, medium: number): Level =>
  approved ? "approved" : confidence >= high ? "high" : confidence >= medium ? "medium" : "low";
// Column suggestions. Measured on the demo schema (article_model.confidence_table, 315 simulated
// columns): 100% right at 0.6 and above, 73% below. On a file with abbreviated headers everything
// at 0.8 and above was right, with one miss at 0.77. So: High from 0.8, Low below 0.6.
const levelOf = (r: Suggestion) => band(r.basis === APPROVED, r.confidence, 0.8, 0.6);
// Code values: the score is how the label matched (1 exact, 0.95 a word, 0.85 initials, 0.8 a prefix, 0.7 one letter).
const valueLevel = (v: ValueRow) => band(v.basis === "approved earlier", v.confidence, 0.8, 0.5);
const HEADER_ONLY = "header only"; // chosen from the header while the values do not look like that target
const VALUES_ONLY = "values only"; // chosen by the value network alone: the header matches nothing
const APPROVED = "approved earlier"; // already approved for this source system
const ELSEWHERE = "approved for another source system"; // a hint, not a rule

type Row = Suggestion & { suggested: string }; // suggested = what the model proposed, before any edit
type CodeRow = ValueRow & { chosen: string }; // chosen = the target code picked for this source value; "" = leave as is
type CodeColumn = Omit<ColumnValues, "values"> & { values: CodeRow[] };
type Status = { kind: "" | "ok" | "error"; text: string };
// A change the user asked for while they had unsaved edits, held until they confirm or cancel.
type Pending = { table: string } | { file: File | null } | { system: string } | { rerun: true };

export default function Predict({ tables, writes }: { tables: TargetTable[]; writes: boolean }) {
  const [file, setFile] = useState<File | null>(null);
  const [table, setTable] = useState("");
  const [system, setSystem] = useState("");
  const [rows, setRows] = useState<Row[]>([]);
  const [codes, setCodes] = useState<CodeColumn[] | null>(null); // null = not asked for yet (or stale)
  const [usedTable, setUsedTable] = useState(""); // the table the rows on screen were predicted for
  const [onlyCheck, setOnlyCheck] = useState(false);
  const [expanded, setExpanded] = useState<Set<string>>(new Set()); // source columns showing their full ranking
  const [status, setStatus] = useState<Status>({ kind: "", text: "" });
  const [busy, setBusy] = useState(false);
  const [kept, setKept] = useState(""); // the choices as last saved or downloaded
  const [pending, setPending] = useState<Pending | null>(null);
  const fileInput = useRef<HTMLInputElement>(null);

  const chosen = tables.find((t) => t.table === table);
  const used = tables.find((t) => t.table === usedTable);
  const column = (target: string) => target.slice(usedTable.length + 1); // "loan.status" -> "status"
  const codeListOf = (target: string) => used?.coded?.[target];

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
      const got = await predict(f, t, system.trim());
      setRows(got.map((r) => ({ ...r, suggested: r.target })));
      setCodes(null);
      setUsedTable(t);
      setOnlyCheck(false);
      setExpanded(new Set());
      setKept("");
      return `Suggestions ready for ${got.length} columns. Review them below.`;
    });

  const submit = (e: FormEvent) => {
    e.preventDefault();
    if (!file || !table || !system.trim()) return;
    if (dirty) setPending({ rerun: true });
    else suggest(file, table);
  };

  // Changing the table or file throws the suggestions away, so with unsaved edits it asks first.
  const apply = (change: Pending) => {
    setPending(null);
    if ("rerun" in change) return void suggest(file!, table);
    if ("table" in change) setTable(change.table);
    else if ("system" in change) setSystem(change.system);
    else setFile(change.file);
    setRows([]);
    setCodes(null);
    setStatus({ kind: "", text: "" });
  };
  const request = (change: Pending) => (dirty ? setPending(change) : apply(change));
  // suggestions and approvals belong to a source system, so renaming it discards what is on screen
  const changeSystem = (value: string) => (rows.length > 0 ? request({ system: value }) : setSystem(value));
  const keepEditing = () => {
    // the file picker already shows the new file; put the one being edited back
    if (pending && "file" in pending && fileInput.current && file) {
      const dt = new DataTransfer();
      dt.items.add(file);
      fileInput.current.files = dt.files;
    }
    setPending(null);
  };

  const setTarget = (i: number, target: string) => {
    setRows(rows.map((x, j) => (j === i ? { ...x, target } : x)));
    setCodes(null); // code values were suggested for the old column mapping
  };

  const edited = (r: Row) => r.target !== r.suggested;
  const needsCheck = (r: Row) => !edited(r) && (["medium", "low"].includes(levelOf(r)) || [HEADER_ONLY, VALUES_ONLY, ELSEWHERE].includes(r.basis));
  // what the server will do on save: left as suggested, at or above the table's threshold, and backed by both header and values
  const threshold = used?.auto_approve ?? null;
  const alreadyApproved = (r: Row) => !edited(r) && r.basis === APPROVED;
  const willAutoApprove = (r: Row) =>
    !edited(r) && ![APPROVED, HEADER_ONLY, VALUES_ONLY].includes(r.basis) && threshold !== null && r.confidence >= threshold;
  const autoCount = rows.filter(willAutoApprove).length;
  const knownCount = rows.filter(alreadyApproved).length;
  const sharedWith = (r: Row) => rows.filter((x) => x !== r && x.target === r.target).map((x) => x.source_column);
  const toCheck = rows.filter(needsCheck).length;
  const clashes = rows.filter((r) => sharedWith(r).length > 0).length;
  const shown = rows.map((r, i) => ({ r, i })).filter(({ r }) => !onlyCheck || needsCheck(r) || sharedWith(r).length > 0);
  const codedRows = rows.filter((r) => codeListOf(r.target));

  const pairs = rows.map(({ source_column, target }) => ({ source_column, target }));
  const valuePairs: ValuePair[] = (codes ?? []).flatMap((c) =>
    c.values.filter((v) => v.chosen).map((v) => ({ source_column: c.source_column, source_value: v.source_value, target_value: v.chosen })),
  );
  const unmapped = (codes ?? []).reduce((n, c) => n + c.values.filter((v) => !v.chosen).length, 0);
  const valuesEdited = (codes ?? []).some((c) => c.values.some((v) => v.chosen !== (v.target_value ?? "")));
  const choiceKey = JSON.stringify([pairs.map((p) => p.target), valuePairs]);
  const editedCount = rows.filter(edited).length;
  const dirty = (editedCount > 0 || valuesEdited) && choiceKey !== kept; // edits that were neither saved nor downloaded
  const job = () => ({ file: file!, table: usedTable, pairs });

  useEffect(() => {
    if (!dirty) return;
    const warn = (e: BeforeUnloadEvent) => e.preventDefault(); // browser's own "leave site?" prompt
    window.addEventListener("beforeunload", warn);
    return () => window.removeEventListener("beforeunload", warn);
  }, [dirty]);

  const suggestCodes = () =>
    run(async () => {
      const got = await valueSuggestions(job(), system.trim());
      setCodes(got.map((c) => ({ ...c, values: c.values.map((v) => ({ ...v, chosen: v.target_value ?? "" })) })));
      const missing = got.reduce((n, c) => n + c.values.filter((v) => v.target_value === null).length, 0);
      return `Code values suggested for ${got.length} column${got.length === 1 ? "" : "s"}${missing ? `; ${missing} values need you to pick a code` : ""}.`;
    });

  const setCode = (ci: number, vi: number, value: string) =>
    setCodes(codes!.map((c, i) => (i !== ci ? c : { ...c, values: c.values.map((v, j) => (j === vi ? { ...v, chosen: value } : v)) })));

  const save = () => {
    run(async () => {
      const r = await saveMappings(job(), system.trim(), valuePairs);
      setKept(choiceKey);
      const parts = [`${r.auto_approved} column mapping${r.auto_approved === 1 ? "" : "s"} approved straight away`, `${r.pending} waiting for an admin`];
      if (valuePairs.length > 0) parts.push(`${r.values_added} code-value mapping${r.values_added === 1 ? "" : "s"} waiting for an admin`);
      const earlier = pairs.length - r.added;
      return `Saved: ${parts.join(", ")}.${earlier ? ` ${earlier} had been saved before and were left as they were.` : ""}`;
    });
  };

  const download = () =>
    run(async () => {
      const blob = await exportFile(job(), valuePairs);
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = `mapped_${file!.name}`;
      a.click();
      URL.revokeObjectURL(a.href);
      setKept(choiceKey);
      return `Downloaded mapped_${file!.name}: target column names as headers${valuePairs.length ? ", code values translated" : ""}.`;
    });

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
            Source file <small>CSV with column names in the first row, up to 5 MB</small>
            <input ref={fileInput} type="file" accept=".csv" required onChange={(e) => request({ file: e.target.files?.[0] ?? null })} />
          </label>
          <label className="field">
            Source system <small>suggestions and approvals are kept per system</small>
            <input type="text" required value={system} maxLength={60} placeholder="e.g. CORE-BANK-A" onChange={(e) => changeSystem(e.target.value)} />
          </label>
          <button className="primary" disabled={busy || !file || !table || !system.trim() || pending !== null}>
            Suggest mappings
          </button>
        </div>
        {pending && (
          <div className="banner warn" role="alertdialog" aria-label="Unsaved changes" style={{ marginTop: 12, marginBottom: 0 }}>
            You have changes that you haven't saved or downloaded.{" "}
            {"rerun" in pending
              ? "Asking for suggestions again"
              : "table" in pending
                ? "Switching table"
                : "system" in pending
                  ? "Changing the source system"
                  : "Choosing another file"}{" "}
            will discard
            them.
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
          <h2>2. Review the column suggestions</h2>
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
                  const ranked = r.candidates.filter((c) => c.target !== r.target);
                  const open = expanded.has(r.source_column);
                  const others = open ? ranked : ranked.filter((c) => c.score > 0).slice(0, 2);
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
                        {codeListOf(r.target) && <div className="muted">Coded: {codeListOf(r.target)}</div>}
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
                            {r.basis === ELSEWHERE && <div className="note">Approved for another source system; check it holds for this one.</div>}
                            {r.basis === VALUES_ONLY && <div className="note">Chosen from the values alone; the column name matches nothing here.</div>}
                            {r.basis === HEADER_ONLY && <div className="note">Chosen from the column name; the values look different.</div>}
                          </>
                        )}
                      </td>
                      <td data-label="Datatype">{r.datatype}</td>
                      <td data-label="Other likely targets">
                        <div className="chips">
                          {others.length === 0 && <span>—</span>}
                          {others.map((c) => (
                            <button type="button" key={c.target} title={`Use ${column(c.target)} instead`} onClick={() => setTarget(i, c.target)}>
                              {column(c.target)} <span>{pct(c.score)}</span>
                            </button>
                          ))}
                          {ranked.length > 2 && (
                            <button
                              type="button"
                              className="link"
                              aria-expanded={open}
                              onClick={() =>
                                setExpanded((s) => {
                                  const next = new Set(s);
                                  if (!next.delete(r.source_column)) next.add(r.source_column);
                                  return next;
                                })
                              }
                            >
                              {open ? "Show fewer" : `Show all ${ranked.length}`}
                            </button>
                          )}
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

          <h2 className="step">3. Map the code values</h2>
          {codedRows.length === 0 ? (
            <p>None of the chosen target columns uses a code list, so there is nothing to translate.</p>
          ) : (
            <>
              <p>
                {codedRows.length} of the chosen target columns hold codes, not text. For each, pick the target code that every source value
                stands for.
              </p>
              {codes === null ? (
                <button onClick={suggestCodes} disabled={busy}>
                  Suggest code values for {codedRows.length} column{codedRows.length === 1 ? "" : "s"}
                </button>
              ) : (
                codes.map((c, ci) => (
                  <div key={c.source_column} className="codes">
                    <h3>
                      {c.source_column} → {column(c.target)} <span className="muted">code list {c.code_name}</span>
                    </h3>
                    {c.too_many ? (
                      <p className="banner warn">
                        This column has {c.distinct} different values, too many for a code list. Check that it is mapped to the right target
                        column.
                      </p>
                    ) : (
                      <div className="wrap">
                        <table>
                          <thead>
                            <tr>
                              <th scope="col">Source value</th>
                              <th scope="col">Rows</th>
                              <th scope="col">Target code</th>
                              <th scope="col">Suggestion</th>
                            </tr>
                          </thead>
                          <tbody>
                            {c.values.map((v, vi) => {
                              const changed = v.chosen !== (v.target_value ?? "");
                              const level = valueLevel(v);
                              return (
                                <tr key={v.source_value} className={!v.chosen || (!changed && level !== "high" && level !== "approved") ? "flag" : undefined}>
                                  <td data-label="Source value" className="name">
                                    {v.source_value}
                                  </td>
                                  <td data-label="Rows">{v.count}</td>
                                  <td data-label="Target code">
                                    <select
                                      aria-label={`Target code for ${c.source_column} value ${v.source_value}`}
                                      value={v.chosen}
                                      onChange={(e) => setCode(ci, vi, e.target.value)}
                                    >
                                      <option value="">(leave as it is)</option>
                                      {(used.code_lists?.[c.code_name] ?? []).map((o) => (
                                        <option key={o.value} value={o.value}>
                                          {o.value} – {o.description}
                                        </option>
                                      ))}
                                    </select>
                                  </td>
                                  <td data-label="Suggestion">
                                    {changed ? (
                                      <span className="badge">Changed by you</span>
                                    ) : v.target_value === null ? (
                                      <span className="badge low">No suggestion — pick one</span>
                                    ) : (
                                      <>
                                        <span className={`badge ${level}`}>{LEVEL_LABEL[level]}</span>
                                        {level !== "approved" && <span className="pct">{v.basis}</span>}
                                      </>
                                    )}
                                  </td>
                                </tr>
                              );
                            })}
                          </tbody>
                        </table>
                      </div>
                    )}
                  </div>
                ))
              )}
            </>
          )}

          <h2 className="step">4. Finish</h2>
          <p>
            {threshold === null ? (
              <>Automatic approval is off for {usedTable}: every mapping you save waits for an admin.</>
            ) : (
              <>
                On save, <strong>{autoCount}</strong> of the {rows.length} column mappings are approved straight away: you left them as
                suggested, they are at or above {pct(threshold)} (the level set for {usedTable}), and both the column name and the
                values support them. The other{" "}
                <strong>{rows.length - autoCount - knownCount}</strong> wait for an admin
                {knownCount > 0 && <>; {knownCount} are already approved for this source system</>}. Auto-approved mappings can be reversed
                by an admin.
              </>
            )}
          </p>
          <div className="actions">
            <button className="primary" onClick={save} disabled={busy || !writes}>
              Save mappings
            </button>
            <button onClick={download} disabled={busy}>
              Download mapped file
            </button>
          </div>
          {!writes && <p className="muted">Saving is switched off on this site, so mappings can't be sent for review here. You can still download the file.</p>}
          {codedRows.length > 0 && codes === null && (
            <p className="muted">Code values are not translated in the download until you map them in step 3.</p>
          )}
          {unmapped > 0 && (
            <p className="muted">
              {unmapped} source value{unmapped === 1 ? " has" : "s have"} no target code chosen and will be left unchanged in the download.
            </p>
          )}
        </section>
      )}
    </>
  );
}
