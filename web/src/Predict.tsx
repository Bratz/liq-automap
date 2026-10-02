import { useEffect, useRef, useState, type FormEvent } from "react";
import { exportFile, getPlan, preview, saveMappings, sqlFile, valueSuggestions } from "./api";
import type { Assignment, ColumnValues, Outcome, Params, Plan, Planned, RuleCatalogue, TargetTable, ValuePair, ValueRow } from "./api";
import MappingDiagram, { type DiagramLink, type Tone } from "./MappingDiagram";
import { DEFAULT_PARAMS, describe, keyOf, RULE_GROUPS, SHORT } from "./ruleText";

const pct = (x: number) => `${Math.round(x * 100)}%`;

type Level = "approved" | "high" | "medium" | "low";
const LEVEL_LABEL: Record<Level, string> = { approved: "Approved rule", high: "High", medium: "Medium", low: "Low — check" };
const band = (approved: boolean, confidence: number, high: number, medium: number): Level =>
  approved ? "approved" : confidence >= high ? "high" : confidence >= medium ? "medium" : "low";
// Column suggestions. Measured on the demo schema (article_model.confidence_table, 315 simulated
// columns): 100% right at 0.6 and above, 73% below. On a file with abbreviated headers everything
// at 0.8 and above was right, with one miss at 0.77. So: High from 0.8, Low below 0.6.
const levelOf = (r: { basis: string; confidence: number }) => band(r.basis === APPROVED, r.confidence, 0.8, 0.6);
// Code values: the score is how the label matched (1 exact, 0.95 a word, 0.85 initials, 0.8 a prefix, 0.7 one letter).
const valueLevel = (v: ValueRow) => band(v.basis === "approved earlier", v.confidence, 0.8, 0.5);
const HEADER_ONLY = "header only"; // chosen from the header while the values do not look like that target
const VALUES_ONLY = "values only"; // chosen by the value network alone: the header matches nothing
const APPROVED = "approved earlier"; // already approved for this source system
const ELSEWHERE = "approved for another source system"; // a hint, not a rule
const ONE_SIDED = [HEADER_ONLY, VALUES_ONLY];

// One filled target column on screen. `suggested` is what the planner proposed for it (absent when
// the reviewer filled a target the planner had left empty); `error` is why the rule cannot run as edited.
type Row = Planned & { suggested?: Planned; error?: string };
type CodeRow = ValueRow & { chosen: string }; // chosen = the target code picked for this value; "" = leave as it is
type CodeColumn = Omit<ColumnValues, "values"> & { values: CodeRow[] };
type Status = { kind: "" | "ok" | "error"; text: string };
// A change the reviewer asked for while they had unsaved edits, held until they confirm or cancel.
type Pending = { table: string } | { file: File | null } | { system: string } | { rerun: true };

type Props = { tables: TargetTable[]; rules: RuleCatalogue | null; writes: boolean };

export default function Predict({ tables, rules, writes }: Props) {
  const [file, setFile] = useState<File | null>(null);
  const [table, setTable] = useState("");
  const [system, setSystem] = useState("");
  const [plan, setPlan] = useState<Plan | null>(null);
  const [rows, setRows] = useState<Row[]>([]);
  const [codes, setCodes] = useState<CodeColumn[] | null>(null); // null = not asked for yet (or stale)
  const [usedTable, setUsedTable] = useState(""); // the table the plan on screen is for
  const [onlyCheck, setOnlyCheck] = useState(false);
  const [view, setView] = useState<"picture" | "table">("picture");
  const [expanded, setExpanded] = useState<Set<string>>(new Set()); // targets showing their full ranking
  const [status, setStatus] = useState<Status>({ kind: "", text: "" });
  const [busy, setBusy] = useState(false);
  const [kept, setKept] = useState(""); // the choices as last saved or downloaded
  const [pending, setPending] = useState<Pending | null>(null);
  const [staging, setStaging] = useState(""); // the staging table the SQL reads from; blank = stg_<table>
  const fileInput = useRef<HTMLInputElement>(null);

  const chosen = tables.find((t) => t.table === table);
  const used = tables.find((t) => t.table === usedTable);
  const column = (target: string) => target.slice(usedTable.length + 1); // "loan.status" -> "status"
  const codeListOf = (target: string) => used?.coded?.[target];
  const arity = (rule: string) => rules?.rules.find((r) => r.rule === rule)?.sources ?? 1; // null = any number (join)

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
      const got = await getPlan(f, t, system.trim());
      setPlan(got);
      setRows(got.assignments.map((a) => ({ ...a, suggested: a })));
      setCodes(null);
      setUsedTable(t);
      setOnlyCheck(false);
      setExpanded(new Set());
      setKept("");
      const left = got.unused.length ? ` ${got.unused.length} source column${got.unused.length === 1 ? " is" : "s are"} not placed yet.` : "";
      return `Suggestions ready: ${got.assignments.length} target columns filled from ${got.sources.length} source columns.${left}`;
    });

  const submit = (e: FormEvent) => {
    e.preventDefault();
    if (!file || !table || !system.trim()) return;
    if (dirty) setPending({ rerun: true });
    else suggest(file, table);
  };

  // Changing the table, file or system throws the suggestions away, so with unsaved edits it asks first.
  const apply = (change: Pending) => {
    setPending(null);
    if ("rerun" in change) return void suggest(file!, table);
    if ("table" in change) setTable(change.table);
    else if ("system" in change) setSystem(change.system);
    else setFile(change.file);
    setPlan(null);
    setRows([]);
    setCodes(null);
    setStatus({ kind: "", text: "" });
  };
  const request = (change: Pending) => (dirty ? setPending(change) : apply(change));
  const changeSystem = (value: string) => (plan ? request({ system: value }) : setSystem(value));
  const keepEditing = () => {
    // the file picker already shows the new file; put the one being edited back
    if (pending && "file" in pending && fileInput.current && file) {
      const dt = new DataTransfer();
      dt.items.add(file);
      fileInput.current.files = dt.files;
    }
    setPending(null);
  };

  // ---- editing an assignment: change it, then ask the server what it now produces ----
  const refresh = async (a: Assignment) => {
    let outcome: Partial<Outcome> & { error?: string };
    try {
      outcome = { ...(await preview({ file: file!, table: usedTable, assignments: [a] }))[0], error: undefined };
    } catch (e) {
      outcome = { sample: [], error: (e as Error).message };
    }
    // only if the row still holds this very assignment: a later edit may have overtaken the answer
    setRows((all) => all.map((r) => (r.target === a.target && keyOf(r) === keyOf(a) ? { ...r, ...outcome } : r)));
  };
  const put = (next: Row) => {
    setRows((all) => (all.some((r) => r.target === next.target) ? all.map((r) => (r.target === next.target ? next : r)) : [...all, next]));
    setCodes(null); // code values were suggested for the old assignments
    void refresh(next);
  };
  const edit = (r: Row, change: Partial<Assignment>) => put({ ...r, ...change, error: undefined });
  const setRule = (r: Row, rule: string) => {
    // a constant reads no column; coming back from one, start with a column nothing uses yet
    const from = r.sources.length ? r.sources : [(unused[0] ?? plan!.sources[0]).name];
    edit(r, { rule, params: DEFAULT_PARAMS[rule] ?? {}, sources: arity(rule) === 0 ? [] : arity(rule) === 1 ? from.slice(0, 1) : from });
  };
  const setParam = (r: Row, name: string, value: string | number) => edit(r, { params: { ...r.params, [name]: value } });
  const blankRow = { confidence: 0, basis: "", note: "", sample: [], misfits: { count: 0, rows: 0, examples: [] } };
  const fill = (target: string, source: string) => put({ target, rule: "copy", sources: [source], params: {}, ...blankRow });
  // nothing to ask the server until a value is typed, so the row starts out asking for one
  const fillConstant = (target: string) => {
    setRows((all) => [...all, { target, rule: "constant", sources: [], params: { value: "" }, ...blankRow, error: "type the value to put on every row" }]);
    setCodes(null);
  };
  const useSource = (target: string, source: string) => {
    const row = rows.find((r) => r.target === target);
    return row ? edit(row, { rule: "copy", sources: [source], params: {} }) : fill(target, source);
  };
  const clear = (target: string) => {
    setRows((all) => all.filter((r) => r.target !== target));
    setCodes(null);
  };
  const undo = (r: Row) => (r.suggested ? put({ ...r.suggested, suggested: r.suggested }) : clear(r.target));

  // ---- what the screen reports ----
  const edited = (r: Row) => !r.suggested || keyOf(r) !== keyOf(r.suggested);
  const needsCheck = (r: Row) =>
    !!r.error || r.misfits.count > 0 || (!edited(r) && (["medium", "low"].includes(levelOf(r)) || [...ONE_SIDED, ELSEWHERE].includes(r.basis)));
  const byTarget = new Map(rows.map((r) => [r.target, r]));
  const usedSources = new Set(rows.flatMap((r) => r.sources));
  const unused = (plan?.sources ?? []).filter((s) => !usedSources.has(s.name));
  const targets = used?.targets ?? [];
  const mandatory = new Set(used?.mandatory ?? []);
  const required = targets.filter((t) => mandatory.has(t) && !byTarget.has(t)); // must be filled, and are not
  const shownTargets = targets.filter((t) => !onlyCheck || (byTarget.has(t) ? needsCheck(byTarget.get(t)!) : mandatory.has(t)));
  const toCheck = rows.filter(needsCheck).length;
  // the picture: one line per source a target is filled from, coloured by how sure it is
  const toneOf = (r: Row): Tone => {
    if (r.error) return "bad";
    if (edited(r)) return "info";
    const level = levelOf(r);
    return level === "low" ? "bad" : level === "medium" || needsCheck(r) ? "warn" : "good";
  };
  const links: DiagramLink[] = rows.flatMap((r) => r.sources.map((source) => ({ source, target: r.target, tone: toneOf(r), label: SHORT[r.rule] ?? "" })));
  const openInTable = (target: string) => {
    setOnlyCheck(false);
    setView("table");
    setTimeout(() => document.getElementById(`row-${target}`)?.scrollIntoView({ block: "center" }), 0);
  };
  const codedRows = rows.filter((r) => codeListOf(r.target));
  const broken = rows.filter((r) => r.error).length;

  // what the server will do on save: left as suggested, at or above the table's level, backed by both header and values
  const threshold = used?.auto_approve ?? null;
  const willAutoApprove = (r: Row) =>
    !edited(r) && ![APPROVED, ...ONE_SIDED].includes(r.basis) && threshold !== null && r.confidence >= threshold;
  const autoCount = rows.filter(willAutoApprove).length;
  const knownCount = rows.filter((r) => !edited(r) && r.basis === APPROVED).length;

  const valuePairs: ValuePair[] = (codes ?? []).flatMap((c) =>
    c.values.filter((v) => v.chosen).map((v) => ({ target: c.target, source_value: v.source_value, target_value: v.chosen })),
  );
  const unmapped = (codes ?? []).reduce((n, c) => n + c.values.filter((v) => !v.chosen).length, 0);
  const valuesEdited = (codes ?? []).some((c) => c.values.some((v) => v.chosen !== (v.target_value ?? "")));
  const choiceKey = JSON.stringify([rows.map(keyOf).sort(), valuePairs]);
  const dirty = (rows.some(edited) || valuesEdited) && choiceKey !== kept; // edits that were neither saved nor downloaded
  const job = () => ({ file: file!, table: usedTable, assignments: rows });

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

  const save = () =>
    run(async () => {
      const r = await saveMappings(job(), system.trim(), valuePairs);
      setKept(choiceKey);
      const parts = [`${r.auto_approved} column mapping${r.auto_approved === 1 ? "" : "s"} approved straight away`, `${r.pending} waiting for an admin`];
      if (valuePairs.length > 0) parts.push(`${r.values_added} code-value mapping${r.values_added === 1 ? "" : "s"} waiting for an admin`);
      const earlier = rows.length - r.added;
      return `Saved: ${parts.join(", ")}.${earlier ? ` ${earlier} had been saved before and were left as they were.` : ""}`;
    });

  const hand = (blob: Blob, name: string) => {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = name;
    a.click();
    URL.revokeObjectURL(a.href);
    setKept(choiceKey);
  };
  const download = () =>
    run(async () => {
      hand(await exportFile(job(), valuePairs), `mapped_${file!.name}`);
      return `Downloaded mapped_${file!.name}: one column per filled target column${valuePairs.length ? ", code values translated" : ""}.`;
    });
  const stagingTable = staging.trim() || `stg_${usedTable}`;
  const downloadSql = () =>
    run(async () => {
      const name = `${usedTable}_from_${file!.name.replace(/\.csv$/i, "")}.sql`;
      hand(await sqlFile(job(), system.trim(), stagingTable, valuePairs), name);
      return `Downloaded ${name}: one INSERT … SELECT reading from ${stagingTable}. It has not been run anywhere; its review notes say what to check.`;
    });

  const sourceSelect = (r: Row, i: number) => (
    <select
      key={i}
      aria-label={`Source column ${i + 1} for ${column(r.target)}`}
      value={r.sources[i]}
      onChange={(e) => edit(r, { sources: r.sources.map((s, j) => (j === i ? e.target.value : s)) })}
    >
      {plan!.sources.map((s) => (
        <option key={s.name}>{s.name}</option>
      ))}
    </select>
  );

  const paramInputs = (r: Row) => {
    const text = (name: string, label: string, width = 5) => (
      <label className="param">
        {label}{" "}
        <input type="text" size={width} value={String(r.params[name] ?? "")} aria-label={`${label} for ${column(r.target)}`}
               onChange={(e) => setParam(r, name, e.target.value)} />
      </label>
    );
    const num = (name: string, label: string) => (
      <label className="param">
        {label}{" "}
        <input type="number" min={1} value={String(r.params[name] ?? "")} aria-label={`${label} for ${column(r.target)}`}
               onChange={(e) => setParam(r, name, e.target.value === "" ? "" : Number(e.target.value))} />
      </label>
    );
    const pick = (name: string, label: string, options: string[]) => (
      <label className="param">
        {label}{" "}
        <select value={String(r.params[name] ?? "")} aria-label={`${label} for ${column(r.target)}`} onChange={(e) => setParam(r, name, e.target.value)}>
          {options.map((o) => (
            <option key={o}>{o}</option>
          ))}
        </select>
      </label>
    );
    switch (r.rule) {
      case "lpad":
        return <>{num("width", "to length")}{text("fill", "with", 1)}</>;
      case "split_part":
        return <>{text("delimiter", "split on", 2)}{num("index", "take part")}</>;
      case "substring":
        return <>{num("start", "from character")}{num("length", "length")}</>;
      case "join":
        return text("separator", "joined with", 2);
      case "date":
        return pick("format", "source writes dates as", rules?.date_formats ?? []);
      case "number":
        return pick("style", "source writes numbers as", rules?.number_styles ?? []);
      case "constant":
        return text("value", "value on every row", 16);
      default:
        return null;
    }
  };

  const fromCell = (r: Row) => (
    <>
      <div className="editor">
        <select aria-label={`Rule for ${column(r.target)}`} value={r.rule} onChange={(e) => (e.target.value === "" ? clear(r.target) : setRule(r, e.target.value))}>
          {RULE_GROUPS.map((g) => (
            <optgroup key={g.label} label={g.label}>
              {g.rules.map(([rule, label]) => (
                <option key={rule} value={rule}>
                  {label}
                </option>
              ))}
            </optgroup>
          ))}
          <option value="">— leave this target empty —</option>
        </select>
        {r.sources.map((_, i) => (
          <span key={i} className="source">
            {sourceSelect(r, i)}
            {r.rule === "join" && r.sources.length > 1 && (
              <button type="button" className="link" aria-label={`Remove ${r.sources[i]} from ${column(r.target)}`}
                      onClick={() => edit(r, { sources: r.sources.filter((_, j) => j !== i) })}>
                remove
              </button>
            )}
          </span>
        ))}
        {r.rule === "join" && (
          <button type="button" className="link" onClick={() => edit(r, { sources: [...r.sources, (unused[0] ?? plan!.sources[0]).name] })}>
            + add a column
          </button>
        )}
        {paramInputs(r)}
      </div>
      {codeListOf(r.target) && <div className="muted">Coded: {codeListOf(r.target)}</div>}
    </>
  );

  const resultCell = (r: Row) =>
    r.error ? (
      <div className="note">This rule cannot run: {r.error}</div>
    ) : (
      <>
        <div className="sample">{r.sample.length ? r.sample.join(" · ") : "(no values)"}</div>
        {r.misfits.count > 0 && (
          <div className="note">
            {r.misfits.count} of {r.misfits.rows} rows don't fit this rule, e.g. {r.misfits.examples.map((x) => `“${x}”`).join(", ")}. They get its
            best effort.
          </div>
        )}
        {r.note && <div className="note">{r.note}</div>}
      </>
    );

  const confidenceCell = (r: Row) => {
    if (edited(r))
      return (
        <>
          <span className="badge">Changed by you</span>{" "}
          <button type="button" className="small" onClick={() => undo(r)}>
            Undo
          </button>
        </>
      );
    const level = levelOf(r);
    return (
      <>
        <span className={`badge ${level}`}>{LEVEL_LABEL[level]}</span>
        {level !== "approved" && <span className="pct">{pct(r.confidence)}</span>}
        {r.basis === ELSEWHERE && <div className="note">Approved for another source system; check it holds for this one.</div>}
        {r.basis === VALUES_ONLY && <div className="note">Chosen from the values alone; the column name matches nothing here.</div>}
        {r.basis === HEADER_ONLY && <div className="note">Chosen from the column name; the values look different.</div>}
      </>
    );
  };

  const otherSources = (target: string, current: string[]) => {
    const ranked = (plan!.ranking[target] ?? []).filter((c) => !current.includes(c.source));
    const open = expanded.has(target);
    const shown = open ? ranked : ranked.filter((c) => c.score > 0).slice(0, 2);
    return (
      <div className="chips">
        {shown.length === 0 && <span>—</span>}
        {shown.map((c) => (
          <button type="button" key={c.source} title={`Fill ${column(target)} from ${c.source} instead`} onClick={() => useSource(target, c.source)}>
            {c.source} <span>{pct(c.score)}</span>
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
                if (!next.delete(target)) next.add(target);
                return next;
              })
            }
          >
            {open ? "Show fewer" : `Show all ${ranked.length}`}
          </button>
        )}
      </div>
    );
  };

  return (
    <>
      <form className="card" onSubmit={submit}>
        <h2>1. Choose the target table and the source file</h2>
        <p>Every column of the target table is filled from the file's columns: copied, split, joined or reformatted.</p>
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
            will discard them.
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
            values together with its name, so it is usually better than that; files that look different from the target data will do worse.
          </details>
        )}
      </form>

      {status.text && (
        <p className={`banner ${status.kind}`} role={status.kind === "error" ? "alert" : "status"}>
          {status.text}
        </p>
      )}

      {plan && used && (
        <section className="card">
          <h2>2. Review how each target column is filled</h2>
          <p>
The picture shows which source columns fill which columns of {usedTable}; the table is where a rule, its source column and
            its settings are changed. Both show the same plan.
          </p>
          {required.length > 0 && (
            <p className="banner warn" role="status">
              <strong>Required and not filled:</strong> {required.map(column).join(", ")}. The target insists on these, so saving waits
              until each is filled: from a source column, or with a constant if the file has nothing for it.
            </p>
          )}
          {unused.length > 0 && (
            <p className="banner warn" role="status">
              <strong>Not used yet:</strong> {unused.map((s) => s.name).join(", ")}. Every source column has to be used somewhere before
              you can save: fill a target from it, or add it to a join.
            </p>
          )}
          <div className="toolbar">
            <span>
              <strong>{rows.length}</strong> of {targets.length} target columns filled · <strong>{toCheck}</strong> to check
              {required.length > 0 && (
                <>
                  {" "}
                  · <strong>{required.length}</strong> required column{required.length === 1 ? "" : "s"} not filled
                </>
              )}
              {unused.length > 0 && (
                <>
                  {" "}
                  · <strong>{unused.length}</strong> source column{unused.length === 1 ? "" : "s"} not used
                </>
              )}
            </span>
            <span className="spacer" />
            <div className="pills" role="group" aria-label="How to show the mapping">
              <button type="button" aria-pressed={view === "picture"} onClick={() => setView("picture")}>
                Picture
              </button>
              <button type="button" aria-pressed={view === "table"} onClick={() => setView("table")}>
                Table
              </button>
            </div>
          </div>
          {view === "picture" && (
            <MappingDiagram
              sources={plan.sources.map((s) => ({ name: s.name, used: usedSources.has(s.name) }))}
              targets={targets.map((t) => ({
                id: t, label: column(t), filled: byTarget.has(t), coded: !!codeListOf(t),
                mandatory: mandatory.has(t), constant: byTarget.get(t)?.rule === "constant",
              }))}
              links={links}
              onLink={(source, target) => useSource(target, source)}
              onOpen={openInTable}
            />
          )}
          <div hidden={view !== "table"}>
            <label className="check">
              <input type="checkbox" checked={onlyCheck} onChange={(e) => setOnlyCheck(e.target.checked)} /> Show only columns that need attention
            </label>
          </div>
          <div className="wrap" hidden={view !== "table"}>
            <table className="plan">
              <thead>
                <tr>
                  <th scope="col">Target column</th>
                  <th scope="col">Filled from</th>
                  <th scope="col">Result</th>
                  <th scope="col">Confidence</th>
                  <th scope="col">Other source columns</th>
                </tr>
              </thead>
              <tbody>
                {shownTargets.map((t) => {
                  const r = byTarget.get(t);
                  if (!r)
                    return (
                      <tr key={t} id={`row-${t}`} className={mandatory.has(t) ? "flag" : undefined}>
                        <td data-label="Target column" className="name">
                          {column(t)} {mandatory.has(t) && <span className="tag bad">required</span>}
                        </td>
                        <td data-label="Filled from" colSpan={3}>
                          <span className="muted">Not filled. </span>
                          <select aria-label={`Fill ${column(t)} from`} value="" onChange={(e) => e.target.value && fill(t, e.target.value)}>
                            <option value="">Fill from…</option>
                            {plan.sources.map((s) => (
                              <option key={s.name}>{s.name}</option>
                            ))}
                          </select>{" "}
                          <button type="button" className="small" aria-label={`Fill ${column(t)} with a constant`} onClick={() => fillConstant(t)}>
                            Use a constant
                          </button>
                        </td>
                        <td data-label="Other source columns">{otherSources(t, [])}</td>
                      </tr>
                    );
                  return (
                    <tr key={t} id={`row-${t}`} className={needsCheck(r) ? "flag" : undefined}>
                      <td data-label="Target column" className="name">
                        {column(t)} {mandatory.has(t) && <span className="tag">required</span>}
                      </td>
                      <td data-label="Filled from">{fromCell(r)}</td>
                      <td data-label="Result">{resultCell(r)}</td>
                      <td data-label="Confidence">{confidenceCell(r)}</td>
                      <td data-label="Other source columns">{otherSources(t, r.sources)}</td>
                    </tr>
                  );
                })}
                {shownTargets.length === 0 && (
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
            <p>None of the filled target columns uses a code list, so there is nothing to translate.</p>
          ) : (
            <>
              <p>
                {codedRows.length} of the filled target columns hold codes, not text. For each, pick the target code that every source
                value stands for.
              </p>
              {codes === null ? (
                <button onClick={suggestCodes} disabled={busy || broken > 0}>
                  Suggest code values for {codedRows.length} column{codedRows.length === 1 ? "" : "s"}
                </button>
              ) : (
                codes.map((c, ci) => (
                  <div key={c.target} className="codes">
                    <h3>
                      {c.sources.join(" + ")} → {column(c.target)} <span className="muted">code list {c.code_name}</span>
                    </h3>
                    {c.too_many ? (
                      <p className="banner warn">
                        This column has {c.distinct} different values, too many for a code list. Check that the right source fills it.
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
                                      aria-label={`Target code for ${column(c.target)} value ${v.source_value}`}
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
                On save, <strong>{autoCount}</strong> of the {rows.length} mappings are approved straight away: you left them as suggested,
                they are at or above {pct(threshold)} (the level set for {usedTable}), and both the column name and the values support them.
                The other <strong>{rows.length - autoCount - knownCount}</strong> wait for an admin
                {knownCount > 0 && <>; {knownCount} are already approved for this source system</>}. Auto-approved mappings can be reversed
                by an admin.
              </>
            )}
          </p>
          <div className="actions">
            <button className="primary" onClick={save}
                    disabled={busy || !writes || unused.length > 0 || required.length > 0 || broken > 0 || rows.length === 0}>
              Save mappings
            </button>
            <button onClick={download} disabled={busy || broken > 0 || rows.length === 0}>
              Download mapped file
            </button>
          </div>
          <div className="actions" style={{ marginTop: 12 }}>
            <label className="param">
              SQL for the ETL team, reading from staging table{" "}
              <input type="text" size={22} maxLength={120} value={staging} placeholder={`stg_${usedTable}`} onChange={(e) => setStaging(e.target.value)} />
            </label>
            <button onClick={downloadSql} disabled={busy || broken > 0 || rows.length === 0}>
              Download SQL
            </button>
          </div>
          <p className="muted">
            The SQL is one INSERT … SELECT in generic ANSI SQL, with the same rules as the mapped file. It is a specification to review
            and adapt to your database, not something this site runs; the staging table is expected to hold the file as loaded.
          </p>
          {!writes && <p className="muted">Saving is switched off on this site, so mappings can't be sent for review here. You can still download the file.</p>}
          {writes && unused.length > 0 && <p className="muted">Saving waits until every source column is used. The download leaves unused columns out.</p>}
          {writes && required.length > 0 && <p className="muted">Saving waits until every required target column is filled. The downloads leave them out.</p>}
          {broken > 0 && <p className="muted">{broken} rule{broken === 1 ? "" : "s"} cannot run as set; fix or undo them first.</p>}
          {codedRows.length > 0 && codes === null && <p className="muted">Code values are not translated in the download until you map them in step 3.</p>}
          {unmapped > 0 && (
            <p className="muted">
              {unmapped} source value{unmapped === 1 ? " has" : "s have"} no target code chosen and will be left unchanged in the download.
            </p>
          )}
          <details>
            <summary>The plan in words</summary>
            <ul>
              {rows.map((r) => (
                <li key={r.target}>
                  {column(r.target)} ← {describe(r)}
                </li>
              ))}
            </ul>
          </details>
        </section>
      )}
    </>
  );
}

export type { Params };
