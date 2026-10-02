import { useEffect, useRef, useState, type FormEvent } from "react";
import { check, exportFile, getPlan, saveMappings, sqlFile, suggestTables } from "./api";
import type { Check, Group, Numbered, RuleCatalogue, Structure, Suggestion, TableJob, TargetTable } from "./api";
import MappingDiagram, { type DiagramLink } from "./MappingDiagram";
import {
  APPROVED, canonical, edited, editor, jobOf, needsCheck, ONE_SIDED, pct, toneOf, usedColumns, valuePairs, valuesEdited,
  type Row, type TableState, type Update,
} from "./planState";
import { describe, keyOf, SHORT } from "./ruleText";
import TableReview from "./TableReview";

type Status = { kind: "" | "ok" | "error"; text: string };
// A change the reviewer asked for while they had unsaved edits, held until they confirm or cancel.
type Pending = { what: string; apply: () => void; file?: boolean };
type Props = { tables: TargetTable[]; rules: RuleCatalogue | null; writes: boolean };

const WHY: Record<string, string> = {
  "column names": "columns of its own are named in the file",
  "record type": "a record-type column names it",
  "approved earlier": "approved for this source system",
};
const plural = (n: number, noun: string) => `${n} ${noun}${n === 1 ? "" : "s"}`;

/** The repeating group made of the ticked numbered columns: one member per number they all have. */
function groupOf(chosen: Numbered[]): Group | null {
  if (!chosen.length) return null;
  const numbers = Object.keys(chosen[0].columns).filter((n) => chosen.every((t) => n in t.columns));
  return numbers.length >= 2 ? { members: numbers.map((n) => chosen.map((t) => t.columns[n])) } : null;
}

export default function Predict({ tables, rules, writes }: Props) {
  const [file, setFile] = useState<File | null>(null);
  const [system, setSystem] = useState("");
  const [found, setFound] = useState<Suggestion | null>(null); // what the file seems to feed
  const [picked, setPicked] = useState<Record<string, Structure>>({}); // the tables ticked, each with its rows
  const [states, setStates] = useState<TableState[] | null>(null); // the plans being reviewed
  const [report, setReport] = useState<Check | null>(null); // null = being worked out, or a rule cannot run
  const [tab, setTab] = useState("overview"); // "overview" or a table
  const [open, setOpen] = useState<{ table: string; target: string } | null>(null);
  const [staging, setStaging] = useState(""); // the staging table the SQL reads from; blank = stg_<file>
  const [status, setStatus] = useState<Status>({ kind: "", text: "" });
  const [busy, setBusy] = useState(false);
  const [kept, setKept] = useState(""); // the choices as last saved or downloaded
  const [pending, setPending] = useState<Pending | null>(null);
  const fileInput = useRef<HTMLInputElement>(null);

  const info = (table: string) => tables.find((t) => t.table === table)!;
  const arity = (rule: string) => rules?.rules.find((r) => r.rule === rule)?.sources ?? 1;
  const update: Update = (table, change) => setStates((all) => all && all.map((s) => (s.table === table ? change(s) : s)));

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

  // ---- what the screen reports ----
  const all = states ?? [];
  const jobs: TableJob[] = all.map(jobOf);
  const broken = all.reduce((n, s) => n + s.rows.filter((r) => r.error).length, 0);
  const filled = all.reduce((n, s) => n + s.rows.length, 0);
  const used = new Set(all.flatMap((s) => [...usedColumns(s)]));
  const loose = new Set((found?.columns ?? []).filter((c) => !used.has(c))); // columns of the file no table uses
  const requiredOf = (s: TableState) => (info(s.table).mandatory ?? []).filter((t) => !s.rows.some((r) => r.target === t));
  const required = all.flatMap(requiredOf);
  const conflicts = (report?.tables ?? []).filter((t) => t.conflicts > 0).map((t) => t.table);
  const reportOf = (table: string) => report?.tables.find((t) => t.table === table);

  const choiceKey = JSON.stringify(all.map((s) => [s.table, s.structure, s.rows.map(keyOf).sort(), valuePairs(s)]));
  const dirty = all.some((s) => s.rows.some(edited) || valuesEdited(s)) && choiceKey !== kept; // edits neither saved nor downloaded

  useEffect(() => {
    if (!dirty) return;
    const warn = (e: BeforeUnloadEvent) => e.preventDefault(); // browser's own "leave site?" prompt
    window.addEventListener("beforeunload", warn);
    return () => window.removeEventListener("beforeunload", warn);
  }, [dirty]);

  // After every change, ask the server what the tables now produce: rows written, keys that disagree.
  const jobsKey = JSON.stringify(jobs);
  useEffect(() => {
    setReport(null);
    if (!file || !states || broken > 0 || filled === 0) return;
    let stale = false;
    const timer = setTimeout(() => {
      check(file, jobs)
        .then((r) => !stale && setReport(r))
        .catch(() => undefined); // a rule that cannot run is already shown on its row
    }, 400);
    return () => {
      stale = true;
      clearTimeout(timer);
    };
  }, [jobsKey, file]);

  // ---- step 1: the file ----
  const reset = () => {
    setFound(null);
    setPicked({});
    setStates(null);
    setStatus({ kind: "", text: "" });
  };
  const request = (change: Pending) => (dirty ? setPending(change) : change.apply());
  const confirm = () => {
    pending!.apply();
    setPending(null);
  };
  const keepEditing = () => {
    // the file picker already shows the new file; put the one being edited back
    if (pending?.file && fileInput.current && file) {
      const dt = new DataTransfer();
      dt.items.add(file);
      fileInput.current.files = dt.files;
    }
    setPending(null);
  };
  const find = (f: File) =>
    run(async () => {
      const got = await suggestTables(f, system.trim());
      setFound(got);
      setPicked(Object.fromEntries(got.tables.filter((t) => t.suggested).map((t) => [t.table, { filter: t.filter, group: t.group }])));
      setStates(null);
      const n = got.tables.filter((t) => t.suggested).length;
      return n
        ? `The file has ${plural(got.rows, "row")} and ${plural(got.columns.length, "column")}. It looks like it feeds ${plural(n, "table")}; check the choice below.`
        : "No target table could be told from the column names. Choose the tables below.";
    });
  const submit = (e: FormEvent) => {
    e.preventDefault();
    if (file && system.trim()) request({ what: "Looking for the target tables again", apply: () => void find(file) });
  };

  // ---- step 2: the tables, and which rows feed each ----
  const names = Object.keys(picked);
  const choose = (next: Record<string, Structure>) =>
    request({
      what: "Changing the tables or their rows",
      apply: () => {
        setPicked(next);
        setStates(null);
      },
    });
  const setStructure = (table: string, change: Partial<Structure>) => choose({ ...picked, [table]: { ...picked[table], ...change } });
  const toggle = (table: string) => {
    const { [table]: gone, ...rest } = picked;
    const suggestion = found!.tables.find((t) => t.table === table)!;
    choose(gone ? rest : { ...picked, [table]: { filter: suggestion.filter, group: suggestion.group } });
  };
  const ticked = (table: string, n: Numbered) => (picked[table].group?.members ?? []).some((m) => m.includes(Object.values(n.columns)[0]));
  const toggleNumbered = (table: string, n: Numbered) => {
    const now = found!.numbered.filter((t) => (t === n ? !ticked(table, t) : ticked(table, t)));
    setStructure(table, { group: groupOf(now) });
  };
  const suggest = () =>
    run(async () => {
      const order = found!.tables.map((t) => t.table).filter((t) => t in picked);
      const shell: TableJob[] = order.map((t) => ({ table: t, ...picked[t], assignments: [] }));
      const next: TableState[] = [];
      for (const [i, t] of order.entries()) {
        setStatus({ kind: "", text: `Working out how to fill ${t} (${i + 1} of ${order.length})…` });
        const plan = await getPlan(file!, t, system.trim(), shell);
        next.push({ table: t, structure: picked[t], plan, rows: plan.assignments.map((a) => ({ ...a, suggested: a })), codes: null });
      }
      setStates(next);
      setTab(next.length === 1 ? next[0].table : "overview");
      setKept("");
      const n = next.reduce((sum, s) => sum + s.rows.length, 0);
      const placed = new Set(next.flatMap((s) => [...usedColumns(s)]));
      const left = found!.columns.filter((c) => !placed.has(c)).length;
      return `Suggestions ready: ${plural(n, "target column")} filled in ${plural(next.length, "table")}.${
        left ? ` ${plural(left, "source column")} could not be placed by name; place ${left === 1 ? "it" : "them"} by hand.` : ""
      }`;
    });

  // ---- step 3: the overview across all tables ----
  const overviewTargets = all.flatMap((s) => {
    const t = info(s.table);
    const mandatory = new Set(t.mandatory ?? []);
    const by = new Map(s.rows.map((r) => [r.target, r]));
    // every filled column, and the required ones still empty; optional empty columns are shown in the table's own view
    return t.targets
      .filter((id) => by.has(id) || mandatory.has(id))
      .map((id) => ({
        id, label: all.length > 1 ? id.replace(".", " · ") : id.slice(s.table.length + 1), filled: by.has(id), coded: !!t.coded?.[id],
        mandatory: mandatory.has(id), constant: by.get(id)?.rule === "constant",
      }));
  });
  const overviewLinks: DiagramLink[] = all.flatMap((s) =>
    s.rows.flatMap((r) => r.sources.map((source) => ({ source, target: r.target, tone: toneOf(r), label: SHORT[r.rule] ?? "" }))),
  );
  const stateOf = (target: string) => all.find((s) => target.startsWith(s.table + "."))!;
  const link = (source: string, target: string) => {
    const s = stateOf(target);
    const column = canonical(s.structure, source);
    if (!s.plan.sources.some((c) => c.name === column)) return setStatus({ kind: "error", text: `${source} is not among the rows that feed ${s.table}.` });
    editor(file!, s, update, arity).useSource(target, column);
  };
  const openTarget = (target: string) => {
    const table = stateOf(target).table;
    setTab(table);
    setOpen({ table, target });
  };

  // ---- step 4: finish ----
  const willAutoApprove = (s: TableState, r: Row) => {
    const threshold = info(s.table).auto_approve ?? null;
    return !edited(r) && ![APPROVED, ...ONE_SIDED].includes(r.basis) && threshold !== null && r.confidence >= threshold;
  };
  const autoCount = all.reduce((n, s) => n + s.rows.filter((r) => willAutoApprove(s, r)).length, 0);
  const knownCount = all.reduce((n, s) => n + s.rows.filter((r) => !edited(r) && r.basis === APPROVED).length, 0);
  const unmapped = all.reduce((n, s) => n + (s.codes ?? []).reduce((m, c) => m + c.values.filter((v) => !v.chosen).length, 0), 0);
  const codesWaiting = all.filter((s) => s.codes === null && s.rows.some((r) => info(s.table).coded?.[r.target])).map((s) => s.table);
  const base = file ? file.name.replace(/\.csv$/i, "") : "";
  const stagingTable = staging.trim() || `stg_${base.replace(/[^A-Za-z0-9_]+/g, "_") || "file"}`;

  const save = () =>
    run(async () => {
      const total = { added: 0, auto_approved: 0, pending: 0, values_added: 0, structure_added: 0 };
      for (const [i, s] of all.entries()) {
        setStatus({ kind: "", text: `Saving ${s.table} (${i + 1} of ${all.length})…` });
        const r = await saveMappings(file!, jobs, s.table, system.trim());
        for (const k of Object.keys(total) as (keyof typeof total)[]) total[k] += r[k];
      }
      setKept(choiceKey);
      const parts = [`${plural(total.auto_approved, "column mapping")} approved straight away`, `${total.pending} waiting for an admin`];
      if (total.values_added) parts.push(`${plural(total.values_added, "code-value mapping")} waiting for an admin`);
      if (total.structure_added) parts.push(`the rows feeding ${plural(total.structure_added, "table")} waiting for an admin`);
      const earlier = filled - total.added;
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
  const download = (which: TableJob[]) =>
    run(async () => {
      const name = which.length > 1 ? `mapped_${base}.zip` : all.length > 1 ? `${which[0].table}_from_${base}.csv` : `mapped_${file!.name}`;
      hand(await exportFile(file!, which), name);
      return which.length > 1
        ? `Downloaded ${name}: one CSV per target table, one row per key.`
        : `Downloaded ${name}: one column per filled column of ${which[0].table}.`;
    });
  const downloadSql = (which: TableJob[]) =>
    run(async () => {
      const name = `${which.length > 1 ? "mapping" : which[0].table}_from_${base}.sql`;
      hand(await sqlFile(file!, which, system.trim(), stagingTable), name);
      return `Downloaded ${name}: ${which.length > 1 ? `${which.length} INSERT … SELECT statements` : "one INSERT … SELECT"} reading from ${stagingTable}. It has not been run anywhere; its review notes say what to check.`;
    });

  const structureControls = (table: string) => {
    const s = picked[table];
    const routes = Object.keys(found!.filter_values);
    return (
      <div className="structure">
        {routes.length > 0 && (
          <div className="editor">
            <label className="param">
              Rows that feed it{" "}
              <select
                aria-label={`Rows that feed ${table}`}
                value={s.filter?.column ?? ""}
                onChange={(e) => setStructure(table, { filter: e.target.value ? { column: e.target.value, values: [] } : null })}
              >
                <option value="">every row</option>
                {routes.map((c) => (
                  <option key={c} value={c}>
                    only where {c} is…
                  </option>
                ))}
              </select>
            </label>
            {s.filter &&
              found!.filter_values[s.filter.column].map((v) => (
                <label key={v} className="param">
                  <input
                    type="checkbox"
                    checked={s.filter!.values.includes(v)}
                    onChange={(e) =>
                      setStructure(table, {
                        filter: { column: s.filter!.column, values: e.target.checked ? [...s.filter!.values, v] : s.filter!.values.filter((x) => x !== v) },
                      })
                    }
                  />
                  {v}
                </label>
              ))}
            {s.filter && s.filter.values.length === 0 && <span className="note">Tick at least one value.</span>}
          </div>
        )}
        {found!.numbered.length > 0 && (
          <div className="editor">
            <span className="param">One row for each numbered set of</span>
            {found!.numbered.map((n) => (
              <label key={n.template} className="param" title={Object.values(n.columns).join(", ")}>
                <input type="checkbox" checked={ticked(table, n)} onChange={() => toggleNumbered(table, n)} />
                {n.template}
              </label>
            ))}
          </div>
        )}
      </div>
    );
  };
  const incomplete = names.filter((t) => picked[t].filter && picked[t].filter!.values.length === 0);

  return (
    <>
      <form className="card" onSubmit={submit}>
        <h2>1. Choose the source file</h2>
        <p>One file can fill several target tables. Every column of the file has to end up in at least one of them.</p>
        <div className="fields">
          <label className="field">
            Source file <small>CSV with column names in the first row, up to 5 MB</small>
            <input
              ref={fileInput} type="file" accept=".csv" required
              onChange={(e) => {
                const next = e.target.files?.[0] ?? null;
                request({ what: "Choosing another file", file: true, apply: () => { setFile(next); reset(); } });
              }}
            />
          </label>
          <label className="field">
            Source system <small>suggestions and approvals are kept per system</small>
            <input
              type="text" required value={system} maxLength={60} placeholder="e.g. CORE-BANK-A"
              onChange={(e) => {
                const next = e.target.value;
                if (found) request({ what: "Changing the source system", apply: () => { setSystem(next); reset(); } });
                else setSystem(next);
              }}
            />
          </label>
          <button className="primary" disabled={busy || !file || !system.trim() || pending !== null}>
            Find target tables
          </button>
        </div>
        {pending && (
          <div className="banner warn" role="alertdialog" aria-label="Unsaved changes" style={{ marginTop: 12, marginBottom: 0 }}>
            You have changes that you haven't saved or downloaded. {pending.what} will discard them.
            <div className="actions" style={{ marginTop: 8 }}>
              <button type="button" className="small danger" onClick={confirm}>
                Discard changes
              </button>
              <button type="button" className="small" onClick={keepEditing}>
                Keep editing
              </button>
            </div>
          </div>
        )}
      </form>

      {status.text && (
        <p className={`banner ${status.kind}`} role={status.kind === "error" ? "alert" : "status"}>
          {status.text}
        </p>
      )}

      {found && (
        <section className="card">
          <h2>2. Choose the target tables</h2>
          <p>
            Tick every table this file fills. Tables are suggested from the column names; a table that takes only some of the rows, or
            several rows from one, says so underneath.
          </p>
          <div className="wrap">
            <table>
              <thead>
                <tr>
                  <th scope="col">Target table</th>
                  <th scope="col">Why</th>
                  <th scope="col">Rows</th>
                </tr>
              </thead>
              <tbody>
                {found.tables
                  .filter((t) => t.suggested || t.table in picked)
                  .map((t) => (
                    <tr key={t.table}>
                      <td data-label="Target table" className="name">
                        <label className="check" style={{ paddingBottom: 0 }}>
                          <input type="checkbox" checked={t.table in picked} onChange={() => toggle(t.table)} /> {t.table}
                        </label>
                      </td>
                      <td data-label="Why" className="muted">
                        {t.suggested ? `Suggested: ${WHY[t.basis] ?? t.basis}` : "Chosen by you"}
                        {t.own.length > 0 && <> ({t.own.slice(0, 4).join(", ")}{t.own.length > 4 ? "…" : ""})</>}
                      </td>
                      <td data-label="Rows">{t.table in picked ? structureControls(t.table) : <span className="muted">not chosen</span>}</td>
                    </tr>
                  ))}
              </tbody>
            </table>
          </div>
          <details>
            <summary>Other tables ({found.tables.filter((t) => !t.suggested && !(t.table in picked)).length})</summary>
            <div className="chips" style={{ marginTop: 6 }}>
              {found.tables
                .filter((t) => !t.suggested && !(t.table in picked))
                .map((t) => (
                  <button type="button" key={t.table} title={`${t.matched} of its columns are named in the file`} onClick={() => toggle(t.table)}>
                    + {t.table} <span>{t.matched}</span>
                  </button>
                ))}
            </div>
          </details>
          <div className="actions">
            <button className="primary" onClick={suggest} disabled={busy || names.length === 0 || incomplete.length > 0 || pending !== null}>
              Suggest mappings for {plural(names.length, "table")}
            </button>
            {states && <span className="muted">Changing the tables or their rows works the suggestions out again.</span>}
          </div>
        </section>
      )}

      {states && file && (
        <section className="card">
          <h2>3. Review how each target column is filled</h2>
          <p>
            {all.length > 1
              ? "The overview shows every table at once; each table's own view is where a rule, its source column and its settings are changed."
              : `The picture shows which source columns fill which columns of ${all[0].table}; the table is where a rule, its source column and its settings are changed.`}
          </p>
          {loose.size > 0 && (
            <p className="banner warn" role="status">
              <strong>Not used yet:</strong> {[...loose].join(", ")}. Every source column has to be used by at least one table before you
              can save: fill a target from it, add it to a join, or add the table it belongs to.
            </p>
          )}
          {all.length > 1 && (
            <div className="pills tabs" role="tablist" aria-label="Target tables">
              <button type="button" role="tab" aria-selected={tab === "overview"} aria-pressed={tab === "overview"} onClick={() => setTab("overview")}>
                Overview
              </button>
              {all.map((s) => {
                const toCheck = s.rows.filter(needsCheck).length;
                const bad = requiredOf(s).length + (reportOf(s.table)?.conflicts ?? 0);
                return (
                  <button type="button" role="tab" key={s.table} aria-selected={tab === s.table} aria-pressed={tab === s.table} onClick={() => setTab(s.table)}>
                    {s.table} {bad > 0 ? <span className="tag bad">{bad} blocking</span> : toCheck > 0 ? <span className="tag">{toCheck} to check</span> : null}
                  </button>
                );
              })}
            </div>
          )}
          {all.length > 1 && tab === "overview" && (
            <>
              <div className="wrap">
                <table>
                  <thead>
                    <tr>
                      <th scope="col">Target table</th>
                      <th scope="col">Columns filled</th>
                      <th scope="col">To check</th>
                      <th scope="col">Required, not filled</th>
                      <th scope="col">Rows read</th>
                      <th scope="col">Rows written</th>
                    </tr>
                  </thead>
                  <tbody>
                    {all.map((s) => {
                      const r = reportOf(s.table);
                      return (
                        <tr key={s.table} className={requiredOf(s).length || r?.conflicts ? "flag" : undefined}>
                          <td data-label="Target table" className="name">
                            <button type="button" className="link" onClick={() => setTab(s.table)}>
                              {s.table}
                            </button>
                          </td>
                          <td data-label="Columns filled">
                            {s.rows.length} of {info(s.table).targets.length}
                          </td>
                          <td data-label="To check">{s.rows.filter(needsCheck).length}</td>
                          <td data-label="Required, not filled">{requiredOf(s).map((t) => t.slice(s.table.length + 1)).join(", ") || "—"}</td>
                          <td data-label="Rows read">{r?.rows ?? s.plan.rows}</td>
                          <td data-label="Rows written">
                            {r ? r.written : "…"}
                            {r && r.conflicts > 0 && <div className="note">{plural(r.conflicts, "key")} with rows that disagree</div>}
                            {r && r.blank_key > 0 && <div className="muted">{r.blank_key} left out: blank key</div>}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
              <MappingDiagram
                sources={found!.columns.map((c) => ({ name: c, used: used.has(c) }))}
                targets={overviewTargets}
                links={overviewLinks}
                onLink={link}
                onOpen={openTarget}
              />
              <p className="muted">Columns that are optional and not filled are left out of this picture; each table's own view has them.</p>
            </>
          )}
          {all.map((s) => (
            <div key={s.table} hidden={all.length > 1 && tab !== s.table}>
              <TableReview
                state={s} info={info(s.table)} rules={rules} file={file} system={system.trim()} update={update} report={reportOf(s.table)}
                loose={loose} several={all.length > 1} open={open && open.table === s.table ? open : null} busy={busy} run={run}
                onDownload={(kind) => (kind === "file" ? download([jobOf(s)]) : downloadSql([jobOf(s)]))}
              />
            </div>
          ))}

          <h2 className="step">4. Finish</h2>
          <p>
            {all.every((s) => (info(s.table).auto_approve ?? null) === null) ? (
              <>Automatic approval is off for {all.length > 1 ? "these tables" : all[0].table}: every mapping you save waits for an admin.</>
            ) : (
              <>
                On save, <strong>{autoCount}</strong> of the {filled} mappings are approved straight away: you left them as suggested, they
                are at or above the level set for their table, and both the column name and the values support them. The other{" "}
                <strong>{filled - autoCount - knownCount}</strong> wait for an admin
                {knownCount > 0 && <>; {knownCount} are already approved for this source system</>}. Auto-approved mappings can be reversed
                by an admin.
              </>
            )}{" "}
            Which tables the file feeds, and which rows feed each, is saved too and always waits for an admin.
          </p>
          <div className="actions">
            <button
              className="primary" onClick={save}
              disabled={busy || !writes || loose.size > 0 || required.length > 0 || conflicts.length > 0 || broken > 0 || filled === 0 || !report}
            >
              Save mappings
            </button>
            <button onClick={() => download(jobs)} disabled={busy || broken > 0 || filled === 0 || conflicts.length > 0}>
              {all.length > 1 ? "Download mapped files (zip)" : "Download mapped file"}
            </button>
          </div>
          <div className="actions" style={{ marginTop: 12 }}>
            <label className="param">
              SQL for the ETL team, reading from staging table{" "}
              <input type="text" size={22} maxLength={120} value={staging} placeholder={stagingTable} onChange={(e) => setStaging(e.target.value)} />
            </label>
            <button onClick={() => downloadSql(jobs)} disabled={busy || broken > 0 || filled === 0}>
              Download SQL
            </button>
          </div>
          <p className="muted">
            The SQL is one INSERT … SELECT per target table in generic ANSI SQL, with the same rules as the mapped file{all.length > 1 ? "s" : ""}.
            It is a specification to review and adapt to your database, not something this site runs; the staging table is expected to hold
            the file as loaded.
          </p>
          {!writes && <p className="muted">Saving is switched off on this site, so mappings can't be sent for review here. You can still download.</p>}
          {writes && loose.size > 0 && <p className="muted">Saving waits until every source column is used. The downloads leave unused columns out.</p>}
          {writes && required.length > 0 && <p className="muted">Saving waits until every required target column is filled. The downloads leave them out.</p>}
          {conflicts.length > 0 && (
            <p className="muted">
              Rows with the same key disagree in {conflicts.join(", ")}: neither a save nor a mapped file is possible until that is fixed.
            </p>
          )}
          {broken > 0 && <p className="muted">{plural(broken, "rule")} cannot run as set; fix or undo them first.</p>}
          {codesWaiting.length > 0 && (
            <p className="muted">Code values of {codesWaiting.join(", ")} are not translated in the downloads until you map them in the table's view.</p>
          )}
          {unmapped > 0 && (
            <p className="muted">
              {unmapped} source value{unmapped === 1 ? " has" : "s have"} no target code chosen and will be left unchanged in the downloads.
            </p>
          )}
          <details>
            <summary>The plan in words</summary>
            <ul>
              {all.flatMap((s) =>
                s.rows.map((r) => (
                  <li key={r.target}>
                    {all.length > 1 ? r.target : r.target.slice(s.table.length + 1)} ← {describe(r)}
                  </li>
                )),
              )}
            </ul>
          </details>
          {all.some((s) => (info(s.table).auto_approve ?? null) !== null) && (
            <p className="muted">
              Levels for automatic approval:{" "}
              {all.map((s) => `${s.table} ${info(s.table).auto_approve == null ? "off" : pct(info(s.table).auto_approve!)}`).join(", ")}.
            </p>
          )}
        </section>
      )}
    </>
  );
}
