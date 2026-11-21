import { ChevronDown, Download, FileSpreadsheet, Loader2, Save, Search, Table2, Upload, Wand2, X } from "lucide-react";
import { useEffect, useRef, useState, type FormEvent, type ReactNode } from "react";
import { createPortal } from "react-dom";
import {
  check, deleteDraft, DIALECTS, draftFile, exportFile, getDrafts, getPlan, keepDraft, getCopybooks, getSourceObjects, namesJob, openDraft, proposeNames, reconciliationFile, saveMappings, setMoreFiles,
  setReading, setSourceNames, setSourceObject, sqlFile, startDraft, suggestTables,
} from "./api";
import type { Copybooks, ProposedName } from "./api";
import ImportSpec from "./ImportSpec";
import type { DraftInfo } from "./api";
import type { Check, Group, Numbered, RuleCatalogue, Structure, Suggestion, TableJob, TargetTable } from "./api";
import MappingDiagram, { type DiagramLink } from "./MappingDiagram";
import {
  APPROVED, canonical, edited, editor, GENERATED, jobOf, needsCheck, ONE_SIDED, pct, toneOf, usedColumns, valuePairs, valuesEdited,
  type Row, type TableState, type Update,
} from "./planState";
import { describe, keyOf, SHORT } from "./ruleText";
import TableReview, { GENERATED_TAG } from "./TableReview";
import { Alert, Badge, Button, cn, Help } from "./ui";

type Status = { kind: "" | "ok" | "error"; text: string };
// A change the reviewer asked for while they had unsaved edits, held until they confirm or cancel.
type Pending = { what: string; apply: () => void; file?: boolean };
type Props = { tables: TargetTable[]; rules: RuleCatalogue | null; writes: boolean; rail: HTMLElement | null };

const WHY: Record<string, string> = { "column names": "by column names", "record type": "by record type", "approved earlier": "approved" };
const chip = "inline-flex h-6 items-center gap-1 rounded-full border border-edge px-2 text-caption transition-colors hover:border-accent-500";
const plural = (n: number, noun: string) => `${n} ${noun}${n === 1 ? "" : "s"}`;
const FIXED_WIDTH = /\.(dat|bin|ebc|vsam)$/i; // a mainframe file, read with a copybook
// a CSV that is not UTF-8 is decoded here and sent on as UTF-8: the server reads UTF-8 only (a Windows-1251 core, 2026-11-21)
const ENCODINGS: [string, string][] = [["utf-8", "UTF-8"], ["windows-1251", "Windows-1251 (Cyrillic)"], ["windows-1252", "Windows-1252 (Western European)"],
  ["windows-1250", "Windows-1250 (Central European)"], ["windows-1256", "Windows-1256 (Arabic)"], ["gbk", "GBK (Chinese)"], ["shift_jis", "Shift_JIS (Japanese)"]];
const MAX_UPLOAD_MB = 4; // the Vercel proxy takes a request body of about 4.5 MB; the API itself takes 5 MB a file

/** The repeating group made of the ticked numbered columns: one member per number they all have. */
function groupOf(chosen: Numbered[]): Group | null {
  if (!chosen.length) return null;
  const numbers = Object.keys(chosen[0].columns).filter((n) => chosen.every((t) => n in t.columns));
  return numbers.length >= 2 ? { members: numbers.map((n) => chosen.map((t) => t.columns[n])) } : null;
}

const Empty = ({ icon, title, children }: { icon: ReactNode; title: string; children: ReactNode }) => (
  <div className="card-base mx-auto mt-10 flex max-w-lg flex-col items-center px-8 py-12 text-center">
    <span className="mb-4 flex h-12 w-12 items-center justify-center rounded-lg bg-surface-muted text-neutral-500 dark:text-neutral-300">{icon}</span>
    <h2 className="section-title">{title}</h2>
    <p className="caption mt-1.5 max-w-sm text-body-sm">{children}</p>
  </div>
);

export default function Predict({ tables, rules, writes, rail }: Props) {
  const [file, setFile] = useState<File | null>(null);
  const [more, setMore] = useState<File[]>([]); // the files after the first: looked up from a table's main file
  const [system, setSystem] = useState("");
  const [found, setFound] = useState<Suggestion | null>(null); // what the file seems to feed
  const [picked, setPicked] = useState<Record<string, Structure>>({}); // the tables ticked, each with its rows
  const [states, setStates] = useState<TableState[] | null>(null); // the plans being reviewed
  const [skipped, setSkipped] = useState<string[]>([]); // source columns left out on purpose ("not migrated")
  const [report, setReport] = useState<Check | null>(null); // null = being worked out, or a rule cannot run
  const [tab, setTab] = useState("overview"); // "overview" or a table
  const [open, setOpen] = useState<{ table: string; target: string } | null>(null);
  const [staging, setStaging] = useState(""); // the staging table the SQL reads from; blank = stg_<file>
  const [dialect, setDialect] = useState("ansi"); // the database the SQL is written for
  const [status, setStatus] = useState<Status>({ kind: "", text: "" });
  const [busy, setBusy] = useState(false);
  const [kept, setKept] = useState(""); // the choices as last saved or downloaded
  const [pending, setPending] = useState<Pending | null>(null);
  const [draft, setDraft] = useState<number | null>(null); // the draft on the server this work is kept in
  const [drafts, setDrafts] = useState<DraftInfo[]>([]);    // those of the source system typed
  // each column's name in words: as proposed, as the reviewer has it now, and as last used to find the tables
  const [proposed, setProposed] = useState<ProposedName[] | null>(null);
  const [named, setNamed] = useState<Record<string, string>>({});
  const [inUse, setInUse] = useState<Record<string, string>>({});
  const [naming, setNaming] = useState(""); // the model's job while it reads the columns; "" = not reading
  const [waiting, setWaiting] = useState(false); // the tables are found once the model's names are in
  const [left, setLeft] = useState<number | null>(null); // about how many seconds the model still needs
  const [objects, setObjects] = useState<{ object: string; name: string }[]>([]); // the source dictionaries there are
  const [chosenObject, setChosenObject] = useState(""); // the one the uploader picked before Find; "" = recognised from the columns
  const [hint, setHint] = useState(""); // what Find needs first, said beside it
  const [encoding, setEncoding] = useState("utf-8");
  const [notUtf8, setNotUtf8] = useState(false);
  const originals = useRef<File[]>([]); // the files as chosen, before decoding
  const systemInput = useRef<HTMLInputElement>(null);
  useEffect(() => void getSourceObjects().then(setObjects).catch(() => setObjects([])), []);
  // a fixed-width file: read with the copybook of the source object chosen for it, in a code page chosen for it
  const fixedWidth = !!file && FIXED_WIDTH.test(file.name);
  const [books, setBooks] = useState<Copybooks | null>(null);
  const [bookObject, setBookObject] = useState("");
  const [page, setPage] = useState("cp037");
  const [recordFormat, setRecordFormat] = useState("detect");
  const [floats, setFloats] = useState("ibm");
  useEffect(() => {
    setReading(fixedWidth ? `${page},${recordFormat},${floats}` : "");
    if (fixedWidth) setSourceObject(bookObject);
    if (fixedWidth && !books) void getCopybooks().then(setBooks).catch(() => setBooks({ objects: [], code_pages: {}, record_formats: {}, floats: {} }));
  }, [fixedWidth, page, recordFormat, floats, bookObject]);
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
  // With several files a table reads its main file joined to the others, and names a column by where it stands:
  // cust_no where its file gives the rows, crm_customer.cust_no where it is looked up. One name for it here.
  // (Only when tables take their rows from different files: with one main file its columns keep their own names.)
  const mains = new Set(all.map((s) => s.plan.join?.main));
  const one = (s: TableState, c: string) =>
    !found?.files || mains.size < 2 || found.files.some((f) => c.startsWith(f.object + ".")) ? c : `${s.plan.join?.main ?? ""}.${c}`;
  const used = new Set(all.flatMap((s) => [...usedColumns(s)].map((c) => one(s, c))));
  const columns = found?.files ? [...new Set(all.flatMap((s) => s.plan.sources.map((x) => one(s, x.name))))] : found?.columns ?? [];
  const loose = new Set(columns.filter((c) => !used.has(c) && !skipped.includes(c))); // neither used nor left out
  const requiredOf = (s: TableState) => info(s.table).mandatory.filter((t) => !s.rows.some((r) => r.target === t));
  const required = all.flatMap(requiredOf);
  const conflicts = (report?.tables ?? []).filter((t) => t.conflicts > 0).map((t) => t.table);
  const reportOf = (table: string) => report?.tables.find((t) => t.table === table);
  const blanksOf = (table: string) => Object.keys(reportOf(table)?.blank_mandatory ?? {}).length;
  const blanks = all.filter((s) => blanksOf(s.table) > 0).map((s) => s.table);
  const unfitOf = (table: string) => Object.keys(reportOf(table)?.type_misfits ?? {}).length;
  const unfit = all.filter((s) => unfitOf(s.table) > 0).map((s) => s.table);
  // a blank the source's dictionary reports is said once: not here when a table already reports it for the target that column fills
  const reported = new Set(all.flatMap((s) => s.rows.filter((r) => r.target in (reportOf(s.table)?.blank_mandatory ?? {})).flatMap((r) => r.sources)));
  const sourceBlank = Object.entries(report?.source_blank ?? {}).filter(([c]) => !reported.has(c));
  const routes = new Set(all.flatMap((s) => (s.structure.filter ? [s.structure.filter.column] : []))); // columns that decide which rows feed a table
  const blocking = (s: TableState) => requiredOf(s).length + (reportOf(s.table)?.conflicts ?? 0) + blanksOf(s.table) + unfitOf(s.table);

  const choiceKey = JSON.stringify([skipped, all.map((s) => [s.table, s.structure, s.rows.map(keyOf).sort(), valuePairs(s), s.notes ?? {}])]);
  const skipEdited = !!found && JSON.stringify([...skipped].sort()) !== JSON.stringify([...found.not_migrated].sort());
  const noted = (s: TableState) => Object.values(s.notes ?? {}).some(Boolean);
  const dirty = !!states && (skipEdited || all.some((s) => s.rows.some(edited) || valuesEdited(s) || noted(s))) && choiceKey !== kept; // edits neither saved nor downloaded

  useEffect(() => {
    if (!dirty) return;
    const warn = (e: BeforeUnloadEvent) => e.preventDefault(); // browser's own "leave site?" prompt
    window.addEventListener("beforeunload", warn);
    return () => window.removeEventListener("beforeunload", warn);
  }, [dirty]);

  // After every change, ask the server what the tables now produce: rows written, keys that disagree.
  const jobsKey = JSON.stringify(jobs.map(({ notes: _, ...j }) => j)); // a note changes nothing the tables produce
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

  // ---- drafts: the work is kept on the server as it goes, and can be gone on with after a reload or elsewhere ----
  const snapshot = states ? JSON.stringify({ found, picked, states, skipped, tab, staging, dialect, names: inUse }) : "";
  useEffect(() => {
    if (!writes || !file || !snapshot) return;
    const timer = setTimeout(() => {
      (draft === null ? startDraft(file, system.trim(), snapshot).then((d) => setDraft(d.id)) : keepDraft(draft, snapshot).then(() => undefined))
        .catch(() => setDraft(null)); // deleted by someone, or too large: the next change starts another
    }, 1500);
    return () => clearTimeout(timer);
  }, [snapshot, draft === null]);
  useEffect(() => {
    setDrafts([]);
    if (!system.trim() || states) return;
    const timer = setTimeout(() => void getDrafts(system.trim()).then(setDrafts).catch(() => setDrafts([])), 400);
    return () => clearTimeout(timer);
  }, [system, !!states]);
  const resume = (d: DraftInfo) =>
    run(async () => {
      const got = await openDraft(d.id);
      const files = await Promise.all(got.files.map((name, n) => draftFile(d.id, n, name)));
      const kept = JSON.parse(got.state) as { found: Suggestion; picked: Record<string, Structure>; states: TableState[]; skipped: string[]; tab: string; staging: string; dialect?: string; names?: Record<string, string> };
      setMoreFiles(files.slice(1));
      setSourceObject(kept.found.source_object);
      setSourceNames(kept.names ?? {});
      setInUse(kept.names ?? {});
      setNamed(kept.names ?? {});
      setProposed(null);
      setFile(files[0]);
      setMore(files.slice(1));
      setSystem(got.source_system);
      setFound(kept.found);
      setPicked(kept.picked);
      setStates(kept.states);
      setSkipped(kept.skipped);
      setTab(kept.tab);
      setStaging(kept.staging);
      setDialect(kept.dialect ?? "ansi");
      setDraft(d.id);
      return `Going on with the draft of ${got.files.join(" + ")}, as it was left.`;
    });
  const discard = (id: number) =>
    run(async () => {
      await deleteDraft(id);
      setDrafts((all) => all.filter((d) => d.id !== id));
      if (draft === id) setDraft(null);
      return "The draft is deleted.";
    });

  // ---- the file ----
  const reset = () => {
    setSourceNames({});
    setInUse({});
    setProposed(null);
    setNaming("");
    setWaiting(false);
    setDraft(null);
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
    // the file picker already holds the new file; put the one being edited back
    if (pending?.file && fileInput.current && file) {
      const dt = new DataTransfer();
      for (const f of [file, ...more]) dt.items.add(f);
      fileInput.current.files = dt.files;
    }
    setPending(null);
  };
  const takeFiles = async (files: File[], enc: string) => {
    const csvs = files.filter((f) => !FIXED_WIDTH.test(f.name));
    const bad = enc === "utf-8" && (await Promise.all(csvs.map(async (f) => {
      try { new TextDecoder("utf-8", { fatal: true }).decode(await f.arrayBuffer()); return false; } catch { return true; }
    }))).some(Boolean);
    const sent = enc === "utf-8" ? files : await Promise.all(files.map(async (f) =>
      FIXED_WIDTH.test(f.name) ? f : new File([new TextDecoder(enc).decode(await f.arrayBuffer())], f.name, { type: "text/csv" })));
    setNotUtf8(bad);
    if (bad) setHint("The file is not UTF-8: choose its encoding below (a Cyrillic legacy file is usually Windows-1251).");
    setFile(sent[0] ?? null); setMore(sent.slice(1)); setMoreFiles(sent.slice(1));
  };
  const find = (f: File) =>
    run(async () => {
      const got = await suggestTables(f, system.trim());
      setSourceObject(got.source_object); // what the server took the file for, unless the uploader said otherwise
      setFound(got);
      setSkipped(got.not_migrated);
      setPicked(Object.fromEntries(got.tables.filter((t) => t.suggested).map((t) => [t.table, { filter: t.filter, group: t.group, main: t.main }])));
      setStates(null);
      const n = got.tables.filter((t) => t.suggested).length;
      const unwrapped = got.unwrapped ? "Every line of the file was one quoted value, as Excel saves a pasted file: read from inside the quotes. " : "";
      return unwrapped + (n ? `${plural(n, "target table")} suggested. Confirm them, then suggest mappings.` : "No table could be told from the column names. Add the tables this file fills.");
    });
  const submit = (e: FormEvent) => {
    e.preventDefault();
    // a greyed-out button said nothing of why (a newcomer's test, 2026-10-23): it says what is missing, beside it
    if (!file) { setHint("Choose a source file first: a CSV, several CSVs to join, or a mainframe file (.dat)."); fileInput.current?.focus(); return; }
    if (!system.trim()) { setHint("Name the source system the file comes from: suggestions and approvals are kept per system."); systemInput.current?.focus(); return; }
    if (fixedWidth && !bookObject) { setHint("Choose the copybook to read the mainframe file with."); return; }
    if (notUtf8) { setHint("The file is not UTF-8: choose its encoding below (a Cyrillic legacy file is usually Windows-1251)."); return; }
    const size = [file, ...more].reduce((n, f) => n + f.size, 0);
    if (size > MAX_UPLOAD_MB * 2 ** 20) {
      // the proxy refuses a bigger request with a bare "Bad gateway" (a 73 MB file, 2026-11-21): said here instead
      setHint(`The ${more.length ? "files come" : "file comes"} to ${(size / 2 ** 20).toFixed(1)} MB; up to ${MAX_UPLOAD_MB} MB can be sent. Upload a sample: the column names and a few thousand rows are enough to map from.`);
      fileInput.current?.focus(); return;
    }
    setHint("");
    request({ what: "Looking for the target tables again", apply: () => void start(file) });
  };

  // ---- each column's name in words: proposed, checked by the reviewer, then used like a column name ----
  // The names come first and the tables are found with them: found by headers alone, BP_ADDRESS was missed and its
  // columns went unused (CUSTMAST, 2026-10-23). The model takes minutes; the reviewer can go on without its names.
  const start = async (f: File) => {
    if (more.length) return void find(f); // several files: each has a dictionary, which names its columns
    let got;
    try {
      setStatus({ kind: "", text: "Reading the column names…" });
      got = await proposeNames(f, system.trim());
    } catch (e) {
      setStatus({ kind: "error", text: `Column names: ${(e as Error).message}` });
      return void find(f);
    }
    const now = { ...Object.fromEntries(got.columns.map((c) => [c.column, c.name])), ...inUse }; // what the reviewer used stays
    setProposed(got.columns);
    setNamed(now);
    setFound(null);
    if (got.job && got.columns.some((c) => !now[c.column]?.trim())) { // a name still to come: wait for it
      setStatus({ kind: "", text: "" });
      setLeft(got.estimate);
      setWaiting(true);
      setNaming(got.job);
    } else applyNames(now, f);
  };
  const applyNames = (all: Record<string, string>, f: File) => {
    const next = Object.fromEntries(Object.entries(all).filter(([, n]) => n.trim()));
    setSourceNames(next);
    setInUse(next);
    void find(f);
  };
  const goWithout = () => {
    setWaiting(false);
    if (file) void find(file); // the names still come, to use later
  };
  useEffect(() => {
    if (waiting && !naming && file) {
      setWaiting(false);
      applyNames(named, file);
    }
  }, [waiting, naming]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => {
    if (!naming) return;
    let stop = false;
    const ask = async () => {
      try {
        const got = await namesJob(naming);
        if (stop) return;
        // the model's names fill only what the reviewer has not written
        setProposed((all) => all && all.map((c) => (!c.by && got.names[c.column] ? { ...c, name: got.names[c.column], by: "model" } : c)));
        setNamed((now) => ({ ...now, ...Object.fromEntries(Object.entries(got.names).filter(([c, n]) => n && !now[c])) }));
        setLeft(got.left);
        if (got.done) {
          setNaming("");
          if (got.message) setStatus({ kind: "error", text: `Column names: ${got.message}` });
        } else timer = setTimeout(ask, 3000);
      } catch {
        setNaming("");
      }
    };
    let timer = setTimeout(ask, 3000);
    return () => {
      stop = true;
      clearTimeout(timer);
    };
  }, [naming]);
  const nameKey = (names: Record<string, string>) => JSON.stringify(Object.entries(names).filter(([, n]) => n.trim()).sort());
  const namesChanged = nameKey(named) !== nameKey(inUse);
  const useNames = () =>
    request({
      what: "Finding the tables again with these names",
      apply: () => {
        const next = Object.fromEntries(Object.entries(named).filter(([, n]) => n.trim()));
        setSourceNames(next);
        setInUse(next);
        if (file) void find(file);
      },
    });
  const minutes = (s: number | null) => (s === null ? "a few minutes, the first time" : s < 60 ? "under a minute left" : `about ${Math.ceil(s / 60)} minutes left`);
  const downloadNames = () => {
    const cell = (v: string) => (/[",\n]/.test(v) ? `"${v.replace(/"/g, '""')}"` : v);
    const csv = ["column,name", ...(proposed ?? []).map((c) => `${cell(c.column)},${cell(named[c.column] ?? "")}`)].join("\n");
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
    a.download = `${file?.name.replace(/\.csv$/i, "") ?? "source"}_dictionary.csv`;
    a.click();
    URL.revokeObjectURL(a.href);
  };

  // ---- the tables, and which rows feed each ----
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
    choose(gone ? rest : { ...picked, [table]: { filter: suggestion.filter, group: suggestion.group, main: suggestion.main } });
  };
  const ticked = (table: string, n: Numbered) => (picked[table].group?.members ?? []).some((m) => m.includes(Object.values(n.columns)[0]));
  // numbered columns as sets, by the template's first word (adr # typ, adr # ln1: one set); a lone "# x" is a set of its own
  const sets = (() => {
    const by = new Map<string, Numbered[]>();
    for (const n of found?.numbered ?? []) {
      const lead = n.template.split(" ")[0];
      const key = lead === "#" ? n.template : lead;
      by.set(key, [...(by.get(key) ?? []), n]);
    }
    return [...by.entries()];
  })();
  // a set's name: the word most of its columns' names in words share (Address, Identification); else its spelling
  const GENERIC = new Set(["code", "number", "date", "type", "name", "line", "the", "and", "for"]);
  const setName = (key: string, tpls: Numbered[]) => {
    const counts = new Map<string, number>();
    for (const t of tpls)
      for (const w of new Set((named[Object.values(t.columns)[0]] ?? "").toLowerCase().split(/[^a-z]+/).filter((w) => w.length > 2 && !GENERIC.has(w))))
        counts.set(w, (counts.get(w) ?? 0) + 1);
    const [word, n] = [...counts.entries()].sort((a, b) => b[1] - a[1])[0] ?? ["", 0];
    return n >= Math.max(2, tpls.length / 3) ? word[0].toUpperCase() + word.slice(1) : key.replace(/ ?# ?/g, "").toUpperCase() || key;
  };
  const toggleSet = (table: string, tpls: Numbered[]) => setStructure(table, { group: tpls.every((t) => ticked(table, t)) ? null : groupOf(tpls) });
  // the columns likely to say which rows feed a table: a record type (CUST-TYP, REC-TYPE), or one a table was suggested with
  const likelyRoute = (c: string) => /(^|[^A-Z])(TYP|TYPE|KIND|REC|RECORD|CAT|CATEGORY|CLASS)([^A-Z]|$)/i.test(c) || (found?.tables ?? []).some((t) => t.filter?.column === c);
  const toggleNumbered = (table: string, n: Numbered) => {
    const now = found!.numbered.filter((t) => (t === n ? !ticked(table, t) : ticked(table, t)));
    setStructure(table, { group: groupOf(now) });
  };
  const incomplete = names.filter((t) => picked[t].filter && picked[t].filter!.values.length === 0);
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
      const name = (s: TableState, c: string) => (!found!.files || found!.files.some((f) => c.startsWith(f.object + ".")) ? c : `${s.plan.join?.main ?? ""}.${c}`);
      const read = found!.files ? new Set(next.flatMap((s) => s.plan.sources.map((x) => name(s, x.name)))) : new Set(found!.columns);
      const taken = new Set(next.flatMap((s) => [...usedColumns(s)].map((c) => name(s, c))));
      const left = [...read].filter((c) => !(found!.files ? taken : placed).has(c)).length;
      return `${plural(n, "target column")} filled in ${plural(next.length, "table")}.${left ? ` ${plural(left, "source column")} to place by hand.` : ""}`;
    });

  // ---- columns left out on purpose ----
  // Leaving a column out empties the targets it alone filled, and takes it out of a join.
  const leaveOut = (column: string) => {
    for (const s of all)
      for (const r of s.rows.filter((x) => x.sources.includes(canonical(s.structure, column)))) {
        const ed = editor(file!, s, update, arity);
        if (r.sources.length === 1) ed.clear(r.target);
        else ed.edit(r, { sources: r.sources.filter((c) => c !== canonical(s.structure, column)) });
      }
    setSkipped((now) => [...now, column]);
  };

  // ---- the overview across all tables ----
  const overviewTargets = all.flatMap((s) => {
    const t = info(s.table);
    const mandatory = new Set(t.mandatory);
    const by = new Map(s.rows.map((r) => [r.target, r]));
    // every filled column, and the required ones still empty; optional empty columns are in the table's own view
    return t.targets
      .filter((id) => by.has(id) || mandatory.has(id))
      .map((id) => ({
        id, label: id, filled: by.has(id), coded: !!t.coded[id], mandatory: mandatory.has(id), generated: GENERATED_TAG[by.get(id)?.rule ?? ""],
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

  // ---- save and downloads ----
  const willAutoApprove = (s: TableState, r: Row) => {
    const threshold = info(s.table).auto_approve;
    return !edited(r) && ![APPROVED, GENERATED, ...ONE_SIDED].includes(r.basis) && threshold !== null && r.confidence >= threshold;
  };
  const autoCount = all.reduce((n, s) => n + s.rows.filter((r) => willAutoApprove(s, r)).length, 0);
  const knownCount = all.reduce((n, s) => n + s.rows.filter((r) => !edited(r) && r.basis === APPROVED).length, 0);
  const unmapped = all.reduce((n, s) => n + (s.codes ?? []).reduce((m, c) => m + c.values.filter((v) => !v.chosen).length, 0), 0);
  const codesWaiting = all.filter((s) => s.codes === null && s.rows.some((r) => info(s.table).coded[r.target])).map((s) => s.table);
  const base = file ? file.name.replace(/\.csv$/i, "") : "";
  const stagingTable = staging.trim() || `stg_${base.replace(/[^A-Za-z0-9_]+/g, "_") || "file"}`;

  const save = () =>
    run(async () => {
      const total = { added: 0, auto_approved: 0, pending: 0, values_added: 0, structure_added: 0, not_migrated_added: 0 };
      for (const [i, s] of all.entries()) {
        setStatus({ kind: "", text: `Saving ${s.table} (${i + 1} of ${all.length})…` });
        const r = await saveMappings(file!, jobs, s.table, system.trim(), skipped);
        for (const k of Object.keys(total) as (keyof typeof total)[]) total[k] += r[k];
      }
      setKept(choiceKey);
      const parts = [`${total.auto_approved} approved straight away`, `${total.pending} waiting for an admin`];
      if (total.values_added) parts.push(`${plural(total.values_added, "code value")} waiting`);
      if (total.structure_added) parts.push(`${plural(total.structure_added, "table choice")} waiting`);
      if (total.not_migrated_added) parts.push(`${plural(total.not_migrated_added, "column")} left out, waiting`);
      const earlier = filled - total.added;
      const unticked = all.reduce((n, s) => n + s.rows.filter((r) => !r.checked).length, 0);
      return `Saved: ${parts.join(", ")}.${earlier ? ` ${earlier} were already saved.` : ""}${unticked ? ` ${plural(unticked, "rule")} saved without a tick.` : ""}`;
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
      return `Downloaded ${name}.`;
    });
  const downloadSql = (which: TableJob[]) =>
    run(async () => {
      const name = `${which.length > 1 ? "mapping" : which[0].table}_from_${base}.sql`;
      hand(await sqlFile(file!, which, system.trim(), stagingTable, dialect), name);
      return `Downloaded ${name}, reading from ${stagingTable}. It has not been run against your database.`;
    });
  const downloadReconciliation = () =>
    run(async () => {
      const name = `reconciliation_${base}.xlsx`;
      const blob = await reconciliationFile(file!, jobs, system.trim());
      const a = document.createElement("a"); // not a download of the choices: it does not count as keeping them
      a.href = URL.createObjectURL(blob);
      a.download = name;
      a.click();
      URL.revokeObjectURL(a.href);
      return `Downloaded ${name}: the rows read, written and left out, per table and column.`;
    });

  // ---- the side rail: the file, and the tables it feeds ----
  const field = "flex items-center gap-1.5 text-caption text-neutral-600 dark:text-neutral-300";
  const structureControls = (table: string) => {
    const s = picked[table];
    const routes = Object.keys(found!.filter_values);
    if (!routes.length && !sets.length) return null;
    return (
      <div className="mt-2 space-y-2 border-t border-edge-subtle pt-2">
        {routes.length > 0 && (
          <>
            <select
              className="control-sm w-full" aria-label={`Rows that feed ${table}`} value={s.filter?.column ?? ""}
              onChange={(e) => setStructure(table, { filter: e.target.value ? { column: e.target.value, values: [] } : null })}
            >
              <option value="">Every row</option>
              {routes.filter((c) => likelyRoute(c) || c === s.filter?.column).map((c) => (
                <option key={c} value={c}>
                  Rows where {c} is…
                </option>
              ))}
              {routes.some((c) => !likelyRoute(c) && c !== s.filter?.column) && (
                <optgroup label="More columns">
                  {routes.filter((c) => !likelyRoute(c) && c !== s.filter?.column).map((c) => (
                    <option key={c} value={c}>
                      Rows where {c} is…
                    </option>
                  ))}
                </optgroup>
              )}
            </select>
            {s.filter && (
              <div className="flex flex-wrap gap-x-3 gap-y-1">
                {found!.filter_values[s.filter.column].map((v) => (
                  <label key={v} className={field}>
                    <input
                      type="checkbox" checked={s.filter!.values.includes(v)}
                      onChange={(e) =>
                        setStructure(table, {
                          filter: { column: s.filter!.column, values: e.target.checked ? [...s.filter!.values, v] : s.filter!.values.filter((x) => x !== v) },
                        })
                      }
                    />
                    <span className="font-mono">{v}</span>
                  </label>
                ))}
                {s.filter.values.length === 0 && <span className="text-caption text-warning-700 dark:text-warning-300">Tick at least one value.</span>}
              </div>
            )}
          </>
        )}
        {sets.length > 0 && (
          <div className="space-y-1.5">
            <div className="caption">One row per numbered set</div>
            {sets.map(([key, tpls]) => {
              const all = tpls.every((t) => ticked(table, t));
              const some = tpls.some((t) => ticked(table, t));
              const first = Object.values(tpls[0].columns);
              return (
                <div key={key}>
                  <label className={field} title={tpls.flatMap((t) => Object.values(t.columns)).join(", ")}>
                    <input type="checkbox" checked={all} ref={(el) => { if (el) el.indeterminate = some && !all; }} onChange={() => toggleSet(table, tpls)} />
                    <span>
                      <span className="font-medium">{setName(key, tpls)} set</span>{" "}
                      <span className="text-neutral-500">({tpls.length} columns × {first.length}: {first.join(", ")}…)</span>
                    </span>
                  </label>
                  {tpls.length > 1 && (
                    <details className="ml-5">
                      <summary className="cursor-pointer text-caption text-neutral-500">columns</summary>
                      <div className="mt-1 flex flex-wrap gap-x-3 gap-y-1">
                        {tpls.map((n) => (
                          <label key={n.template} className={field} title={Object.values(n.columns).join(", ")}>
                            <input type="checkbox" checked={ticked(table, n)} onChange={() => toggleNumbered(table, n)} />
                            <span className="font-mono">{Object.values(n.columns)[0]}</span>
                          </label>
                        ))}
                      </div>
                    </details>
                  )}
                </div>
              );
            })}
          </div>
        )}
      </div>
    );
  };

  const railContent = (
    <div className="space-y-6 p-4">
      <form onSubmit={submit} className="space-y-2.5">
        <div className="flex items-center gap-1.5">
          <span className="label">Source</span>
          <Help label="About the source file">
            A CSV with column names in its first row, up to {MAX_UPLOAD_MB} MB in all; or several CSVs, joined along the links their dictionaries declare; or a
            mainframe file (.dat) read with its source object's copybook. Suggestions and approvals are kept per source system, so name
            the system the file comes from.
          </Help>
        </div>
        <label className={cn("control flex h-auto min-h-[2.75rem] cursor-pointer items-center gap-2.5 py-2", !file && "border-dashed")}>
          <FileSpreadsheet className="h-4 w-4 shrink-0 text-neutral-400" aria-hidden />
          <span className={cn("min-w-0 flex-1 truncate", !file && "text-neutral-500 dark:text-neutral-400")}>
            {file ? file.name + (more.length ? ` + ${more.length} more` : "") : "Choose one CSV file, or several to join"}
          </span>
          {found && !found.files && <span className="caption shrink-0 tabular-nums">{plural(found.rows, "row")} × {plural(found.columns.length, "column")}</span>}
          <input
            ref={fileInput} type="file" accept=".csv,.dat,.bin" multiple className="sr-only" aria-label="Source file"
            onChange={(e) => {
              const chosen = [...(e.target.files ?? [])];
              request({ what: "Choosing another file", file: true, apply: () => { originals.current = chosen; setSourceObject(""); setChosenObject(""); setHint(""); reset(); void takeFiles(chosen, encoding); } });
            }}
          />
        </label>
        {file && !fixedWidth && (
          <label className="flex items-center gap-2 caption">
            <span className="shrink-0">Encoding</span>
            <select
              className="control h-8 min-w-0 flex-1 py-0" value={encoding} aria-label="Encoding of the file"
              onChange={(e) => {
                const next = e.target.value;
                request({ what: "Changing the encoding", apply: () => { setEncoding(next); setHint(""); reset(); void takeFiles(originals.current.length ? originals.current : [file, ...more], next); } });
              }}
            >
              {ENCODINGS.map(([v, label]) => <option key={v} value={v}>{label}</option>)}
            </select>
          </label>
        )}
        <input
          ref={systemInput} type="text" className="control w-full" value={system} maxLength={60} placeholder="Source system, e.g. CORE-BANK-A" aria-label="Source system"
          onChange={(e) => {
            const next = e.target.value;
            setHint("");
            if (found) request({ what: "Changing the source system", apply: () => { setSystem(next); reset(); } });
            else setSystem(next);
          }}
        />
        {!states && drafts.length > 0 && (
          <ul className="m-0 list-none space-y-1 p-0 caption" aria-label="Drafts of this source system">
            {drafts.map((d) => (
              <li key={d.id} className="flex items-center gap-1.5">
                <span className="min-w-0 flex-1 truncate" title={`${d.files.join(" + ")}, last changed ${d.updated_at}`}>
                  Draft: {d.files.join(" + ")} · {d.updated_at.slice(0, 16)}
                </span>
                <button type="button" className="font-medium text-accent-700 hover:underline dark:text-accent-300" disabled={busy} onClick={() => resume(d)}>
                  Open
                </button>
                <button type="button" className="text-neutral-500 hover:text-error-700" aria-label={`Delete the draft of ${d.files.join(" + ")}`} disabled={busy}
                        onClick={() => { if (window.confirm(`Delete the draft of ${d.files.join(" + ")}? It cannot be brought back.`)) void discard(d.id); }}>
                  <X className="h-3.5 w-3.5" aria-hidden />
                </button>
              </li>
            ))}
          </ul>
        )}
        {states && draft !== null && <p className="caption m-0">Kept as a draft as you work.</p>}
        {found?.files && (
          <ul className="m-0 list-none space-y-0.5 p-0 caption" aria-label="The files of this upload">
            {found.files.map((f, i) => (
              <li key={f.object} className="flex gap-1.5">
                <span className="min-w-0 flex-1 truncate" title={[file, ...more][i]?.name}>{[file, ...more][i]?.name}</span>
                <span className="shrink-0">{f.name || f.object} · {f.rows} rows</span>
              </li>
            ))}
            {(found.links ?? []).map((l) => (
              <li key={l.from + l.to} className="font-mono text-[0.75rem]">{l.columns.map((c, i) => `${l.from}.${c} = ${l.to}.${l.to_columns[i]}`).join(" and ")}</li>
            ))}
          </ul>
        )}
        {file && !more.length && !fixedWidth && objects.length > 0 && ( // a mainframe file's object is its copybook's, chosen below
          <select
            className="control w-full" aria-label="Source object" title="The source object this file is: its dictionary gives logical names, the key and the mandatory columns"
            value={found ? found.source_object : chosenObject} disabled={busy}
            onChange={(e) => {
              const next = e.target.value;
              if (!found) { setChosenObject(next); setSourceObject(next); return; }
              request({ what: "Changing the source object", apply: () => { setChosenObject(next); setSourceObject(next); if (file) void start(file); } });
            }}
          >
            <option value="">{found ? "No source dictionary" : "Source dictionary: recognised from the columns"}</option>
            {objects.map((o) => (
              <option key={o.object} value={o.object}>
                {o.name || o.object}
              </option>
            ))}
          </select>
        )}
        {fixedWidth && (
          <div className="space-y-1.5">
            <select className="control w-full" aria-label="Copybook of the mainframe file" value={bookObject} disabled={busy}
                    onChange={(e) => request({ what: "Changing the copybook", apply: () => { setBookObject(e.target.value); reset(); } })}>
              <option value="">Read with the copybook of…</option>
              {(books?.objects ?? []).map((o) => <option key={o.object} value={o.object}>{o.name || o.object}</option>)}
            </select>
            <select className="control w-full" aria-label="Code page of the mainframe file" value={page} disabled={busy}
                    onChange={(e) => request({ what: "Changing the code page", apply: () => { setPage(e.target.value); reset(); } })}>
              {Object.entries(books?.code_pages ?? { cp037: "EBCDIC, US and Canada" }).map(([k, label]) => <option key={k} value={k}>{k}: {label}</option>)}
            </select>
            <select className="control w-full" aria-label="Record format of the mainframe file" value={recordFormat} disabled={busy}
                    onChange={(e) => request({ what: "Changing the record format", apply: () => { setRecordFormat(e.target.value); reset(); } })}>
              {Object.entries(books?.record_formats ?? { detect: "Detect" }).map(([k, label]) => <option key={k} value={k}>{label}</option>)}
            </select>
            <select className="control w-full" aria-label="Floating-point fields of the mainframe file" value={floats} disabled={busy}
                    onChange={(e) => request({ what: "Changing how floats are read", apply: () => { setFloats(e.target.value); reset(); } })}>
              {Object.entries(books?.floats ?? { ibm: "IBM hexadecimal (z/OS)" }).map(([k, label]) => <option key={k} value={k}>Floats: {label}</option>)}
            </select>
            {found?.read_as && <p className="caption m-0">Read as {books?.record_formats[found.read_as] ?? found.read_as}.</p>}
            {books && books.objects.length === 0 && <p className="caption m-0">No source object has a copybook yet: an admin adds one on the Admin page, Source dictionaries.</p>}
          </div>
        )}
        <Button type="submit" variant={found ? "outline" : "accent"} className="w-full" icon={<Search className="h-4 w-4" aria-hidden />}
                disabled={busy || waiting || pending !== null}>
          Find target tables
        </Button>
        {hint && <p role="alert" className="caption m-0 text-error-700 dark:text-error-300">{hint}</p>}
        {waiting && (
          <div role="status" className="space-y-1.5 rounded-lg border border-edge bg-surface-muted/40 p-2.5 caption">
            <p className="m-0 flex items-center gap-1.5">
              <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin" aria-hidden />
              The model is writing the column names in words: {minutes(left)}. The tables are then found with them.
            </p>
            <Button size="xs" variant="ghost" onClick={goWithout}>Go on without them</Button>
          </div>
        )}
      </form>

      {proposed && !found?.files && (
        <details className="group space-y-2.5" open={namesChanged || !!naming}>
          <summary className="flex cursor-pointer list-none items-center gap-1.5">
            <span className="label">Column names</span>
            <Help label="About column names">
              What each column holds, in words. A name is compared like a column name when the tables and their columns are suggested,
              so ADR1-STE named State finds a state column. Names come from the source dictionary, from the glossary, or from the
              language model reading the column and a few of its values: check them, correct what is wrong, then use them. Download them
              as a dictionary for an admin to add on the Admin page, and the next file from this source starts with them.
            </Help>
            <span className="caption ml-auto">
              {naming ? `the model is reading: ${minutes(left)}` : `${new Set([...proposed.filter((c) => c.by === "dictionary" && c.name).map((c) => c.column), ...Object.keys(inUse)]).size} in use`}
            </span>
            <ChevronDown className="h-3.5 w-3.5 text-neutral-400 transition-transform group-open:rotate-180" aria-hidden />
          </summary>
          <ul className="m-0 max-h-72 list-none space-y-1 overflow-y-auto p-0 pr-1">
            {proposed.map((c) => {
              const now = named[c.column] ?? "";
              const by = now !== c.name ? "yours" : c.by;
              return (
                <li key={c.column} className="space-y-0.5">
                  <div className="flex items-baseline gap-1.5">
                    <span className="ident min-w-0 flex-1 truncate text-[0.75rem]" title={c.column}>{c.column}</span>
                    <span className="caption shrink-0" title="Where the name comes from">{by || "—"}</span>
                  </div>
                  <input
                    type="text" className="control-sm w-full" value={now} maxLength={120} disabled={busy}
                    placeholder={naming && !c.by ? "…" : "no name"} aria-label={`Name of ${c.column} in words`}
                    onChange={(e) => setNamed((all) => ({ ...all, [c.column]: e.target.value }))}
                  />
                </li>
              );
            })}
          </ul>
          <div className="flex flex-wrap gap-2">
            <Button size="xs" variant={namesChanged ? "accent" : "outline"} disabled={busy || !namesChanged || pending !== null} onClick={useNames}>
              Use these names
            </Button>
            <Button size="xs" variant="ghost" icon={<Download className="h-3.5 w-3.5" aria-hidden />} disabled={!proposed.length} onClick={downloadNames}>
              As a dictionary
            </Button>
          </div>
        </details>
      )}

      {pending && (
        <Alert tone="warning" role="alertdialog">
          Unsaved changes. {pending.what} will discard them.
          <div className="mt-2 flex gap-2">
            <Button size="xs" variant="danger" onClick={confirm}>
              Discard
            </Button>
            <Button size="xs" onClick={keepEditing}>
              Keep editing
            </Button>
          </div>
        </Alert>
      )}

      {found && (
        <section className="space-y-2.5">
          <div className="flex items-center gap-1.5">
            <span className="label">Target tables</span>
            <Help label="About target tables">
              Tick every table this file fills. A table can take every row, only the rows a column selects (record types), or one row
              for each numbered set of columns. The choice is saved with the mapping and waits for an admin.
            </Help>
          </div>
          <ul className="m-0 list-none space-y-1.5 p-0">
            {found.tables
              .filter((t) => t.suggested || t.table in picked)
              .map((t) => {
                const s = all.find((x) => x.table === t.table);
                return (
                  <li key={t.table} className={cn("rounded-lg border p-2.5 transition-colors", tab === t.table && s ? "border-accent-500 bg-accent-50/50 dark:bg-accent-500/10" : "border-edge")}>
                    <div className="flex items-center gap-2">
                      <input type="checkbox" aria-label={`${t.table} is a target of this file`} checked={t.table in picked} onChange={() => toggle(t.table)} />
                      {s ? (
                        <button type="button" className="ident min-w-0 flex-1 truncate text-left font-medium hover:text-accent-700 dark:hover:text-accent-300" onClick={() => setTab(t.table)}>
                          {t.table}
                        </button>
                      ) : (
                        <span className="ident min-w-0 flex-1 truncate font-medium">{t.table}</span>
                      )}
                      {s ? (
                        blocking(s) > 0 ? <Badge tone="error" dot>{blocking(s)} blocking</Badge>
                          : s.rows.filter(needsCheck).length > 0 ? <Badge tone="warning" dot>{s.rows.filter(needsCheck).length} to check</Badge>
                            : <Badge tone="success" dot>ready</Badge>
                      ) : (
                        <span className="caption">{t.suggested ? WHY[t.basis] ?? t.basis : "added"}</span>
                      )}
                    </div>
                    {t.table in picked && found.files && (
                      <label className="mt-2 flex items-center gap-1.5 caption">
                        Rows from
                        <select className="control-sm min-w-0 flex-1" aria-label={`The file that gives ${t.table} its rows`} value={picked[t.table].main ?? ""} disabled={busy}
                                onChange={(e) => setStructure(t.table, { main: e.target.value })}>
                          {found.files.map((f) => (
                            <option key={f.object} value={f.object}>{f.name || f.object}</option>
                          ))}
                        </select>
                      </label>
                    )}
                    {s?.plan.join && Object.entries(s.plan.join.files).map(([object, f]) => (
                      <div key={object} className="mt-1 caption" title={f.path}>
                        <span className="font-medium">{object}</span>: {f.no_partner ? `${plural(f.no_partner, "row")} without a partner` : "every row has a partner"}
                        {f.extra_rows > 0 && <span className="text-warning-700 dark:text-warning-300"> · {plural(f.extra_rows, "row")} added where a row has several partners</span>}
                      </div>
                    ))}
                    {t.table in picked && structureControls(t.table)}
                  </li>
                );
              })}
          </ul>
          <select className="control w-full" aria-label="Add a target table" value="" onChange={(e) => e.target.value && toggle(e.target.value)}>
            <option value="">Add a table…</option>
            {found.tables
              .filter((t) => !t.suggested && !(t.table in picked))
              .map((t) => (
                <option key={t.table} value={t.table}>
                  {t.table} ({t.matched} columns named)
                </option>
              ))}
          </select>
          <Button variant={states ? "outline" : "accent"} className="w-full" icon={<Wand2 className="h-4 w-4" aria-hidden />} onClick={suggest}
                  disabled={busy || names.length === 0 || incomplete.length > 0 || pending !== null}>
            {states ? "Suggest again" : `Suggest mappings for ${plural(names.length, "table")}`}
          </Button>
        </section>
      )}
    </div>
  );

  // ---- the action bar ----
  // what blocks saving, each with where to go to change it: a greyed Save said nothing of why (a newcomer's test, 2026-10-23)
  const goTable = (table: string) => {
    setTab(table);
    setTimeout(() => document.getElementById(`alerts-${table}`)?.scrollIntoView({ block: "center", behavior: "smooth" }), 50);
  };
  const blockers: { text: string; detail: string; go: () => void }[] = [];
  const fitNone = [...loose].filter((c) => (states ?? []).some((s) => s.plan.fits_none?.includes(c)));
  if (loose.size > 0) blockers.push({ text: `${plural(loose.size, "column")} unused`, detail: `Neither used nor marked not migrated: ${[...loose].join(", ")}`,
                                      go: () => document.getElementById("unused-columns")?.scrollIntoView({ block: "center", behavior: "smooth" }) });
  if (required.length > 0) blockers.push({ text: `${required.length} required not filled`, detail: required.join(", "), go: () => openTarget(required[0]) });
  if (conflicts.length > 0) blockers.push({ text: `rows disagree in ${conflicts.join(", ")}`, detail: "Rows with the same key differ. Change the mapping or correct the file.", go: () => goTable(conflicts[0]) });
  if (blanks.length > 0) blockers.push({ text: `mandatory values missing in ${blanks.join(", ")}`, detail: "Some rows have no value for a mandatory column. Correct the file.", go: () => goTable(blanks[0]) });
  if (unfit.length > 0) blockers.push({ text: `values that will not load in ${unfit.join(", ")}`, detail: "Some values do not fit the declared type of their column. Change the rule, give them a target code, or correct the file.",
                                        go: () => goTable(unfit[0]) });
  const failing = all.flatMap((s) => s.rows.filter((r) => r.error).map((r) => r.target));
  if (broken > 0) blockers.push({ text: `${plural(broken, "rule")} cannot run`, detail: "Fix or undo the rules marked in red.", go: () => failing[0] && openTarget(failing[0]) });
  const tabButton = (id: string, label: ReactNode) => (
    <button
      type="button" role="tab" key={id} aria-selected={tab === id} onClick={() => setTab(id)}
      className={cn(
        "-mb-px flex h-9 shrink-0 items-center gap-2 border-b-2 px-3 text-body-sm font-medium transition-colors",
        tab === id ? "border-accent-500 text-primary-900 dark:text-neutral-50" : "border-transparent text-neutral-500 hover:text-primary-900 dark:text-neutral-400 dark:hover:text-neutral-50",
      )}
    >
      {label}
    </button>
  );

  return (
    <>
      {rail && createPortal(railContent, rail)}

      {/* good news is not shown above a list of what blocks saving */}
      {status.text && !(status.kind === "ok" && blockers.length > 0) && (
        <Alert tone={status.kind === "error" ? "error" : status.kind === "ok" ? "success" : "info"} role={status.kind === "error" ? "alert" : "status"} className="mb-4">
          {status.text}
        </Alert>
      )}

      {!found && (
        <Empty icon={<Upload className="h-5 w-5" aria-hidden />} title="Map a source file">
          Map a file from a source system into the target tables{tables.length ? ` (${tables.slice(0, 5).map((t) => t.table).join(", ")}${tables.length > 5 ? ` and ${tables.length - 5} more` : ""})` : ""}.
          Choose the file and name its system: the tables it fills are found from its columns, then each column's mapping is suggested for you to check.
        </Empty>
      )}
      {found && !states && (
        <Empty icon={<Table2 className="h-5 w-5" aria-hidden />} title={names.length ? `${plural(names.length, "target table")} chosen` : "No target table chosen"}>
          Confirm the tables and the rows that feed each, then suggest mappings.
        </Empty>
      )}

      {states && file && (
        <div className="pb-24">
          {loose.size > 0 && (
            <div id="unused-columns">
            <Alert tone="warning" className="mb-4">
              <strong>Not used by any table.</strong> Fill a target from each, or leave it out:{" "}
              {[...loose].map((c) => (
                <span key={c} className={cn(chip, "ml-1 bg-surface-card")}>
                  <span className="font-mono">{c}</span>
                  <button type="button" className="rounded-full p-0.5 hover:text-error-700" aria-label={`Leave out ${c}`} title="Leave out" onClick={() => leaveOut(c)}>
                    <X className="h-3 w-3" aria-hidden />
                  </button>
                </span>
              ))}
              {loose.size > 1 && (
                <button type="button" className={cn(chip, "ml-2 bg-surface-card font-medium")} onClick={() => setSkipped((now) => [...now, ...loose])}>
                  Leave all {loose.size} out
                </button>
              )}
            </Alert>
            </div>
          )}
          {fitNone.length > 0 && (
            <Alert className="mb-4">
              <strong>These may have no place in the target:</strong> {fitNone.join(", ")}. Each looks like one of several lookalike columns
              and fits none of them well.
            </Alert>
          )}
          {states.some((s) => s.plan.names_unavailable) && (
            <Alert tone="warning" className="mb-4">
              <strong>Logical names were not compared.</strong> The service that compares them did not answer, so these suggestions rest on
              column names by spelling and on the values. Suggest again later for the usual scores.
            </Alert>
          )}
          {sourceBlank.length > 0 && (
            <Alert tone="warning" className="mb-4">
              <strong>The source's own dictionary calls these mandatory, and rows leave them blank:</strong>{" "}
              {sourceBlank.map(([c, n]) => `${c} in ${n} ${n === 1 ? "row" : "rows"}`).join(", ")}.
            </Alert>
          )}
          <div className="caption mb-4 flex flex-wrap items-center gap-1.5">
            <span>Not migrated:</span>
            {skipped.length === 0 && <span>none</span>}
            {skipped.map((c) => (
              <button key={c} type="button" className={chip} title={`Migrate ${c} after all`} onClick={() => setSkipped(skipped.filter((x) => x !== c))}>
                <span className="font-mono">{c}</span> <X className="h-3 w-3" aria-hidden />
              </button>
            ))}
            <select className="control-sm ml-1 w-auto" aria-label="Mark a source column as not migrated" value="" onChange={(e) => e.target.value && leaveOut(e.target.value)}>
              <option value="">Leave a column out…</option>
              {columns.filter((c) => !skipped.includes(c) && !routes.has(c)).map((c) => (
                <option key={c}>{c}</option>
              ))}
            </select>
            <Help label="About columns that are not migrated">
              Every column of the file must either fill a target or be marked not migrated. Leaving a column out empties the targets
              it alone filled. The choice is saved, and once an admin approves it the column is left out of this source system's next file.
            </Help>
          </div>
          <ImportSpec file={file} states={all} info={info} update={update} arity={arity} busy={busy} run={run} />
          {all.length > 1 && (
            <div role="tablist" aria-label="Target tables" className="mb-4 flex gap-1 overflow-x-auto overflow-y-hidden border-b border-edge">
              {tabButton("overview", "Overview")}
              {all.map((s) =>
                tabButton(
                  s.table,
                  <>
                    <span className="font-mono text-[0.8125rem]">{s.table}</span>
                    {blocking(s) > 0 ? <Badge tone="error">{blocking(s)} blocking</Badge>
                      : s.rows.filter(needsCheck).length > 0 ? <Badge tone="warning">{s.rows.filter(needsCheck).length} to check</Badge> : null}
                  </>,
                ),
              )}
            </div>
          )}

          {all.length > 1 && tab === "overview" && (
            <div className="space-y-4">
              <div className="card-base overflow-x-auto">
                <table className="data">
                  <thead>
                    <tr>
                      <th scope="col">Target table</th>
                      <th scope="col">Filled</th>
                      <th scope="col">To check</th>
                      <th scope="col">Required, not filled</th>
                      <th scope="col">Rows in</th>
                      <th scope="col">Rows out</th>
                    </tr>
                  </thead>
                  <tbody>
                    {all.map((s) => {
                      const r = reportOf(s.table);
                      return (
                        <tr key={s.table} className={blocking(s) ? "attention" : undefined}>
                          <td data-label="Target table">
                            <button type="button" className="ident font-medium hover:text-accent-700 dark:hover:text-accent-300" onClick={() => setTab(s.table)}>
                              {s.table}
                            </button>
                          </td>
                          <td data-label="Filled" className="tabular-nums">
                            {s.rows.length} <span className="caption">of {info(s.table).targets.length}</span>
                          </td>
                          <td data-label="To check" className="tabular-nums">{s.rows.filter(needsCheck).length}</td>
                          <td data-label="Required, not filled" className="font-mono text-caption">
                            {requiredOf(s).map((t) => t.slice(s.table.length + 1)).join(", ") || "—"}
                          </td>
                          <td data-label="Rows in" className="tabular-nums">{r?.rows ?? s.plan.rows}</td>
                          <td data-label="Rows out" className="tabular-nums">
                            {r ? r.written : "…"}
                            {r && r.conflicts > 0 && <Badge tone="error" className="ml-2">{plural(r.conflicts, "key")} disagree</Badge>}
                            {r && r.blank_key > 0 && <Badge tone="warning" className="ml-2">{r.blank_key} blank key</Badge>}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
              <div className="card-base p-4">
                <MappingDiagram
                  sources={columns.map((c) => ({ name: c, used: used.has(c), role: routes.has(c) ? "routes rows" : undefined }))}
                  targets={overviewTargets}
                  links={overviewLinks}
                  onLink={link}
                  onOpen={openTarget}
                />
              </div>
            </div>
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
          <details className="caption mt-4">
            <summary className="cursor-pointer">The plan in words</summary>
            <ul className="mt-2 list-disc space-y-0.5 pl-5 font-mono">
              {all.flatMap((s) => s.rows.map((r) => <li key={r.target}>{r.target} ← {describe(r)}</li>))}
            </ul>
          </details>

          <div className="fixed inset-x-0 bottom-0 z-30 border-t border-edge bg-surface-card/95 backdrop-blur lg:left-80">
            <div className="flex flex-wrap items-center gap-x-3 gap-y-2 px-6 py-3">
              {blockers.length > 0 ? (
                blockers.map((b) => (
                  <button key={b.text} type="button" title={`${b.detail} Click to go there.`} onClick={b.go} className="rounded-full hover:opacity-80 focus-visible:ring-2 focus-visible:ring-accent-500">
                    <Badge tone="error" dot>{b.text}</Badge>
                  </button>
                ))
              ) : (
                <>
                  <Badge tone={report ? "success" : "neutral"} dot>{report ? "Ready to save" : "Checking…"}</Badge>
                  <span className="caption hidden 2xl:inline">
                    {plural(filled, "mapping")} · {autoCount} approved on save · {filled - autoCount - knownCount} wait for an admin
                  </span>
                </>
              )}
              <Help label="About saving">
                {plural(filled, "mapping")}: {autoCount} approved on save, {filled - autoCount - knownCount} wait for an admin
                {knownCount > 0 && `, ${knownCount} already approved`}. A suggestion left unchanged, at or above the level set for its table
                {all.length ? ` (${all.map((s) => `${s.table} ${info(s.table).auto_approve == null ? "off" : pct(info(s.table).auto_approve!)}`).join(", ")})` : ""}{" "}
                and supported by both name and values, is approved on save. Everything else, and the table choices, wait for an admin.
                {codesWaiting.length > 0 && ` Code values of ${codesWaiting.join(", ")} are not translated until you map them.`}
                {unmapped > 0 && ` ${plural(unmapped, "source value")} without a code will be left unchanged.`}
                {!writes && " Saving is switched off on this site; downloads still work."}
              </Help>
              <span className="flex-1" />
              <label className="caption flex items-center gap-1.5">
                <span className="hidden xl:inline">Staging table</span>
                <input type="text" className="control-sm w-40 font-mono text-caption" aria-label="Staging table the SQL reads from" maxLength={120} value={staging} placeholder={stagingTable} onChange={(e) => setStaging(e.target.value)} />
              </label>
              <select className="control-sm w-auto" aria-label="The database the SQL is written for" value={dialect} onChange={(e) => setDialect(e.target.value)}>
                {DIALECTS.map(([value, label]) => <option key={value} value={value}>{label}</option>)}
              </select>
              <Button size="sm" icon={<Download className="h-4 w-4" aria-hidden />} onClick={() => downloadSql(jobs)} disabled={busy || broken > 0 || filled === 0}>
                SQL
              </Button>
              <Button size="sm" variant="ghost" title="Rows read, written and left out, per table and column (Excel)" onClick={downloadReconciliation} disabled={busy || broken > 0 || filled === 0}>
                Reconciliation
              </Button>
              <Button size="sm" icon={<Download className="h-4 w-4" aria-hidden />} onClick={() => download(jobs)} disabled={busy || broken > 0 || filled === 0 || conflicts.length > 0}>
                {all.length > 1 ? "Files (zip)" : "Mapped file"}
              </Button>
              {(blockers.length > 0 || !writes) && (
                <span className="caption">{!writes ? "Saving is off on this site." : `Save waits for ${blockers.length === 1 ? "one thing" : `${blockers.length} things`}: click one to go there.`}</span>
              )}
              <Button size="sm" variant="primary" icon={<Save className="h-4 w-4" aria-hidden />} onClick={save} loading={busy}
                      disabled={!writes || blockers.length > 0 || filled === 0 || !report}>
                Save mappings
              </Button>
            </div>
          </div>
        </div>
      )}
    </>
  );
}
