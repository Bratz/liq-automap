import { Download, Loader2, LogOut, RefreshCw, Trash2, Upload } from "lucide-react";
import { Fragment, useEffect, useRef, useState, type FormEvent, type ReactNode } from "react";
import {
  addRuleExample, deleteDictionary, deleteDraft, deleteRuleExample, deleteTarget, getAllDrafts, getChanges, getDictionaries, getProgress, getStatus, getFamilies, getWaiting, getValueModel, setValueModel, getRuleExamples, getTargets, proposeFamilies, getProposed, setFamilies, keepDictionary,
  readDictionaryFiles, readFields, keepTarget, readTargetZip, uploadTargetZip, readTargetData, uploadTargetData, setDemoTables, setRepeats, deleteMappings, deleteSourceSystems, deleteStructures, deleteValueMappings, getGlossary, getMappings, getNames, getSourceSystems, getStructures, importNames,
  getValueMappings, getTables, login, resetGlossaryEntry, retrain, setGlossaryEntry, setName, setStatusBulk, setStructureStatus, setThreshold, setValueStatus, STATUSES,
  applyWeights, exportWeights, getWeights, proposeWeights,
} from "./api";
import type { DataRead, DictionaryFilesRead, FieldRow, Figures, Progress, ServiceStatus, ValueModels, Weights, ZipRead } from "./api";
import { BANDS } from "./planState";
import type { Changes, Dictionary, Families, Family, DictionaryRow, DraftInfo, GlossaryEntry, Targets, LogicalNames, Mapping, MappingStatus, Params, RuleAnswer, RuleExamples, SourceSystem, Status, StoredStructure, TargetTable, ValueMapping } from "./api";
import { LABEL as RULE_LABEL, describe, describeRows } from "./ruleText";
import { Alert, Badge, Button, cn, Help, Segmented, type Tone } from "./ui";

type Props = { part: "review" | "setup"; enabled: boolean; visible: boolean; tables: TargetTable[]; onTables: (t: TargetTable[]) => void };

// The Admin page: one panel on screen at a time. lead: what the panel is for, in a sentence; when: when a change in it counts.
const PANELS = [
  { id: "tables", group: "Target", label: "Target tables", lead: "The tables that files are mapped into, each with its columns, types and code lists.", when: "Counts after a retrain" },
  { id: "names", group: "Target", label: "Logical names", lead: "What a table or column is called in business words. They are compared with the names on the other side.", when: "Counts after a retrain" },
  { id: "families", group: "Target", label: "Lookalike columns", lead: "Target columns that could be taken for one another, such as several amounts or several flags.", when: "Counts after a retrain" },
  { id: "systems", group: "Source", label: "Source systems", lead: "Everything saved, per source system. Delete one that was a test or is gone.", when: "Deleting retrains the model" },
  { id: "dictionaries", group: "Source", label: "Source dictionaries", lead: "What a source system says about its own columns.", when: "Counts from the next file" },
  { id: "drafts", group: "Source", label: "Drafts", lead: "Unfinished work that reviewers kept on the server.", when: "Counts at once" },
  { id: "glossary", group: "Matching", label: "Glossary", lead: "Short forms and the words they stand for, used when column names are compared.", when: "Counts at once" },
  { id: "examples", group: "Matching", label: "Rule builder examples", lead: "Shows the model what an instruction written in words should turn into.", when: "Counts from the next instruction" },
  { id: "model", group: "Matching", label: "Value model", lead: "How single values are read to say which target column they look like.", when: "Counts after a retrain" },
  { id: "approval", group: "Matching", label: "Automatic approval", lead: "The confidence from which a suggestion saved unchanged is approved without you.", when: "Counts from the next save" },
  { id: "weights", group: "Matching", label: "Weights", lead: "How much each signal counts, and the thresholds for placing a column. Hand-set, not learned: a changed set is scored on the bench before it can be applied.", when: "Counts from the next suggestion" },
] as const;
type PanelId = (typeof PANELS)[number]["id"];
const WHEN_TONE = (when: string): Tone => (when === "Counts at once" ? "success" : when.includes("retrain") ? "warning" : "info");
const Pane = ({ id, now, children }: { id: PanelId; now: PanelId; children: ReactNode }) => (id === now ? <>{children}</> : null);
type Filter = MappingStatus | "all";
type Note = { kind: "" | "ok" | "error"; text: string };
type Item = { id: number; status: MappingStatus };

const LABEL: Record<Filter, string> = {
  pending: "Pending", auto_approved: "Auto-approved", approved: "Approved", rejected: "Rejected", all: "All",
};
const STATUS_TONE: Record<MappingStatus, Tone> = { pending: "warning", auto_approved: "info", approved: "success", rejected: "error" };

const chosenNames = (files: File[]) => (files.length === 1 ? files[0].name : `${files.length} files`);

// The fields a PDF or Word document describes in sentences, as the language model reads them: the admin checks
// every row (unticks one that is no field, corrects a name) before they are kept.
function ModelFields({ busy, what, onRead, onKeep }: { busy: boolean; what: string; onRead: () => Promise<FieldRow[]>; onKeep: (rows: FieldRow[]) => Promise<boolean> }) {
  const [rows, setRows] = useState<FieldRow[] | null>(null);
  const [off, setOff] = useState<Set<number>>(new Set());
  const [working, setWorking] = useState(false);
  const [problem, setProblem] = useState("");
  const read = async () => {
    setWorking(true);
    setProblem("");
    try {
      setRows(await onRead());
      setOff(new Set());
    } catch (e) {
      setProblem(sentence((e as Error).message));
    }
    setWorking(false);
  };
  if (!rows) {
    return (
      <div className="space-y-2">
        <div className="flex flex-wrap items-center gap-2">
          <Button size="xs" variant="outline" disabled={busy || working} onClick={() => void read()}>Read with the model</Button>
          {working ? <span role="status" className="flex items-center gap-1.5 caption"><Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden />The model is reading the document. This takes a few minutes.</span>
            : <span className="caption">It may describe its fields in sentences: the model can list them, for you to check.</span>}
        </div>
        {problem && <Alert tone="error" role="alert">{problem}</Alert>}
      </div>
    );
  }
  const kept = rows.filter((_, i) => !off.has(i));
  return (
    <div className="space-y-2">
      <p className="caption m-0">Read by the model: check every row. Only names the document has word for word are listed; untick a row that is no field.</p>
      <div className="max-h-[18rem] overflow-auto">
        <table className="data">
          <thead><tr><th scope="col" className="w-8" /><th scope="col">Column</th><th scope="col">Logical name</th><th scope="col">Declared</th></tr></thead>
          <tbody>
            {rows.map((r, i) => (
              <tr key={r.column}>
                <td><input type="checkbox" aria-label={`Keep ${r.column}`} checked={!off.has(i)} onChange={() => setOff((now) => toggled(now, i))} /></td>
                <td className="font-mono text-[0.8125rem]">{r.column}</td>
                <td><input type="text" className="control-sm w-52" aria-label={`Logical name of ${r.column}`} value={r.name}
                           onChange={(e) => setRows(rows.map((x, j) => (j === i ? { ...x, name: e.target.value } : x)))} /></td>
                <td className="caption">{r.datatype}{r.length ? `(${r.length})` : ""}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="flex flex-wrap items-center gap-2">
        <Button size="xs" variant="accent" disabled={busy || kept.length === 0} onClick={async () => { if (await onKeep(kept)) setRows(null); }}>
          Keep {what} with {kept.length} {kept.length === 1 ? "column" : "columns"}
        </Button>
        <Button size="xs" variant="ghost" onClick={() => setRows(null)}>Cancel</Button>
      </div>
    </div>
  );
}

const toggled = <K,>(set: Set<K>, key: K) => {
  const next = new Set(set);
  if (!next.delete(key)) next.add(key);
  return next;
};

/** One reviewable list: status filters, select-and-decide in bulk, per-row decisions, delete with a confirm step. */
function ReviewList<T extends Item>(props: {
  title: string;
  help: string;
  lead?: string; // what approving does and when it counts, in the open
  filter?: Filter; // given: the list has no filter of its own, and is not shown when it has nothing under it
  noun: string; // "mapping", "code-value mapping"
  statuses: readonly MappingStatus[]; // the filters to offer, in order
  rows: T[];
  columns: { label: string; cell: (row: T) => string; sub?: (row: T) => string; strong?: boolean; muted?: boolean }[]; // sub: a second, quieter line
  group?: (row: T) => string; // rows are shown under a heading per group
  describe: (row: T) => string; // for button labels read out by screen readers
  deleteNote: string;
  busy: boolean;
  onStatus: (ids: number[], status: Status) => void;
  onDelete: (ids: number[]) => void;
}) {
  const { rows, columns, busy, noun } = props;
  const [own, setFilter] = useState<Filter>("pending");
  const filter = props.filter ?? own;
  const [selected, setSelected] = useState<Set<number>>(new Set());
  const [toDelete, setToDelete] = useState<number[]>([]); // ids awaiting the "are you sure" step

  const count = (f: Filter) => (f === "all" ? rows.length : rows.filter((r) => r.status === f).length);
  const by = props.group;
  const kept = rows.filter((r) => filter === "all" || r.status === filter);
  const shown = by ? [...kept].sort((a, b) => by(a).localeCompare(by(b))) : kept; // a stable sort: the order inside a group stays
  const picked = shown.filter((r) => selected.has(r.id)).map((r) => r.id); // only what is on screen is ever acted on
  const allPicked = shown.length > 0 && picked.length === shown.length;
  const clear = () => {
    setSelected(new Set());
    setToDelete([]);
  };
  const toggle = (id: number) => setSelected((s) => toggled(s, id));
  const decide = (ids: number[], status: Status) => {
    props.onStatus(ids, status);
    clear();
  };

  if (props.filter && shown.length === 0) return null;
  return (
    <section className="card-base">
      <div className="flex flex-wrap items-center gap-3 border-b border-edge-subtle px-4 py-3">
        <h2 className="section-title">{props.title}</h2>
        <Help label={`About ${props.title.toLowerCase()}`}>{props.help}</Help>
        {props.lead && <span className="caption">{props.lead}</span>}
        <span className="flex-1" />
        {!props.filter && (
          <Segmented<Filter>
            label={`Filter ${noun}s by status`} value={filter}
            onChange={(f) => { setFilter(f); clear(); }}
            options={([...props.statuses, "all"] as Filter[]).map((f) => ({ value: f, label: <>{LABEL[f]} <span className="tabular-nums opacity-60">{count(f)}</span></> }))}
          />
        )}
      </div>
      {picked.length > 0 && (
        <div className="flex flex-wrap items-center gap-2 border-b border-edge-subtle bg-surface-muted/50 px-4 py-2">
          <span className="caption">{picked.length} selected</span>
          <Button size="xs" variant="primary" disabled={busy} onClick={() => decide(picked, "approved")}>
            Approve
          </Button>
          <Button size="xs" disabled={busy} onClick={() => decide(picked, "rejected")}>
            Reject
          </Button>
          <Button size="xs" variant="danger" disabled={busy} onClick={() => setToDelete(picked)}>
            Delete
          </Button>
        </div>
      )}
      {toDelete.length > 0 && (
        <div className="border-b border-edge-subtle px-4 py-3">
          <Alert tone="warning" role="alertdialog">
            Delete {toDelete.length === 1 ? `this ${noun}` : `these ${toDelete.length} ${noun}s`} for good? {props.deleteNote}
            <div className="mt-2 flex gap-2">
              <Button size="xs" variant="danger" disabled={busy} onClick={() => { props.onDelete(toDelete); clear(); }}>
                Delete
              </Button>
              <Button size="xs" disabled={busy} onClick={() => setToDelete([])}>
                Cancel
              </Button>
            </div>
          </Alert>
        </div>
      )}
      {shown.length === 0 ? (
        <p className="caption px-4 py-6">{rows.length === 0 ? `No ${noun}s saved yet.` : `No ${LABEL[filter].toLowerCase()} ${noun}s.`}</p>
      ) : (
        <div className="overflow-x-auto">
          <table className="data">
            <thead>
              <tr>
                <th scope="col" className="w-8">
                  <input type="checkbox" aria-label={`Select all ${shown.length} shown`} checked={allPicked}
                         onChange={() => setSelected(allPicked ? new Set() : new Set(shown.map((r) => r.id)))} />
                </th>
                {columns.map((c) => (
                  <th scope="col" key={c.label}>
                    {c.label}
                  </th>
                ))}
                {filter === "all" && <th scope="col">Status</th>}
                <th scope="col" className="sticky right-0 bg-surface-card" />
              </tr>
            </thead>
            <tbody>
              {shown.map((m, i) => (
                <Fragment key={m.id}>
                {by && (i === 0 || by(shown[i - 1]) !== by(m)) && (
                  <tr>
                    <td colSpan={columns.length + (filter === "all" ? 3 : 2)} className="bg-surface-muted/50 !py-1.5 text-caption font-medium text-neutral-600 dark:text-neutral-300">
                      {by(m)} <span className="font-normal opacity-70">· {shown.filter((r) => by(r) === by(m)).length}</span>
                    </td>
                  </tr>
                )}
                <tr>
                  <td>
                    <input type="checkbox" aria-label={`Select ${props.describe(m)}`} checked={selected.has(m.id)} onChange={() => toggle(m.id)} />
                  </td>
                  {columns.map((c) => (
                    <td key={c.label} data-label={c.label} className={[c.strong ? "ident font-medium" : c.muted ? "caption" : "", c.sub ? "min-w-[11rem]" : ""].join(" ")}>
                      {c.cell(m)}
                      {c.sub?.(m) && <div className="caption font-sans font-normal">{c.sub(m)}</div>}
                    </td>
                  ))}
                  {filter === "all" && ( // under one status every row would say the same
                    <td data-label="Status">
                      <Badge tone={STATUS_TONE[m.status]} dot>{LABEL[m.status]}</Badge>
                    </td>
                  )}
                  <td className="sticky right-0 bg-surface-card">
                    <div className="flex items-center justify-end gap-1">
                      {m.status !== "approved" && (
                        <Button size="xs" variant="ghost" aria-label={`Approve ${props.describe(m)}`} onClick={() => decide([m.id], "approved")}>
                          Approve
                        </Button>
                      )}
                      {m.status !== "rejected" && (
                        <Button size="xs" variant="ghost" aria-label={`Reject ${props.describe(m)}`} onClick={() => decide([m.id], "rejected")}>
                          Reject
                        </Button>
                      )}
                      {m.status !== "pending" && (
                        <Button size="xs" variant="ghost" aria-label={`Move ${props.describe(m)} back to pending`} onClick={() => decide([m.id], "pending")}>
                          Undo
                        </Button>
                      )}
                      <button type="button" className="rounded-sm p-1.5 text-neutral-400 hover:text-error-700 dark:hover:text-error-300" aria-label={`Delete ${props.describe(m)}`} onClick={() => setToDelete([m.id])}>
                        <Trash2 className="h-4 w-4" aria-hidden />
                      </button>
                    </div>
                  </td>
                </tr>
                </Fragment>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}

/** Everything saved, by source system, with a way to remove a whole system: test runs, a system that is gone. */
function Systems({ systems, busy, onDelete }: { systems: SourceSystem[]; busy: boolean; onDelete: (names: string[]) => void }) {
  const [selected, setSelected] = useState<Set<string>>(new Set());
  const [confirming, setConfirming] = useState(false);
  const picked = systems.filter((s) => selected.has(s.source_system));
  const toggle = (name: string) => {
    setConfirming(false);
    setSelected((s) => toggled(s, name));
  };
  return (
    <section className="card-base">
      <div className="flex flex-wrap items-center gap-3 border-b border-edge-subtle px-4 py-3">
        <h2 className="section-title">Source systems</h2>
        <Help label="About source systems">
          Everything saved is kept per source system. Deleting a system removes its column mappings, code values, table choices and
          the stored files nothing else was saved from, then retrains the model so it forgets what it learned from them.
        </Help>
        <span className="flex-1" />
        {picked.length > 0 && !confirming && (
          <Button size="xs" variant="danger" disabled={busy} icon={<Trash2 className="h-3.5 w-3.5" aria-hidden />} onClick={() => setConfirming(true)}>
            Delete {picked.length} selected
          </Button>
        )}
      </div>
      {confirming && picked.length > 0 && (
        <div className="border-b border-edge-subtle px-4 py-3">
          <Alert tone="warning" role="alertdialog">
            Delete everything saved for <span className="font-mono">{picked.map((s) => s.source_system).join(", ")}</span>? It cannot be
            undone. The model is retrained afterwards, which takes a minute or more.
            <div className="mt-2 flex gap-2">
              <Button size="xs" variant="danger" disabled={busy}
                      onClick={() => { onDelete(picked.map((s) => s.source_system)); setSelected(new Set()); setConfirming(false); }}>
                Delete and retrain
              </Button>
              <Button size="xs" disabled={busy} onClick={() => setConfirming(false)}>
                Cancel
              </Button>
            </div>
          </Alert>
        </div>
      )}
      {systems.length === 0 ? (
        <p className="caption px-4 py-6">Nothing has been saved yet.</p>
      ) : (
        <div className="overflow-x-auto">
          <table className="data">
            <thead>
              <tr>
                <th scope="col" className="w-8" />
                <th scope="col">Source system</th>
                <th scope="col">Mappings</th>
                <th scope="col">Code values</th>
                <th scope="col">Table choices</th>
                <th scope="col">Stored files</th>
              </tr>
            </thead>
            <tbody>
              {systems.map((s) => (
                <tr key={s.source_system}>
                  <td>
                    <input type="checkbox" aria-label={`Select ${s.source_system}`} checked={selected.has(s.source_system)} onChange={() => toggle(s.source_system)} />
                  </td>
                  <td data-label="Source system" className="ident font-medium">{s.source_system}</td>
                  <td data-label="Mappings" className="tabular-nums">{s.mappings}</td>
                  <td data-label="Code values" className="tabular-nums">{s.code_values}</td>
                  <td data-label="Table choices" className="tabular-nums">{s.table_choices}</td>
                  <td data-label="Stored files" className="tabular-nums">{s.files}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}

const ORIGIN: Record<string, { label: string; tone: Tone }> = {
  mined: { label: "From the dictionaries", tone: "neutral" },
  guess: { label: "Guess", tone: "warning" },
  manual: { label: "Added by hand", tone: "neutral" },
  admin: { label: "Added here", tone: "info" },
};

/** Short forms and what they stand for: written out before column names are compared. */
// What reviewers did with what was suggested: how often a suggestion was kept, and each one that was not.
function ChangesView({ data }: { data: Changes }) {
  const share = (kept: number, all: number) => (all ? `${Math.round((100 * kept) / all)}%` : "—");
  return (
    <>
      <section className="card-base">
        <div className="flex flex-wrap items-center gap-3 border-b border-edge-subtle px-4 py-3">
          <h2 className="section-title">Suggestions kept</h2>
          <Help label="About suggestions kept">
            Each save keeps what the app suggested beside what the reviewer saved. A suggestion is kept when it was saved as it was,
            changed when its target was filled another way, removed when its target was left empty. A file saved again counts once, as
            last saved. Where few suggestions at a confidence are kept, that confidence promises too much.
          </Help>
        </div>
        {data.saves.length === 0 ? (
          <p className="caption px-4 py-6">Nothing has been saved since suggestions were kept.</p>
        ) : (
          <div className="grid gap-4 p-4 lg:grid-cols-2">
            <table className="data">
              <thead><tr><th scope="col">Confidence shown</th><th scope="col">Kept</th><th scope="col">Changed</th><th scope="col">Removed</th><th scope="col">Share kept</th></tr></thead>
              <tbody>
                {data.by_confidence.map((b) => (
                  <tr key={b.band}><td>{b.band}</td><td className="tabular-nums">{b.kept}</td><td className="tabular-nums">{b.changed}</td><td className="tabular-nums">{b.removed}</td>
                    <td className="tabular-nums">{share(b.kept, b.kept + b.changed + b.removed)}</td></tr>
                ))}
              </tbody>
            </table>
            <table className="data">
              <thead><tr><th scope="col">Target table</th><th scope="col">Kept</th><th scope="col">Changed</th><th scope="col">Removed</th><th scope="col">Added by hand</th></tr></thead>
              <tbody>
                {data.by_table.map((t) => (
                  <tr key={t.table}><td className="font-mono text-[0.8125rem]">{t.table}</td><td className="tabular-nums">{t.kept}</td><td className="tabular-nums">{t.changed}</td>
                    <td className="tabular-nums">{t.removed}</td><td className="tabular-nums">{t.added}</td></tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
      {data.saves.map((s) => (
        <section key={`${s.source_system}/${s.table}/${s.file}`} className="card-base">
          <div className="flex flex-wrap items-baseline gap-3 border-b border-edge-subtle px-4 py-3">
            <h2 className="section-title ident !text-body">{s.table}</h2>
            <span className="caption">{s.source_system} · {s.file}</span>
            <span className="flex-1" />
            <span className="caption"><strong className="body-strong">{s.kept}</strong> of {s.suggested} suggestions kept</span>
          </div>
          {s.rows.length === 0 ? (
            <p className="caption px-4 py-3">Saved as suggested.</p>
          ) : (
            <div className="overflow-x-auto">
              <table className="data">
                <thead><tr><th scope="col">Target column</th><th scope="col">What happened</th><th scope="col">Suggested</th><th scope="col">Saved</th></tr></thead>
                <tbody>
                  {s.rows.map((r) => (
                    <tr key={r.target}>
                      <td className="font-mono text-[0.8125rem]">{r.target}</td>
                      <td><Badge tone={r.outcome === "added" ? "info" : r.outcome === "changed" ? "warning" : "error"}>{r.outcome === "added" ? "Added by hand" : r.outcome === "changed" ? "Changed" : "Removed"}</Badge></td>
                      <td>{r.suggested ? <>{r.suggested} {r.confidence !== null && <span className="caption tabular-nums">{Math.round(r.confidence * 100)}%</span>}</> : "—"}</td>
                      <td>{r.saved || "—"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>
      ))}
    </>
  );
}

// Target tables: what the model is trained on. An admin adds a table with a sample of its data and its dictionary.
const TARGET_ROLE_LABEL: [string, string][] = [
  ["column", "Column name"], ["name", "Logical name"], ["key", "Key"], ["mandatory", "Mandatory"], ["datatype", "Datatype"], ["length", "Length"], ["code", "Code list"],
];
const ZIP_ROLE_LABEL: [string, string][] = [...TARGET_ROLE_LABEL, ["long", "Long description"], ["allowed", "Values it may take"]];
const sentence = (text: string) => text.charAt(0).toUpperCase() + text.slice(1) + (/[.!?]$/.test(text) ? "" : ".");
function TargetTables({ found, busy, onReadZip, onAddZip, onReadFields, onKeepFields, onReadData, onAddData, onDelete, onDemo, onRepeats }: {
  onReadZip: (files: File[], roles?: Record<string, string>) => Promise<ZipRead>; onAddZip: (files: File[], roles: Record<string, string>, tables: string[]) => Promise<boolean>;
  onReadFields: (files: File[], name: string) => Promise<FieldRow[]>; onKeepFields: (table: string, rows: FieldRow[]) => Promise<boolean>;
  onReadData: (files: File[]) => Promise<DataRead>; onAddData: (files: File[], pairs: Record<string, string>) => Promise<boolean>;
  found: Targets; busy: boolean;
  onDelete: (table: string) => void; onDemo: (on: boolean) => void; onRetrain: () => void;
  onRepeats: (table: string, several: boolean | null) => void;
}) {
  const [several, setSeveral] = useState(false);
  const [zip, setZip] = useState<File[] | null>(null);
  const [zipRead, setZipRead] = useState<ZipRead | null>(null);
  const [working, setWorking] = useState(""); // what the zip is waited for, in words
  const [zipProblem, setZipProblem] = useState("");
  const [showHeadings, setShowHeadings] = useState(false);
  const [inside, setInside] = useState<Set<string>>(new Set()); // the files looked into
  const [off, setOff] = useState<Set<string>>(new Set()); // the tables not to add
  const [dragging, setDragging] = useState(false);
  const closeZip = () => { setSeveral(false); setZip(null); setZipRead(null); setZipProblem(""); setShowHeadings(false); };
  const readZip = async (file: File[], roles?: Record<string, string>) => {
    setZip(file);
    setZipProblem("");
    setWorking("Reading the file…");
    try {
      const got = await onReadZip(file, roles);
      setZipRead(got);
      if (!roles) { setOff(new Set(got.files.filter((f) => typeof f.replaces === "string").map((f) => f.table))); setInside(new Set()); } // a table that comes with the application is replaced only when ticked
    } catch (e) {
      setZipProblem(sentence((e as Error).message));
      if (!roles) setZipRead(null);
    }
    setWorking("");
  };
  // the data upload: CSVs for tables already added, paired by name
  const [dataOpen, setDataOpen] = useState(false);
  const [dataFile, setDataFile] = useState<File[] | null>(null);
  const [dataRead, setDataRead] = useState<DataRead | null>(null);
  const [pairs, setPairs] = useState<Record<string, string>>({}); // file: the table it is the data of, "" for none
  const closeData = () => { setDataOpen(false); setDataFile(null); setDataRead(null); setZipProblem(""); };
  const readData = async (file: File[]) => {
    setDataFile(file);
    setZipProblem("");
    setWorking("Reading the file…");
    try {
      const got = await onReadData(file);
      setDataRead(got);
      setPairs(Object.fromEntries(got.files.filter((f) => !f.problem).map((f) => [f.file, f.guess])));
    } catch (e) {
      setZipProblem(sentence((e as Error).message));
      setDataRead(null);
    }
    setWorking("");
  };
  // whether a file can be the data of the table chosen for it: exactly the table's columns, and one file per table
  const fitting = (file: string, columns: string[]) => {
    const table = pairs[file];
    const want = dataRead?.tables[table]?.columns ?? [];
    if (!table) return "No table chosen: it is not added.";
    const key = (c: string) => c.replace(/\s+/g, "").toUpperCase(); // TLPHN_NUM_Mobile is TLPHN_NUM_MOBILE
    const missing = want.filter((c) => !columns.some((g) => key(g) === key(c)));
    if (missing.length) return `Not in the file, and the metadata has them: ${missing.slice(0, 8).join(", ")}${missing.length > 8 ? ` and ${missing.length - 8} more` : ""}.`;
    if (Object.entries(pairs).some(([f, t]) => t === table && f !== file)) return `Another file is chosen for ${table} too.`;
    return "";
  };
  const dataChosen = (dataRead?.files ?? []).filter((f) => !f.problem && !fitting(f.file, f.columns));
  const fit = zipRead?.files.filter((f) => !f.problem) ?? [];
  const chosen = fit.filter((f) => !off.has(f.table));
  const notFound = ZIP_ROLE_LABEL.filter(([role]) => !zipRead?.roles[role]);
  const ORIGIN = { demo: "Demo", repository: "From the repository", uploaded: "Uploaded" } as const;
  return (
    <section className="card-base">
      <div className="flex flex-wrap items-center gap-3 border-b border-edge-subtle px-4 py-3">
        <h2 className="section-title">Target tables</h2>
        <Help label="About target tables">
          The tables a source file can be mapped to. The model learns what each column looks like from a sample of the table's own data,
          so a table is added with that sample and its dictionary: the columns with their datatypes, and which are mandatory, the key, or
          take their values from a code list. A table is offered once the model has been retrained. The demo tables come with the
          application and can be switched off.
        </Help>
        <span className="flex-1" />
        <label className="flex items-center gap-1.5 caption">
          <input type="checkbox" checked={found.demo} disabled={busy} onChange={(e) => onDemo(e.target.checked)} />
          Demo tables
        </label>
        <Button size="xs" variant={several ? "primary" : "outline"} aria-pressed={several} disabled={busy} onClick={() => { if (several) closeZip(); else setSeveral(true); closeData(); }}>
          Add metadata
        </Button>
        <Button size="xs" variant={dataOpen ? "primary" : "outline"} aria-pressed={dataOpen} disabled={busy} onClick={() => { if (dataOpen) closeData(); else setDataOpen(true); closeZip(); }}>
          Add data
        </Button>
      </div>
      {several && (
        <div className="space-y-3 border-b border-edge-subtle bg-surface-muted/40 px-4 py-3">
          <label
            onDragOver={(e) => { e.preventDefault(); setDragging(true); }} onDragLeave={() => setDragging(false)}
            onDrop={(e) => { e.preventDefault(); setDragging(false); const f = [...e.dataTransfer.files]; if (f.length && !working) void readZip(f); }}
            className={cn("flex cursor-pointer flex-col items-center gap-1 rounded-lg border border-dashed px-4 py-4 text-center caption focus-within:ring-2 focus-within:ring-accent-500",
                          dragging ? "border-accent-500 bg-surface-card" : "border-edge")}>
            <Upload className="h-5 w-5" aria-hidden />
            <span className="text-body-sm font-medium text-neutral-800 dark:text-neutral-100">{zip ? `${chosenNames(zip)} · choose or drop others` : "Drop the metadata here: Excel workbooks, PDF or Word documents, or a zip of them, or choose one"}</span>
            <span>
              One file per table, named after it (ACCOUNT_MASTER.xlsx, ACCOUNT_MASTER_metadata.pdf). The tables are added with their
              columns, types, names and code lists; their data comes next, under Add data. At most {found.zip.files} files and {found.zip.mb} MB.
              Nothing is kept until you add the tables.
            </span>
            <input type="file" accept=".zip,.xlsx,.pdf,.docx" className="sr-only" aria-label="Metadata: Excel workbooks, PDF or Word documents, or a zip of them" disabled={busy || !!working}
                   multiple onChange={(e) => { const f = [...(e.target.files ?? [])]; if (f.length) void readZip(f); e.target.value = ""; }} />
          </label>
          {working && <p role="status" className="flex items-center gap-2 text-body-sm"><Loader2 className="h-4 w-4 animate-spin" aria-hidden />{working}</p>}
          {zipProblem && <Alert tone="error" role="alert">{zipProblem}</Alert>}
          {zip && zipRead && (
            <>
              <div className="flex flex-wrap items-center gap-2 caption">
                {zipRead.headings.length > 0 && (
                  <>
                    <span>{notFound.length === 0 ? `All ${ZIP_ROLE_LABEL.length} headings were recognised.` : `Not found in the files: ${notFound.map(([, label]) => label.toLowerCase()).join(", ")}.`}</span>
                    <Button size="xs" variant="ghost" aria-expanded={showHeadings} onClick={() => setShowHeadings(!showHeadings)}>
                      {showHeadings ? "Hide the headings" : "Change which heading is which"}
                    </Button>
                  </>
                )}
              </div>
              {showHeadings && zipRead.headings.length > 0 && (
                <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5 caption">
                  {ZIP_ROLE_LABEL.map(([role, label]) => (
                    <label key={role} className="flex items-center gap-1">
                      {label}
                      <select className="control-sm w-auto max-w-[14rem]" aria-label={`The heading that gives the ${label.toLowerCase()}`} value={zipRead.roles[role] ?? ""} disabled={busy || !!working}
                              onChange={(e) => void readZip(zip, { ...zipRead.roles, [role]: e.target.value })}>
                        <option value="">(not in the files)</option>
                        {zipRead.headings.map((h) => <option key={h}>{h}</option>)}
                      </select>
                    </label>
                  ))}
                </div>
              )}
              <div className="overflow-x-auto">
              <table className="data">
                <thead><tr><th scope="col" className="w-8" /><th scope="col">What happens</th><th scope="col">Table</th><th scope="col" /></tr></thead>
                <tbody>
                  {[...zipRead.files].sort((a, b) => Number(!!b.problem) - Number(!!a.problem)).map((f) => (
                    <Fragment key={f.file}>
                      <tr className={f.problem ? "attention" : undefined}>
                        <td>{!f.problem && <input type="checkbox" aria-label={`Add ${f.table}`} checked={!off.has(f.table)} onChange={() => setOff((now) => toggled(now, f.table))} />}</td>
                        <td>
                          {f.problem ? <Badge tone={f.prose ? "warning" : "error"}>{f.prose ? "No table of fields" : "Left out"}</Badge>
                            : typeof f.replaces === "string" ? (off.has(f.table) ? <Badge tone="neutral">A {f.replaces === "demo" ? "demo" : "built-in"} table: tick to replace it</Badge>
                              : <Badge tone="error">Replaces the {f.replaces === "demo" ? "demo" : "built-in"} table {f.table}</Badge>)
                            : off.has(f.table) ? <Badge tone="neutral">Not added</Badge>
                            : f.replaces ? <Badge tone="warning">Will replace {f.table}</Badge> : <Badge tone="success">Will be added</Badge>}
                        </td>
                        <td title={f.file}>
                          <span className={f.problem ? undefined : "font-mono text-[0.8125rem]"}>{f.problem ? f.file : f.table}</span>
                          {!f.problem && (
                            <div className="caption tabular-nums">
                              {f.columns} columns · {f.rows === 0 ? "no data yet" : `${f.rows > f.kept ? `${f.kept} of ${f.rows}` : f.kept} rows kept`} · {f.code_lists} {f.code_lists === 1 ? "code list" : "code lists"}
                            </div>
                          )}
                        </td>
                        <td className="text-right">
                          {f.detail && (
                            <Button size="xs" variant="ghost" aria-expanded={inside.has(f.file)} onClick={() => setInside((now) => toggled(now, f.file))}>
                              {inside.has(f.file) ? "Close" : "Look inside"}
                            </Button>
                          )}
                        </td>
                      </tr>
                      {(f.problem || f.note) && (
                        <tr className={f.problem ? "attention" : undefined}><td /><td colSpan={3} className={f.problem ? "!pt-0 text-body-sm" : "!pt-0 caption"}>{f.problem ? sentence(f.problem) : f.note}</td></tr>
                      )}
                      {f.prose && (
                        <tr><td /><td colSpan={3} className="!pt-0">
                          <ModelFields busy={busy} what={f.table} onRead={() => onReadFields(zip, f.file)} onKeep={(rows) => onKeepFields(f.table, rows)} />
                        </td></tr>
                      )}
                      {inside.has(f.file) && f.detail && (
                        <tr>
                          <td />
                          <td colSpan={3}>
                            <ul className="space-y-1.5" aria-label={`Columns of ${f.table}`}>
                              {f.detail.columns.map((c) => (
                                <li key={c.column} className="text-body-sm">
                                  <span className="font-mono text-[0.8125rem] font-medium">{c.column}</span>{" "}
                                  <span className="caption">{c.datatype}{c.length ? `(${c.length})` : ""}</span>
                                  {c.name && <> · {c.name}</>}
                                  {c.code && <span className="caption"> · {c.code}: {(f.detail!.codes[c.code] ?? []).join(", ")}</span>}
                                </li>
                              ))}
                            </ul>
                          </td>
                        </tr>
                      )}
                    </Fragment>
                  ))}
                </tbody>
              </table>
              </div>
              <div className="flex flex-wrap items-center gap-3">
                <Button size="xs" variant="accent" disabled={busy || !!working || chosen.length === 0}
                        onClick={async () => {
                          setWorking("Adding the tables…");
                          const done = await onAddZip(zip, zipRead.roles, chosen.map((f) => f.table));
                          setWorking("");
                          if (done) closeZip();
                        }}>
                  {fit.length === 0 ? "Add tables" : chosen.length === 0 ? "Tick a table to add it" : `Add ${chosen.length} ${chosen.length === 1 ? "table" : "tables"}`}
                </Button>
                <Button size="xs" variant="ghost" disabled={!!working} onClick={closeZip}>Cancel</Button>
                <span className="caption">
                  {fit.length === 0 ? "Nothing here can be added: see why above, then choose another file."
                    : <>{zipRead.files.length - fit.length > 0 && `${zipRead.files.length - fit.length} of ${zipRead.files.length} files are left out. `}
                      Of a table's data, at most {zipRead.sample_rows} rows are kept. The tables are offered once the model is retrained.</>}
                </span>
              </div>
            </>
          )}
        </div>
      )}
      {dataOpen && (
        <div className="space-y-3 border-b border-edge-subtle bg-surface-muted/40 px-4 py-3">
          <label
            onDragOver={(e) => { e.preventDefault(); setDragging(true); }} onDragLeave={() => setDragging(false)}
            onDrop={(e) => { e.preventDefault(); setDragging(false); const f = [...e.dataTransfer.files]; if (f.length && !working) void readData(f); }}
            className={cn("flex cursor-pointer flex-col items-center gap-1 rounded-lg border border-dashed px-4 py-4 text-center caption focus-within:ring-2 focus-within:ring-accent-500",
                          dragging ? "border-accent-500 bg-surface-card" : "border-edge")}>
            <Upload className="h-5 w-5" aria-hidden />
            <span className="text-body-sm font-medium text-neutral-800 dark:text-neutral-100">{dataFile ? `${chosenNames(dataFile)} · choose or drop others` : "Drop the data here: CSV files, or a zip of them, or choose one"}</span>
            <span>
              One CSV per table, named after it (ACCOUNT_MASTER.csv or ACCOUNT_MASTER_data.csv), its columns as the metadata lists them.
              The table must be added already, from its metadata; its data is replaced. Of each, at most 1000 rows are kept.
            </span>
            <input type="file" accept=".zip,.csv" className="sr-only" aria-label="Data: a CSV, or a zip of them" disabled={busy || !!working}
                   multiple onChange={(e) => { const f = [...(e.target.files ?? [])]; if (f.length) void readData(f); e.target.value = ""; }} />
          </label>
          {working && <p role="status" className="flex items-center gap-2 text-body-sm"><Loader2 className="h-4 w-4 animate-spin" aria-hidden />{working}</p>}
          {zipProblem && <Alert tone="error" role="alert">{zipProblem}</Alert>}
          {dataFile && dataRead && (
            <>
              <div className="overflow-x-auto">
                <table className="data">
                  <thead><tr><th scope="col">File</th><th scope="col">Is the data of</th><th scope="col">What happens</th></tr></thead>
                  <tbody>
                    {dataRead.files.map((f) => {
                      const why = f.problem ? sentence(f.problem) : fitting(f.file, f.columns);
                      const table = pairs[f.file] ?? "";
                      return (
                        <tr key={f.file} className={why && f.problem ? "attention" : undefined}>
                          <td>
                            {f.file}
                            {!f.problem && <div className="caption tabular-nums">{f.columns.length} columns · {f.rows > f.kept ? `${f.kept} of ${f.rows}` : f.kept} {f.kept === 1 ? "row" : "rows"} kept</div>}
                            {!f.problem && table && !why && (() => {
                              const key = (c: string) => c.replace(/\s+/g, "").toUpperCase();
                              const extra = f.columns.filter((c) => !dataRead.tables[table].columns.some((w) => key(w) === key(c)));
                              return extra.length ? <div className="caption">Left out, not in the metadata: {extra.slice(0, 8).join(", ")}{extra.length > 8 ? ` and ${extra.length - 8} more` : ""}</div> : null;
                            })()}
                          </td>
                          <td>
                            {!f.problem && (
                              <select className="control-sm w-auto max-w-[16rem] font-mono text-[0.8125rem]" aria-label={`The table ${f.file} is the data of`} value={table} disabled={busy || !!working}
                                      onChange={(e) => setPairs((now) => ({ ...now, [f.file]: e.target.value }))}>
                                <option value="">(none)</option>
                                {Object.keys(dataRead.tables).map((t) => <option key={t} value={t}>{t}</option>)}
                              </select>
                            )}
                          </td>
                          <td>
                            {f.problem ? <Badge tone="error">Left out</Badge> : why ? <Badge tone="neutral">Not added</Badge>
                              : dataRead.tables[table].data ? <Badge tone="warning">Replaces its data</Badge> : <Badge tone="success">Will be its data</Badge>}
                            {why && <div className="mt-1 text-body-sm">{why}</div>}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
              <div className="flex flex-wrap items-center gap-3">
                <Button size="xs" variant="accent" disabled={busy || !!working || dataChosen.length === 0}
                        onClick={async () => {
                          setWorking("Adding the data…");
                          const done = await onAddData(dataFile, Object.fromEntries(dataChosen.map((f) => [f.file, pairs[f.file]])));
                          setWorking("");
                          if (done) closeData();
                        }}>
                  {dataChosen.length === 0 ? "Add the data" : `Add the data of ${dataChosen.length} ${dataChosen.length === 1 ? "table" : "tables"}`}
                </Button>
                <Button size="xs" variant="ghost" disabled={!!working} onClick={closeData}>Cancel</Button>
                <span className="caption">
                  {Object.keys(dataRead.tables).length === 0 ? "No target table has been added from its metadata yet: add the metadata first."
                    : dataChosen.length > 0 ? "Used once the model is retrained."
                    : dataRead.files.some((f) => !f.problem && pairs[f.file]) ? "Nothing here can be added yet: see the reason beside each file."
                    : "Choose the table each file is the data of."}
                </span>
              </div>
            </>
          )}
        </div>
      )}
      <div className="overflow-x-auto">
        <table className="data">
          <thead><tr><th scope="col">Target table</th><th scope="col">Columns</th><th scope="col">Saved mappings</th><th scope="col">Origin</th>
            <th scope="col">
              Repeating groups{" "}
              <Help label="About repeating groups">
                A source row can hold the same thing several times (ADR1-CITY, ADR2-CITY). Each set becomes a row of its own, but only in a
                table that holds several rows per parent, such as addresses per customer. Training learns this from each table's data, from a
                column the tables share (OLD_BP_NUM). Where the data has one row per parent only because it is a sample, choose here.
              </Help>
            </th>
            <th scope="col" /></tr></thead>
          <tbody>
            {found.tables.map((t) => (
              <tr key={t.table}>
                <td className="font-mono text-[0.8125rem]">{t.table}</td>
                <td className="tabular-nums">{t.columns}</td>
                <td className="tabular-nums">{t.mappings}</td>
                <td>
                  <Badge tone={t.origin === "uploaded" ? "info" : "neutral"}>{ORIGIN[t.origin]}</Badge>{" "}
                  {t.waiting && <Badge tone="warning">{t.waiting === "added" ? "Offered after retraining" : "Gone after retraining"}</Badge>}{" "}
                  {!t.data && <Badge tone="neutral">Names only, no data yet</Badge>}
                </td>
                <td>
                  <select className="control-sm w-auto" aria-label={`Repeating groups for ${t.table}`} disabled={busy}
                          value={t.repeats.set === null ? "" : t.repeats.set ? "yes" : "no"}
                          onChange={(e) => onRepeats(t.table, e.target.value === "" ? null : e.target.value === "yes")}>
                    <option value="">{t.repeats.learned === null ? "Data cannot tell: by names" : t.repeats.learned ? "Data: takes them" : "Data: takes none"}</option>
                    <option value="yes">Takes them</option>
                    <option value="no">Takes none</option>
                  </select>
                </td>
                <td className="text-right">
                  {t.origin === "uploaded" && t.waiting !== "removed" && (
                    <Button size="xs" variant="ghost" disabled={busy} title={t.mappings ? "Delete its saved mappings first" : undefined} onClick={() => onDelete(t.table)}>
                      Remove
                    </Button>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}

// Drafts: work in progress reviewers left on the server, with the files they uploaded. They stay until deleted.
/** What the service runs on, and how far along each source system is. */
function StatusView({ status, progress }: { status: ServiceStatus; progress: Progress[] }) {
  const label = "w-56 font-medium";
  return (
    <>
      <section className="card-base">
        <div className="flex flex-wrap items-center gap-3 border-b border-edge-subtle px-4 py-3">
          <h2 className="section-title">Model and services</h2>
          <span className="caption">As of when this page was opened.</span>
        </div>
        <div className="overflow-x-auto">
          <table className="data">
            <tbody>
              <tr>
                <td className={label}>Model in use</td>
                <td>Trained {status.trained || "at an unknown time"} on {status.tables} tables, {status.columns} columns <span className="caption ml-2 font-mono">{status.model_run}</span></td>
              </tr>
              <tr>
                <td className={label}>Waiting for a retrain</td>
                <td>{status.waiting.length ? status.waiting.join(", ") : "nothing"}</td>
              </tr>
              {status.services.map((s) => (
                <tr key={s.name}>
                  <td className={label}>{s.name}</td>
                  <td><Badge tone={s.state === "answers" ? "success" : s.state === "not set up" ? "neutral" : "error"} dot>{s.state}</Badge></td>
                </tr>
              ))}
              <tr>
                <td className={label}>Saving on the mapping page</td>
                <td>{status.saving ? "on" : "off"}</td>
              </tr>
              <tr>
                <td className={label}>Kept</td>
                <td>{status.mappings} mappings of {status.source_systems} source systems, {status.drafts} drafts</td>
              </tr>
            </tbody>
          </table>
        </div>
      </section>
      <section className="card-base">
        <div className="flex flex-wrap items-center gap-3 border-b border-edge-subtle px-4 py-3">
          <h2 className="section-title">Progress</h2>
          <Help label="About progress">
            Per source system and target table, from what has been saved: the last rule saved for a column stands, and a rejected one
            does not count as mapped. Columns nobody has saved a rule for are simply not mapped yet.
          </Help>
        </div>
        {progress.length === 0 ? (
          <p className="caption px-4 py-6">Nothing has been saved yet.</p>
        ) : (
          <div className="overflow-x-auto">
            <table className="data">
              <thead>
                <tr>
                  <th scope="col">Source system</th><th scope="col">Target table</th><th scope="col">Mapped</th><th scope="col">Approved</th>
                  <th scope="col">Waiting</th><th scope="col">Rejected</th><th scope="col">Mandatory, not filled</th>
                </tr>
              </thead>
              <tbody>
                {progress.map((p) => (
                  <tr key={p.source_system + " " + p.table} className={p.mandatory_unfilled.length ? "attention" : undefined}>
                    <td data-label="Source system">{p.source_system}</td>
                    <td data-label="Target table" className="ident font-medium">{p.table}</td>
                    <td data-label="Mapped" className="tabular-nums">
                      {p.mapped} <span className="caption">of {p.columns ?? "?"}</span>
                      {p.columns ? <progress className="ml-2 h-1.5 w-20 align-middle" max={p.columns} value={p.mapped} aria-label={`${p.mapped} of ${p.columns} columns mapped`} /> : null}
                    </td>
                    <td data-label="Approved" className="tabular-nums">{p.approved}</td>
                    <td data-label="Waiting" className="tabular-nums">{p.pending}</td>
                    <td data-label="Rejected" className="tabular-nums">{p.rejected}</td>
                    <td data-label="Mandatory, not filled" className="font-mono text-caption">{p.mandatory_unfilled.join(", ") || "—"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </>
  );
}

function Drafts({ found, busy, onDelete }: { found: DraftInfo[]; busy: boolean; onDelete: (id: number) => void }) {
  return (
    <section className="card-base">
      <div className="flex flex-wrap items-center gap-3 border-b border-edge-subtle px-4 py-3">
        <h2 className="section-title">Drafts</h2>
        <Help label="About drafts">
          Work on the mapping page is kept as a draft as it goes, with the files that were uploaded, so it can be gone on with after a
          reload or from another computer. Anyone who names the source system can open or delete its drafts. Nothing removes a draft
          but a person: delete those nobody needs.
        </Help>
        <span className="caption">{found.length ? `${found.length} kept, ${Math.round(found.reduce((n, d) => n + d.size, 0) / 1024)} KB of files` : ""}</span>
      </div>
      {found.length === 0 ? (
        <p className="caption px-4 py-6">No drafts are kept.</p>
      ) : (
        <div className="overflow-x-auto">
          <table className="data">
            <thead><tr><th scope="col">Source system</th><th scope="col">Files</th><th scope="col">Last changed</th><th scope="col" /></tr></thead>
            <tbody>
              {found.map((d) => (
                <tr key={d.id}>
                  <td>{d.source_system}</td><td>{d.files.join(" + ")}</td><td className="tabular-nums">{d.updated_at}</td>
                  <td className="text-right"><Button size="xs" variant="ghost" disabled={busy} onClick={() => onDelete(d.id)}>Delete</Button></td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}

// Source dictionaries: what each source object's columns are and which column refers to which of another object.
const ROLE_LABEL: [string, string][] = [
  ["column", "Technical name"], ["name", "Logical name"], ["key", "Key"], ["mandatory", "Mandatory"], ["datatype", "Datatype"], ["length", "Length"], ["refers", "Refers to"],
];
type Draft = { object: string; name: string; rows: DictionaryRow[] };
type KeptDictionary = { object: string; name: string; rows: DictionaryRow[]; copybook: string };
const asDictionary = (r: FieldRow): DictionaryRow => ({ ...r, key: "", mandatory: "", refers: "" });

function Dictionaries({ found, busy, onReadFiles, onReadFields, onKeep, onKeepMany, onDelete }: {
  found: Dictionary[]; busy: boolean;
  onReadFiles: (files: File[], roles?: Record<string, string>) => Promise<DictionaryFilesRead>;
  onReadFields: (files: File[], name: string) => Promise<FieldRow[]>;
  onKeep: (object: string, name: string, rows: DictionaryRow[]) => Promise<boolean>;
  onKeepMany: (kept: KeptDictionary[]) => Promise<boolean>; onDelete: (object: string) => void;
}) {
  const [draft, setDraft] = useState<Draft | null>(null);
  const [open, setOpen] = useState(false);
  const [files, setFiles] = useState<File[] | null>(null);
  const [got, setGot] = useState<DictionaryFilesRead | null>(null);
  const [objects, setObjects] = useState<Record<string, string>>({}); // file: the source object it is kept as
  const [off, setOff] = useState<Set<string>>(new Set()); // the files not to keep
  const [inside, setInside] = useState<Set<string>>(new Set()); // the files looked into
  const [working, setWorking] = useState("");
  const [problem, setProblem] = useState("");
  const [showHeadings, setShowHeadings] = useState(false);
  const [dragging, setDragging] = useState(false);
  const close = () => { setOpen(false); setFiles(null); setGot(null); setProblem(""); setShowHeadings(false); };
  const readFiles = async (chosen: File[], roles?: Record<string, string>) => {
    setFiles(chosen);
    setProblem("");
    setWorking("Reading the files…");
    try {
      const r = await onReadFiles(chosen, roles);
      setGot(r);
      if (!roles) { setObjects(Object.fromEntries(r.files.map((f) => [f.file, f.object]))); setOff(new Set()); setInside(new Set()); }
    } catch (e) {
      setProblem(sentence((e as Error).message));
      if (!roles) setGot(null);
    }
    setWorking("");
  };
  const named = (object: string) => found.find((d) => d.object === object)?.name ?? ""; // a dictionary replaced keeps its logical name
  const objectOf = (file: string) => (objects[file] ?? "").trim();
  const fit = got?.files.filter((f) => !f.problem) ?? [];
  const chosen = fit.filter((f) => !off.has(f.file) && objectOf(f.file));
  const notFound = ROLE_LABEL.filter(([role]) => !got?.roles[role]);
  const setRow = (i: number, change: Partial<DictionaryRow>) => setDraft((d) => d && { ...d, rows: d.rows.map((r, j) => (j === i ? { ...r, ...change } : r)) });
  // what a column may refer to: the columns of the other dictionaries
  const targets = found.filter((d) => d.object !== draft?.object).flatMap((d) => d.rows.map((r) => `${d.object}.${r.column}`));
  return (
    <section className="card-base">
      <div className="flex flex-wrap items-center gap-3 border-b border-edge-subtle px-4 py-3">
        <h2 className="section-title">Source dictionaries</h2>
        <Help label="About source dictionaries">
          A dictionary says what a source object's columns are. Upload them as they came, as CSV, Excel, PDF, Word or COBOL copybooks, several at once:
          the headings are read and you confirm which is the technical name, the logical name and so on before anything is kept. A document that
          describes its fields in sentences can be read by the model, for you to check. Then say, with Change, which column of another object a
          column refers to: files are only joined along those links. The datatype and length a dictionary declares are held against the target,
          and a column wider than its target is pointed out on its rule.
        </Help>
        <span className="flex-1" />
        <Button size="xs" variant={open ? "primary" : "outline"} aria-pressed={open} disabled={busy} icon={<Upload className="h-3.5 w-3.5" aria-hidden />}
                onClick={() => { if (open) close(); else { setOpen(true); setDraft(null); } }}>
          Upload dictionaries
        </Button>
      </div>
      {open && (
        <div className="space-y-3 border-b border-edge-subtle bg-surface-muted/40 px-4 py-3">
          <label
            onDragOver={(e) => { e.preventDefault(); setDragging(true); }} onDragLeave={() => setDragging(false)}
            onDrop={(e) => { e.preventDefault(); setDragging(false); const f = [...e.dataTransfer.files]; if (f.length && !working) void readFiles(f); }}
            className={cn("flex cursor-pointer flex-col items-center gap-1 rounded-lg border border-dashed px-4 py-4 text-center caption focus-within:ring-2 focus-within:ring-accent-500",
                          dragging ? "border-accent-500 bg-surface-card" : "border-edge")}>
            <Upload className="h-5 w-5" aria-hidden />
            <span className="text-body-sm font-medium text-neutral-800 dark:text-neutral-100">{files ? `${chosenNames(files)} · choose or drop others` : "Drop the dictionaries here: CSV, Excel, PDF, Word or copybooks, or a zip of them, or choose them"}</span>
            <span>One file per source object, named after it (CUSTMAST.pdf, CUSTMAST_metadata.xlsx). Nothing is kept until you keep them.</span>
            <input type="file" accept=".zip,.csv,.xlsx,.pdf,.docx,.cpy,.cbl,.cob" className="sr-only" aria-label="Dictionaries: CSV, Excel, PDF, Word or copybooks, or a zip of them"
                   disabled={busy || !!working} multiple onChange={(e) => { const f = [...(e.target.files ?? [])]; if (f.length) void readFiles(f); e.target.value = ""; }} />
          </label>
          {working && <p role="status" className="flex items-center gap-2 text-body-sm"><Loader2 className="h-4 w-4 animate-spin" aria-hidden />{working}</p>}
          {problem && <Alert tone="error" role="alert">{problem}</Alert>}
          {files && got && (
            <>
              {got.headings.length > 0 && (
                <div className="flex flex-wrap items-center gap-2 caption">
                  <span>{notFound.length === 0 ? `All ${ROLE_LABEL.length} headings were recognised.` : `Not found in the files: ${notFound.map(([, label]) => label.toLowerCase()).join(", ")}.`}</span>
                  <Button size="xs" variant="ghost" aria-expanded={showHeadings} onClick={() => setShowHeadings(!showHeadings)}>
                    {showHeadings ? "Hide the headings" : "Change which heading is which"}
                  </Button>
                </div>
              )}
              {showHeadings && got.headings.length > 0 && (
                <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5 caption">
                  {ROLE_LABEL.map(([role, label]) => (
                    <label key={role} className="flex items-center gap-1">
                      {label}
                      <select className="control-sm w-auto max-w-[14rem]" aria-label={`The heading that gives the ${label.toLowerCase()}`} value={got.roles[role] ?? ""} disabled={busy || !!working}
                              onChange={(e) => void readFiles(files, { ...got.roles, [role]: e.target.value })}>
                        <option value="">(not in the files)</option>
                        {got.headings.map((h) => <option key={h}>{h}</option>)}
                      </select>
                    </label>
                  ))}
                </div>
              )}
              <div className="overflow-x-auto">
                <table className="data">
                  <thead><tr><th scope="col" className="w-8" /><th scope="col">What happens</th><th scope="col">Source object</th><th scope="col" /></tr></thead>
                  <tbody>
                    {[...got.files].sort((a, b) => Number(!!b.problem) - Number(!!a.problem)).map((f) => (
                      <Fragment key={f.file}>
                        <tr className={f.problem ? "attention" : undefined}>
                          <td>{!f.problem && <input type="checkbox" aria-label={`Keep the dictionary of ${f.file}`} checked={!off.has(f.file)} onChange={() => setOff((now) => toggled(now, f.file))} />}</td>
                          <td>
                            {f.problem ? <Badge tone={f.prose ? "warning" : "error"}>{f.prose ? "No table of fields" : "Left out"}</Badge>
                              : off.has(f.file) ? <Badge tone="neutral">Not kept</Badge>
                              : found.some((d) => d.object === objectOf(f.file)) ? <Badge tone="warning">Will replace {objectOf(f.file)}</Badge> : <Badge tone="success">Will be kept</Badge>}
                          </td>
                          <td title={f.file}>
                            <input type="text" className="control-sm w-44 font-mono text-[0.8125rem]" aria-label={`Source object of ${f.file}`} value={objects[f.file] ?? ""}
                                   onChange={(e) => setObjects({ ...objects, [f.file]: e.target.value })} />
                            <div className="caption">
                              {f.file}{!f.problem && ` · ${f.rows.length} columns`}
                              {f.copybook !== undefined && ` · a COBOL copybook${f.labels ? `, ${f.labels} fields with named values` : ""}${(f.redefines ?? []).length ? `; not read, as redefinitions: ${f.redefines!.join(", ")}` : ""}`}
                            </div>
                          </td>
                          <td className="text-right">
                            {!f.problem && (
                              <Button size="xs" variant="ghost" aria-expanded={inside.has(f.file)} onClick={() => setInside((now) => toggled(now, f.file))}>
                                {inside.has(f.file) ? "Close" : "Look inside"}
                              </Button>
                            )}
                          </td>
                        </tr>
                        {f.problem && <tr className="attention"><td /><td colSpan={3} className="!pt-0 text-body-sm">{sentence(f.problem)}</td></tr>}
                        {f.prose && (
                          <tr><td /><td colSpan={3} className="!pt-0">
                            <ModelFields busy={busy} what={objectOf(f.file) || f.file} onRead={() => onReadFields(files, f.file)}
                                         onKeep={(rows) => onKeepMany([{ object: objectOf(f.file), name: named(objectOf(f.file)), rows: rows.map(asDictionary), copybook: "" }])} />
                          </td></tr>
                        )}
                        {inside.has(f.file) && (
                          <tr><td /><td colSpan={3}>
                            <ul className="space-y-1.5" aria-label={`Columns of ${f.file}`}>
                              {f.rows.map((r) => (
                                <li key={r.column} className="text-body-sm">
                                  <span className="font-mono text-[0.8125rem] font-medium">{r.column}</span>{" "}
                                  <span className="caption">{r.datatype}{r.length ? `(${r.length})` : ""}{r.key && " · key"}{r.mandatory && " · mandatory"}</span>
                                  {r.name && <> · {r.name}</>}
                                </li>
                              ))}
                            </ul>
                          </td></tr>
                        )}
                      </Fragment>
                    ))}
                  </tbody>
                </table>
              </div>
              <div className="flex flex-wrap items-center gap-3">
                <Button size="xs" variant="accent" disabled={busy || !!working || chosen.length === 0}
                        onClick={async () => {
                          if (await onKeepMany(chosen.map((f) => ({ object: objectOf(f.file), name: named(objectOf(f.file)), rows: f.rows, copybook: f.copybook ?? "" })))) close();
                        }}>
                  {chosen.length === 0 ? "Tick a dictionary to keep it" : `Keep ${chosen.length} ${chosen.length === 1 ? "dictionary" : "dictionaries"}`}
                </Button>
                <Button size="xs" variant="ghost" disabled={!!working} onClick={close}>Cancel</Button>
                <span className="caption">
                  {got.files.length - fit.length > 0 && `${got.files.length - fit.length} of ${got.files.length} files are left out. `}
                  A source object's name is letters, digits and underscores. Links to other objects are set afterwards, with Change.
                </span>
              </div>
            </>
          )}
        </div>
      )}
      {draft && (
        <div className="space-y-3 border-b border-edge-subtle bg-surface-muted/40 px-4 py-3">
          <div className="flex flex-wrap items-center gap-1.5">
            <strong className="text-body-sm">Changing <span className="font-mono">{draft.object}</span></strong>
            <span className="flex-1" />
            <input type="text" className="control-sm w-44" placeholder="called" aria-label="Logical name of the source object" value={draft.name} onChange={(e) => setDraft({ ...draft, name: e.target.value })} />
            <Button size="xs" variant="accent" disabled={busy || draft.rows.length === 0}
                    onClick={async () => { if (await onKeep(draft.object, draft.name.trim(), draft.rows)) setDraft(null); }}>
              Keep
            </Button>
            <Button size="xs" variant="ghost" onClick={() => setDraft(null)}>
              Cancel
            </Button>
          </div>
          {draft.rows.length === 0 ? (
            <p className="caption">No row names a column: choose the heading that holds the technical names.</p>
          ) : (
            <div className="max-h-[22rem] overflow-auto">
              <table className="data">
                <thead>
                  <tr>
                    <th scope="col">Column</th>
                    <th scope="col">Logical name</th>
                    <th scope="col">Key</th>
                    <th scope="col">Mandatory</th>
                    <th scope="col">Declared</th>
                    <th scope="col">Refers to</th>
                  </tr>
                </thead>
                <tbody>
                  {draft.rows.map((r, i) => (
                    <tr key={r.column}>
                      <td className="font-mono text-[0.8125rem]">{r.column}</td>
                      <td><input type="text" className="control-sm w-44" aria-label={`Logical name of ${r.column}`} value={r.name} onChange={(e) => setRow(i, { name: e.target.value })} /></td>
                      <td><input type="checkbox" aria-label={`${r.column} is part of the key`} checked={r.key !== ""} onChange={(e) => setRow(i, { key: e.target.checked ? "Y" : "" })} /></td>
                      <td><input type="checkbox" aria-label={`${r.column} is mandatory`} checked={r.mandatory !== ""} onChange={(e) => setRow(i, { mandatory: e.target.checked ? "Y" : "" })} /></td>
                      <td className="caption">{r.datatype}{r.length ? `(${r.length})` : ""}</td>
                      <td>
                        <select className="control-sm w-auto max-w-[18rem] font-mono text-[0.8125rem]" aria-label={`What ${r.column} refers to`} value={r.refers} onChange={(e) => setRow(i, { refers: e.target.value })}>
                          <option value="">—</option>
                          {[...new Set([r.refers, ...targets])].filter(Boolean).map((t) => <option key={t}>{t}</option>)}
                        </select>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}
      <div className="overflow-x-auto">
        <table className="data">
          <thead>
            <tr>
              <th scope="col">Source object</th>
              <th scope="col">Columns</th>
              <th scope="col">Key</th>
              <th scope="col">Refers to</th>
              <th scope="col">Origin</th>
              <th scope="col" />
            </tr>
          </thead>
          <tbody>
            {found.map((d) => (
              <tr key={d.object}>
                <td>
                  <span className="font-mono text-[0.8125rem]">{d.object}</span>
                  {d.name && <span className="caption"> · {d.name}</span>}
                </td>
                <td className="tabular-nums">{d.columns}</td>
                <td className="font-mono text-[0.8125rem]">{d.key.join(", ") || "—"}</td>
                <td className="font-mono text-[0.8125rem]">{Object.entries(d.refers).map(([c, to]) => `${c} → ${to}`).join("; ") || "—"}</td>
                <td><Badge tone={d.origin === "admin" ? "info" : "neutral"}>{d.origin === "admin" ? "Uploaded" : "From the repository"}</Badge></td>
                <td className="whitespace-nowrap text-right">
                  <Button size="xs" variant="ghost" disabled={busy} onClick={() => { setDraft({ object: d.object, name: d.name, rows: d.rows }); close(); }}>
                    Change
                  </Button>
                  {d.origin === "admin" && (
                    <Button size="xs" variant="ghost" disabled={busy} onClick={() => onDelete(d.object)}>
                      Remove
                    </Button>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}

// Examples for the rule builder: what an instruction in words should turn into, for one target table.
function Examples({ tables, found, busy, onAdd, onDelete }: {
  tables: TargetTable[]; found: RuleExamples; busy: boolean;
  onAdd: (table: string, instruction: string, answer: RuleAnswer) => Promise<boolean>; onDelete: (id: number) => void;
}) {
  const [table, setTable] = useState(tables[0]?.table ?? "");
  const [said, setSaid] = useState("");
  const [target, setTarget] = useState("");
  const [rule, setRule] = useState("constant");
  const [sources, setSources] = useState("");
  const [params, setParams] = useState("");
  const [problem, setProblem] = useState("");
  const targets = (tables.find((t) => t.table === table)?.targets ?? []).map((t) => t.split(".").slice(1).join("."));
  const mine = found.examples.filter((e) => e.table === table);
  const full = mine.length >= found.max;
  const add = async (e: FormEvent) => {
    e.preventDefault();
    let read: Params = {};
    try {
      read = params.trim() ? JSON.parse(params) : {};
    } catch {
      return setProblem('The parameters must be written like {"value": "7"}.');
    }
    setProblem("");
    const answer = { target: target || targets[0], rule, sources: sources.split(",").map((c) => c.trim()).filter(Boolean), params: read };
    if (await onAdd(table, said, answer)) {
      setSaid("");
      setSources("");
      setParams("");
    }
  };
  return (
    <section className="card-base">
      <div className="flex flex-wrap items-center gap-3 border-b border-edge-subtle px-4 py-3">
        <h2 className="section-title">Rule builder examples</h2>
        <Help label="About rule builder examples">
          The rule builder turns an instruction written in words into a rule. Where it gets a kind of instruction wrong for a table,
          give it an example: the instruction, and the rule it should have given. A table has at most {found.max}: every example
          lengthens what the model reads for each instruction.
        </Help>
        <span className="flex-1" />
        <select className="control-sm w-auto" aria-label="Target table of the examples" value={table} onChange={(e) => { setTable(e.target.value); setTarget(""); }}>
          {tables.map((t) => (
            <option key={t.table} value={t.table}>
              {t.table} ({found.examples.filter((e) => e.table === t.table).length})
            </option>
          ))}
        </select>
      </div>
      {mine.length > 0 && (
        <div className="overflow-x-auto">
          <table className="data">
            <thead>
              <tr>
                <th scope="col">Instruction</th>
                <th scope="col">Rule it should give</th>
                <th scope="col" />
              </tr>
            </thead>
            <tbody>
              {mine.map((e) => (
                <tr key={e.id}>
                  <td>{e.instruction}</td>
                  <td>
                    <span className="font-mono text-[0.8125rem]">{e.answer.target}</span>{" "}
                    {e.answer.rule === "unsupported" ? "cannot be done by a rule" : `from ${describe({ ...e.answer, params: { ...e.answer.params, ...(e.answer.then?.length ? { then: JSON.stringify(e.answer.then) } : {}) } })}`}
                  </td>
                  <td className="text-right">
                    <Button size="xs" variant="ghost" disabled={busy} onClick={() => onDelete(e.id)}>
                      Remove
                    </Button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      <form className="flex flex-wrap items-center gap-1.5 px-4 py-3" onSubmit={add}>
        <input type="text" className="control-sm min-w-[16rem] flex-1" placeholder="Instruction, as a reviewer would write it" aria-label="Instruction of the new example"
               value={said} onChange={(e) => setSaid(e.target.value)} />
        <select className="control-sm w-auto font-mono text-[0.8125rem]" aria-label="Target column of the new example" value={target || targets[0] || ""} onChange={(e) => setTarget(e.target.value)}>
          {targets.map((t) => (
            <option key={t}>{t}</option>
          ))}
        </select>
        <select className="control-sm w-auto" aria-label="Rule of the new example" value={rule} onChange={(e) => setRule(e.target.value)}>
          {[...Object.entries(RULE_LABEL), ["unsupported", "Cannot be done by a rule"]].map(([r, label]) => (
            <option key={r} value={r}>
              {label}
            </option>
          ))}
        </select>
        <input type="text" className="control-sm w-40 font-mono text-[0.8125rem]" placeholder="source columns" aria-label="Source columns of the new example, separated by commas"
               value={sources} onChange={(e) => setSources(e.target.value)} />
        <input type="text" className="control-sm w-48 font-mono text-[0.8125rem]" placeholder='{"value": "7"}' aria-label="Parameters of the new example"
               value={params} onChange={(e) => setParams(e.target.value)} />
        <Button size="xs" type="submit" disabled={busy || full || !said.trim() || targets.length === 0}>
          Add
        </Button>
        {(problem || full) && <span className="caption">{problem || `This table has its ${found.max} examples: remove one to add another.`}</span>}
      </form>
    </section>
  );
}

function Glossary({ entries, busy, onSet, onReset }: {
  entries: GlossaryEntry[]; busy: boolean; onSet: (short: string, full: string) => void; onReset: (short: string) => void;
}) {
  const [draft, setDraft] = useState<Record<string, string>>({});
  const [short, setShort] = useState("");
  const [full, setFull] = useState("");
  const forget = (key: string) => setDraft(({ [key]: _, ...rest }) => rest);
  return (
    <section className="card-base">
      <div className="flex flex-wrap items-center gap-3 border-b border-edge-subtle px-4 py-3">
        <h2 className="section-title">Glossary</h2>
        <Help label="About the glossary">
          Short forms are written out before column names are compared, so DCMNT_TYPE and DOC_TYPE both read "document type". The
          entries come from the data dictionaries in the repository; a guess is what was left over in a name and may be wrong. A
          change here applies to every suggestion at once, with no retraining, and stays until it is reset.
        </Help>
        <span className="flex-1" />
        <form className="flex flex-wrap items-center gap-1.5" onSubmit={(e) => { e.preventDefault(); onSet(short, full); setShort(""); setFull(""); }}>
          <input type="text" className="control-sm w-24 font-mono" placeholder="short" aria-label="New short form" value={short} onChange={(e) => setShort(e.target.value)} />
          <input type="text" className="control-sm w-44" placeholder="stands for" aria-label="What the new short form stands for" value={full} onChange={(e) => setFull(e.target.value)} />
          <Button size="xs" type="submit" disabled={busy || !short.trim() || !full.trim()}>
            Add
          </Button>
        </form>
      </div>
      <div className="overflow-x-auto">
        <table className="data">
          <thead>
            <tr>
              <th scope="col">Short form</th>
              <th scope="col">Stands for</th>
              <th scope="col">Origin</th>
              <th scope="col" />
            </tr>
          </thead>
          <tbody>
            {entries.map((e) => {
              const text = draft[e.short] ?? e.full;
              return (
                <tr key={e.short} className={e.full ? undefined : "opacity-60"}>
                  <td data-label="Short form" className="ident font-medium">{e.short}</td>
                  <td data-label="Stands for">
                    <input type="text" className="control-sm w-56" aria-label={`What ${e.short} stands for`} placeholder="switched off" value={text}
                           onChange={(ev) => setDraft({ ...draft, [e.short]: ev.target.value })} />
                  </td>
                  <td data-label="Origin">
                    <span className="inline-flex flex-wrap items-center gap-1.5">
                      <Badge tone={ORIGIN[e.origin]?.tone ?? "neutral"}>{ORIGIN[e.origin]?.label ?? e.origin}</Badge>
                      {e.edited && e.origin !== "admin" && <Badge tone="info">{e.full ? "Changed" : "Switched off"}</Badge>}
                    </span>
                  </td>
                  <td>
                    <div className="flex items-center justify-end gap-1">
                      {text.trim() !== e.full && (
                        <Button size="xs" variant="primary" disabled={busy} onClick={() => { onSet(e.short, text); forget(e.short); }}>
                          Save
                        </Button>
                      )}
                      {e.full && (
                        <Button size="xs" variant="ghost" disabled={busy} aria-label={`Switch off ${e.short}`} onClick={() => { onSet(e.short, ""); forget(e.short); }}>
                          Switch off
                        </Button>
                      )}
                      {e.edited && (
                        <Button size="xs" variant="ghost" disabled={busy} aria-label={`Reset ${e.short}`} onClick={() => { onReset(e.short); forget(e.short); }}>
                          {e.origin === "admin" ? "Remove" : "Reset"}
                        </Button>
                      )}
                    </div>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </section>
  );
}

/** What tables and columns are called in words, on the source and the target side: scored when a file is matched. */
function Names({ names, busy, onSet, onImport, onRetrain }: {
  names: LogicalNames; busy: boolean; onSet: (side: "source" | "target", table: string, column: string, name: string | null) => void;
  onImport: (file: File) => void; onRetrain: () => void;
}) {
  const [side, setSide] = useState<"source" | "target">("target");
  const [table, setTable] = useState("");
  const [draft, setDraft] = useState<Record<string, string>>({});
  const picker = useRef<HTMLInputElement>(null);
  const tables = names[side];
  const named = (t: (typeof tables)[number]) => t.name !== "" || t.columns.some((c) => c.name !== "");
  // opens on a table that has names: most tables of a new schema have none yet
  const shown = tables.find((t) => t.table === table) ?? tables.find(named) ?? tables[0];
  const quoted = (v: string) => (/[",\n]/.test(v) ? `"${v.replace(/"/g, '""')}"` : v);
  const exportAll = () => {
    const lines = (["target", "source"] as const).flatMap((s) =>
      names[s].flatMap((t) => [{ column: "", name: t.name }, ...t.columns].map((c) => [s, t.table, c.column, c.name].map(quoted).join(","))));
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([["side,table,column,name", ...lines].join("\n") + "\n"], { type: "text/csv" }));
    a.download = "logical_names.csv";
    a.click();
    URL.revokeObjectURL(a.href);
  };
  const rows = shown ? [{ column: "", name: shown.name, origin: shown.origin }, ...shown.columns] : [];
  const key = (column: string) => `${side}/${shown?.table}/${column}`;
  return (
    <section className="card-base">
      <div className="flex flex-wrap items-center gap-3 border-b border-edge-subtle px-4 py-3">
        <h2 className="section-title">Logical names</h2>
        <Help label="About logical names">
          What a table or a column is called in words. When a file is matched, the names on the source side are compared with those
          on the target side, by meaning, and that counts in the score beside the technical names and the values. A column without
          a name on either side is scored without it. A change counts once the models are retrained.
        </Help>
        {names.pending && (
          <>
            <Badge tone="warning">Changes wait for a retrain</Badge>
            <Button size="xs" variant="primary" disabled={busy} icon={<RefreshCw className="h-3.5 w-3.5" aria-hidden />} onClick={onRetrain}>
              Retrain now
            </Button>
          </>
        )}
        <span className="flex-1" />
        <Button size="xs" variant="ghost" icon={<Download className="h-3.5 w-3.5" aria-hidden />} onClick={exportAll} title="Every logical name, both sides, as a CSV">
          Export
        </Button>
        <Button size="xs" variant="ghost" disabled={busy} icon={<Upload className="h-3.5 w-3.5" aria-hidden />} onClick={() => picker.current?.click()}
                title="A CSV with the columns side, table, column, name: as exported, with the names filled in">
          Import
        </Button>
        <input ref={picker} type="file" accept=".csv,text/csv" hidden aria-label="Logical names file to import"
               onChange={(e) => { const f = e.target.files?.[0]; if (f) onImport(f); e.target.value = ""; }} />
        <Segmented label="Side" value={side} onChange={(v) => { setSide(v); setTable(""); }} options={[{ value: "target", label: "Target" }, { value: "source", label: "Source" }]} />
        <select className="control-sm w-auto" aria-label={side === "target" ? "Target table" : "Source object"} value={shown?.table ?? ""} onChange={(e) => setTable(e.target.value)}>
          {tables.map((t) => (
            <option key={t.table} value={t.table}>{t.table}{named(t) ? "" : " (no names)"}</option>
          ))}
        </select>
      </div>
      {!shown ? (
        <p className="caption p-4">{side === "source" ? "No source dictionary is in the repository's dictionaries folder." : "No target table."}</p>
      ) : (
        <div className="overflow-x-auto">
          <table className="data">
            <thead>
              <tr>
                <th scope="col">{side === "target" ? "Table / column" : "Object / column"}</th>
                <th scope="col">Logical name</th>
                <th scope="col">From</th>
                <th scope="col" />
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => {
                const text = draft[key(r.column)] ?? r.name;
                const forget = () => setDraft(({ [key(r.column)]: _, ...rest }) => rest);
                return (
                  <tr key={key(r.column)}>
                    <td data-label="Name" className="ident font-medium">{r.column || <>{shown.table} <span className="caption font-normal">(the {side === "target" ? "table" : "object"})</span></>}</td>
                    <td data-label="Logical name">
                      <input type="text" className="control-sm w-72" maxLength={120} aria-label={`Logical name of ${r.column || shown.table}`} placeholder="none" value={text}
                             onChange={(e) => setDraft({ ...draft, [key(r.column)]: e.target.value })} />
                    </td>
                    <td data-label="From">
                      <Badge tone={r.origin === "admin" ? "info" : "neutral"}>{r.origin === "admin" ? "Changed here" : "The files"}</Badge>
                    </td>
                    <td>
                      <div className="flex items-center justify-end gap-1">
                        {text.trim() !== r.name && (
                          <Button size="xs" variant="primary" disabled={busy} onClick={() => { onSet(side, shown.table, r.column, text); forget(); }}>
                            Save
                          </Button>
                        )}
                        {r.origin === "admin" && (
                          <Button size="xs" variant="ghost" disabled={busy} aria-label={`Reset the logical name of ${r.column || shown.table}`} onClick={() => { onSet(side, shown.table, r.column, null); forget(); }}>
                            Reset
                          </Button>
                        )}
                      </div>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}

const short = (column: string) => column.split(".").slice(1).join(".");
const written = (groups: Family[]) => groups.map((g) => `${g.what}: ${g.columns.map(short).join(", ")}`).join("\n");

/** Per table: the columns that could be taken for one another, one family per line. The model proposes; an admin confirms. */
function FamiliesPanel({ tables, found, busy, token, onSave }: { tables: TargetTable[]; found: Families; busy: boolean; token: string; onSave: (table: string, groups: Family[]) => void }) {
  const [table, setTable] = useState(tables[0]?.table ?? "");
  const [text, setText] = useState("");
  const [asking, setAsking] = useState(false);
  const [problem, setProblem] = useState("");
  useEffect(() => setText(written(found.families[table] ?? [])), [table, found]);
  const ask = async () => {
    setAsking(true);
    setProblem("");
    try {
      const { id } = await proposeFamilies(token, table);
      for (;;) {
        await new Promise((r) => setTimeout(r, 2000));
        const got = await getProposed(id);
        if (!got.done) continue;
        if (got.problem) setProblem(got.problem);
        else setText(written(got.groups));
        break;
      }
    } catch (e) {
      setProblem((e as Error).message);
    }
    setAsking(false);
  };
  const groups = text.split("\n").filter((line) => line.trim()).map((line) => {
    const at = line.lastIndexOf(":");
    return { what: line.slice(0, Math.max(at, 0)).trim(), columns: line.slice(at + 1).split(",").map((c) => c.trim()).filter(Boolean) };
  });
  return (
    <section className="card-base">
      <div className="flex flex-wrap items-center gap-3 border-b border-edge-subtle px-4 py-3">
        <h2 className="section-title">Lookalike columns</h2>
        <Help label="About lookalike columns">
          Columns of a target table that could be taken for one another: several amounts, several identifiers, several flags. Where a source
          column's name says nothing, the proposal first decides that it is one of a family, then which, from what each member is like. One
          family per line: a few words, a colon, the columns. Dates are left out. Used from the next training on.
        </Help>
        <span className="flex-1" />
        <select className="control-sm w-auto" aria-label="Target table of the lookalike columns" value={table} onChange={(e) => setTable(e.target.value)}>
          {tables.map((t) => (
            <option key={t.table} value={t.table}>
              {t.table} ({(found.families[t.table] ?? []).length})
            </option>
          ))}
        </select>
      </div>
      <div className="flex flex-col gap-2 px-4 py-3">
        <textarea className="control-sm min-h-[8rem] font-mono text-[0.8125rem]" aria-label={`Lookalike columns of ${table}, one family per line`}
                  placeholder="amounts of money: AMT_A, AMT_B" value={text} onChange={(e) => setText(e.target.value)} />
        <div className="flex flex-wrap items-center gap-1.5">
          {found.model && (
            <Button size="xs" variant="ghost" disabled={busy || asking || !table} onClick={() => void ask()}>
              {asking ? "Asking the model…" : "Ask the model"}
            </Button>
          )}
          <Button size="xs" disabled={busy || asking || !table || text === written(found.families[table] ?? [])} onClick={() => onSave(table, groups)}>
            Confirm
          </Button>
          <span className="caption">{problem || "What the model proposes is from names and descriptions only: check it before confirming."}</span>
        </div>
      </div>
    </section>
  );
}

// What the bench says of each value model, so the choice is made knowing it (ML_NOTES.md, 2026-10-08).
const VALUE_MODEL_NOTE: Record<string, string> = {
  linear: "Counts of one to three characters in a row, into a linear classifier. On the bench: 2,454 of 2,484 columns right, 18 columns with no target placed.",
  cnn: "A neural network that reads a value's characters in order, with filters over two to five characters. On the bench, five starts: 2,445 to 2,453 right, 20 to 26 columns with no target placed. Slower to train.",
};

/** Which model reads single values. The linear one is the default; the CNN is there to be tried. */
function ValueModelPanel({ found, busy, onSet }: { found: ValueModels; busy: boolean; onSet: (kind: string) => void }) {
  return (
    <section className="card-base">
      <div className="flex flex-wrap items-center gap-3 border-b border-edge-subtle px-4 py-3">
        <h2 className="section-title">Value model</h2>
        <Help label="About the value model">
          Each value of a source column is read by this model, which says which target column it looks like; the values of a column
          then vote. It is one of the signals behind a suggestion, beside the column name and the logical names. The choice is used
          from the next training on.
        </Help>
        <span className="flex-1" />
        <span className="caption">In use: {found.models.find((m) => m.kind === found.in_use)?.name ?? found.in_use}</span>
      </div>
      <fieldset className="space-y-3 px-4 py-3" disabled={busy}>
        <legend className="sr-only">The value model to train next</legend>
        {found.models.map((m) => (
          <label key={m.kind} className={cn("flex items-start gap-2.5", !m.available && "opacity-60")}>
            <input type="radio" name="value-model" className="mt-1" checked={found.chosen === m.kind} disabled={!m.available} onChange={() => onSet(m.kind)} />
            <span>
              <span className="font-medium">{m.name}</span>{m.kind === "linear" && <span className="caption"> · the default</span>}
              <span className="caption block">{VALUE_MODEL_NOTE[m.kind]}</span>
              {!m.available && <span className="mt-1 block text-body-sm">Not available here: PyTorch is not installed on this server.</span>}
            </span>
          </label>
        ))}
      </fieldset>
    </section>
  );
}

/** The hand-set weights and thresholds: each with its default and the value in force; a changed set is scored on the
 * bench, shown beside the set in force, and applied by the admin. Every set is kept, so any can be put back. */
function WeightsPanel({ found, busy, onPropose, onApply, onExport }: {
  found: Weights; busy: boolean;
  onPropose: (weights: Record<string, number>, note: string) => void; onApply: (setId: number | null) => void; onExport: () => void;
}) {
  const [draft, setDraft] = useState<Record<string, string>>({});
  const [note, setNote] = useState("");
  const upload = useRef<HTMLInputElement>(null);
  const inForce = found.in_force.weights;
  const changed = Object.fromEntries(Object.entries(draft).filter(([k, v]) => v.trim() !== "" && Number(v) !== inForce[k]).map(([k, v]) => [k, Number(v)]));
  const bad = Object.entries(changed).filter(([k, v]) => !Number.isFinite(v) || v < found.specs[k].min || v > found.specs[k].max).map(([k]) => k);
  const groups = [...new Set(Object.values(found.specs).map((s) => s.group))];
  const short = (k: string) => k.split(".")[1];
  const figures = (f?: Figures) => (f ? Object.entries(f).map(([set, x]) => `${set}: ${x.right} of ${x["with a target"]} right`).join(" · ") : "");
  return (
    <section className="card-base">
      <div className="flex flex-wrap items-center gap-3 border-b border-edge-subtle px-4 py-3">
        <h2 className="section-title">Weights and thresholds</h2>
        <Help label="About weights">
          The numbers that decide how much each signal counts (the column name, the values, the logical names, what values say, a
          source system's memory) and from when a column is placed. They are set by hand and checked on the bench, not learned; the
          learned weights are the value models, made at each retrain. Change one or more, score the set (a few minutes: the bench reads
          CUSTMAST against the BaNCS tables), compare it with the set in force, and apply it if it is better. Every set is kept.
        </Help>
        <span className="flex-1" />
        <span className="caption">In force: {found.in_force.set === null ? "the defaults" : `set ${found.in_force.set}`}</span>
        <Button size="xs" variant="ghost" icon={<Download className="h-3.5 w-3.5" aria-hidden />} onClick={onExport}>Download</Button>
        <input ref={upload} type="file" accept=".json" className="sr-only" aria-label="A set of weights to score"
               onChange={async (e) => {
                 const f = e.target.files?.[0];
                 e.target.value = "";
                 if (!f) return;
                 try {
                   const got = JSON.parse(await f.text());
                   onPropose(got.weights ?? got, `uploaded from ${f.name}`);
                 } catch {
                   window.alert(`${f.name} is not a weights file (JSON).`);
                 }
               }} />
        <Button size="xs" variant="ghost" icon={<Upload className="h-3.5 w-3.5" aria-hidden />} disabled={busy} onClick={() => upload.current?.click()}>Upload</Button>
      </div>
      <div className="overflow-x-auto">
        <table className="data">
          <thead><tr><th scope="col">Weight</th><th scope="col">What it does</th><th scope="col">Default</th><th scope="col">In force</th><th scope="col">New</th></tr></thead>
          <tbody>
            {groups.map((g) => [
              <tr key={g}><td colSpan={5} className="label pt-4">{g}</td></tr>,
              ...Object.entries(found.specs).filter(([, s]) => s.group === g).map(([k, s]) => (
                <tr key={k}>
                  <td className="font-mono text-[0.8125rem]" title={k}>{short(k)}</td>
                  <td className="caption max-w-md">{s.what}</td>
                  <td className="tabular-nums">{s.value}</td>
                  <td className={cn("tabular-nums", inForce[k] !== s.value && "font-semibold")}>{inForce[k]}</td>
                  <td>
                    <input type="text" inputMode="decimal" className={cn("control-sm w-20 tabular-nums", bad.includes(k) && "border-error-500")} aria-label={`New value of ${k}`}
                           placeholder={String(inForce[k])} value={draft[k] ?? ""} disabled={busy}
                           onChange={(e) => setDraft((d) => ({ ...d, [k]: e.target.value }))} />
                  </td>
                </tr>
              )),
            ])}
          </tbody>
        </table>
      </div>
      <div className="flex flex-wrap items-center gap-2 border-t border-edge-subtle px-4 py-3">
        <input type="text" className="control-sm min-w-0 flex-1" placeholder="What this set is for (optional)" aria-label="Note on the set" value={note} maxLength={200}
               onChange={(e) => setNote(e.target.value)} />
        <Button size="xs" variant="accent" disabled={busy || Object.keys(changed).length === 0 || bad.length > 0}
                onClick={() => { onPropose({ ...Object.fromEntries(Object.entries(inForce).filter(([k]) => inForce[k] !== found.defaults[k])), ...changed }, note); setDraft({}); setNote(""); }}>
          {bad.length ? `Out of bounds: ${bad.map(short).join(", ")}` : Object.keys(changed).length ? `Score ${Object.keys(changed).length} changed` : "Change a value to score a set"}
        </Button>
      </div>
      {found.sets.length > 0 && (
        <div className="border-t border-edge-subtle px-4 py-3">
          <h3 className="label mb-2">Sets</h3>
          <ul className="m-0 list-none space-y-2 p-0">
            {found.sets.map((s) => (
              <li key={s.id} className={cn("rounded-lg border p-2.5", found.in_force.set === s.id ? "border-accent-500" : "border-edge")}>
                <div className="flex flex-wrap items-center gap-2">
                  <strong className="text-body-sm">Set {s.id}</strong>
                  <span className="caption">{s.created_at.slice(0, 16)}{s.note && ` · ${s.note}`}</span>
                  <Badge tone={s.status === "scored" ? "success" : s.status === "failed" ? "error" : "info"} dot>{s.status === "scoring" ? "scoring on the bench…" : s.status}</Badge>
                  {found.in_force.set === s.id && <Badge tone="info">in force</Badge>}
                  <span className="flex-1" />
                  {s.status === "scored" && found.in_force.set !== s.id && (
                    <Button size="xs" variant="outline" disabled={busy} onClick={() => onApply(s.id)}>{s.applied_at ? "Put back" : "Apply"}</Button>
                  )}
                </div>
                <div className="caption mt-1 font-mono text-[0.75rem]">
                  {Object.keys(s.weights).length ? Object.entries(s.weights).map(([k, v]) => `${short(k)} ${found.defaults[k]} → ${v}`).join(", ") : "the defaults"}
                </div>
                {s.bench?.error && <div className="mt-1 text-body-sm text-error-700 dark:text-error-300">The bench failed: {s.bench.error}</div>}
                {s.bench?.["this set"] && (
                  <div className="mt-1 caption">
                    <div>This set: {figures(s.bench["this set"])}</div>
                    <div>The set in force then: {figures(s.bench["in force"])}</div>
                  </div>
                )}
              </li>
            ))}
          </ul>
          {found.in_force.set !== null && (
            <Button size="xs" variant="ghost" className="mt-2" disabled={busy} onClick={() => onApply(null)}>Put the defaults back</Button>
          )}
        </div>
      )}
    </section>
  );
}

/** Per table: the confidence from which an unchanged suggestion is approved on save. */
function Thresholds({ tables, waiting, busy, onSet }: { tables: TargetTable[]; waiting: Mapping[]; busy: boolean; onSet: (table: string, value: number | null) => void }) {
  // of the suggestions now waiting for a table (saved unchanged, with a confidence), how many a level would have approved
  const scores = (table: string) => waiting.filter((m) => m.target.startsWith(table + ".") && m.confidence != null).map((m) => m.confidence!);
  const [draft, setDraft] = useState<Record<string, string>>({});
  const shown = (t: TargetTable) => draft[t.table] ?? (t.auto_approve == null ? "" : String(Math.round(t.auto_approve * 100)));
  const parsed = (text: string) => (text.trim() === "" ? null : Number(text) / 100);
  const valid = (text: string) => text.trim() === "" || (Number.isFinite(Number(text)) && Number(text) >= 0 && Number(text) <= 100);
  return (
    <section className="card-base">
      <div className="flex items-center gap-3 border-b border-edge-subtle px-4 py-3">
        <h2 className="section-title">Automatic approval</h2>
        <Help label="About automatic approval">
          A suggestion saved unchanged at or above its table's level is approved at once and listed as auto-approved for you to
          spot-check. Leave a level empty to switch automatic approval off for that table.
        </Help>
      </div>
      <div className="grid gap-x-8 gap-y-2 p-4 xl:grid-cols-2">
        {tables.map((t) => {
          const text = shown(t);
          const changed = valid(text) && parsed(text) !== (t.auto_approve ?? null);
          return (
            <div key={t.table} className="flex items-center gap-2">
              <span className="ident min-w-0 flex-1 truncate">{t.table}</span>
              {scores(t.table).length > 0 && valid(text) && parsed(text) !== null && (
                <span className="caption whitespace-nowrap" title="Of the unchanged suggestions waiting now, how many score at or above this level. One resting on the name or the values alone still waits.">
                  {scores(t.table).filter((c) => c >= parsed(text)!).length} of {scores(t.table).length} waiting reach it
                </span>
              )}
              <input
                type="number" className="control-sm w-20 text-right tabular-nums" min={0} max={100} step={5} inputMode="numeric" placeholder="off"
                aria-label={`Automatic approval level for ${t.table}, percent`}
                aria-invalid={!valid(text)}
                value={text}
                onChange={(e) => setDraft({ ...draft, [t.table]: e.target.value })}
              />
              <span className="caption w-3">%</span>
              <Button size="xs" disabled={busy || !changed} onClick={() => { onSet(t.table, parsed(text)); setDraft(({ [t.table]: _, ...rest }) => rest); }}>
                Set
              </Button>
            </div>
          );
        })}
      </div>
    </section>
  );
}

export default function Review({ part, enabled, visible, tables, onTables }: Props) {
  // ponytail: the token lives in memory only, so a page reload signs the admin out
  const [token, setToken] = useState("");
  const [password, setPassword] = useState("");
  const [rows, setRows] = useState<Mapping[]>([]);
  const [values, setValues] = useState<ValueMapping[]>([]);
  const [shapes, setShapes] = useState<StoredStructure[]>([]);
  const [systems, setSystems] = useState<SourceSystem[]>([]);
  const [glossary, setGlossary] = useState<GlossaryEntry[]>([]);
  const [names, setNames] = useState<LogicalNames | null>(null);
  const [examples, setExamples] = useState<RuleExamples | null>(null);
  const [families, setFamiliesFound] = useState<Families | null>(null);
  const [valueModel, setValueModelFound] = useState<ValueModels | null>(null);
  const [weightsFound, setWeightsFound] = useState<Weights | null>(null);
  // a set is scored in the background: look again until none is scoring
  const scoring = !!weightsFound?.sets.some((s) => s.status === "scoring");
  useEffect(() => {
    if (!scoring || !token) return;
    const timer = setInterval(() => void getWeights(token).then(setWeightsFound).catch(() => undefined), 10000);
    return () => clearInterval(timer);
  }, [scoring, token]);
  const [dictionaries, setDictionaries] = useState<Dictionary[]>([]);
  const [changes, setChanges] = useState<Changes | null>(null);
  const [targets, setTargets] = useState<Targets | null>(null);
  const [drafts, setDrafts] = useState<DraftInfo[]>([]);
  const [status, setStatus] = useState<ServiceStatus | null>(null);
  const [progress, setProgress] = useState<Progress[]>([]);
  const [note, setNote] = useState<Note>({ kind: "", text: "" });
  const [busy, setBusy] = useState(false);
  const [tab, setTab] = useState<"review" | "changes" | "status">("review");
  const [filter, setFilter] = useState<Filter>("pending"); // one for the whole queue
  const [panel, setPanel] = useState<PanelId>("tables");
  const [waiting, setWaiting] = useState<string[]>([]); // what counts only once the model is retrained
  const [system, setSystem] = useState(""); // "" = every source system

  const fail = (e: unknown) => {
    const text = (e as Error).message;
    if (text === "admin sign-in required") {
      setToken("");
      setNote({ kind: "error", text: "Your session has ended. Sign in again." });
    } else setNote({ kind: "error", text });
  };

  // Only the answer to the last question counts: one asked before a retrain can come back after one asked since.
  const asked = useRef(0);
  const askWaiting = () => {
    const mine = ++asked.current;
    getWaiting(token).then((w) => mine === asked.current && setWaiting(w)).catch(() => {});
  };
  const load = () => {
    getMappings(token).then(setRows).catch(fail);
    getValueMappings(token).then(setValues).catch(fail);
    getStructures(token).then(setShapes).catch(fail);
    getSourceSystems().then(setSystems).catch(fail);
    getGlossary(token).then(setGlossary).catch(fail);
    getNames(token).then(setNames).catch(fail);
    getRuleExamples(token).then(setExamples).catch(fail);
    getFamilies(token).then(setFamiliesFound).catch(fail);
    getValueModel(token).then(setValueModelFound).catch(fail);
    getWeights(token).then(setWeightsFound).catch(fail);
    getDictionaries(token).then(setDictionaries).catch(fail);
    getChanges(token).then(setChanges).catch(fail);
    getTargets(token).then(setTargets).catch(fail);
    getAllDrafts(token).then(setDrafts).catch(fail);
    getStatus(token).then(setStatus).catch(fail);
    getProgress(token).then(setProgress).catch(fail);
    askWaiting();
  };
  useEffect(() => {
    if (token && visible) load();
  }, [token, visible]);

  const signIn = async (e: FormEvent) => {
    e.preventDefault();
    try {
      setToken((await login(password)).token);
      setPassword("");
      setNote({ kind: "", text: "" });
    } catch (err) {
      fail(err);
    }
  };

  // One runner for every admin action: busy flag, success note, error handling.
  const act = async (work: () => Promise<string>) => {
    setBusy(true);
    try {
      setNote({ kind: "ok", text: await work() });
      return true;
    } catch (e) {
      fail(e);
      return false;
    } finally {
      setBusy(false);
      askWaiting(); // any action may have added to it, and a retrain empties it
    }
  };
  const n = (count: number, noun: string) => `${count} ${noun}${count === 1 ? "" : "s"}`;
  // What each reviewable list does with a decision or a delete; the lists are read again afterwards,
  // since a delete can take a table choice or a stored file with it.
  const reviewed = (
    noun: string,
    setStatus: (token: string, ids: number[], status: Status) => Promise<unknown>,
    remove: (token: string, ids: number[]) => Promise<{ deleted: number; uploads_deleted?: number }>,
  ) => ({
    noun,
    busy,
    onStatus: (ids: number[], status: Status) =>
      void act(async () => {
        await setStatus(token, ids, status);
        load();
        return `${n(ids.length, noun)} now ${status}.`;
      }),
    onDelete: (ids: number[]) =>
      void act(async () => {
        const r = await remove(token, ids);
        load();
        return `Deleted ${n(r.deleted, noun)}${r.uploads_deleted ? ` and ${n(r.uploads_deleted, "stored file")}` : ""}.`;
      }),
  });

  const train = () => {
    setNote({ kind: "", text: "Retraining… this can take a minute or more. Suggestions keep working meanwhile." });
    void act(async () => {
      const done = await retrain(token);
      onTables(await getTables());
      load(); // the tables, the names and what waited are as the new models have them
      return `Retrained the models for ${n(done.tables, "table")}.`;
    });
  };

  const banner = note.text && (
    <Alert tone={note.kind === "error" ? "error" : note.kind === "ok" ? "success" : "info"} role={note.kind === "error" ? "alert" : "status"}>
      {note.text}
    </Alert>
  );

  if (!enabled)
    return (
      <div className="card-base mx-auto mt-10 max-w-md p-6 text-center">
        <h2 className="section-title">Review is not available here</h2>
        <p className="caption mt-1.5 text-body-sm">No admin password has been configured for this site.</p>
      </div>
    );

  if (!token)
    return (
      <div className="mx-auto mt-10 max-w-sm space-y-3">
        {banner}
        <form className="card-base space-y-3 p-6" onSubmit={signIn}>
          <h2 className="section-title">Admin sign-in</h2>
          <p className="caption text-body-sm">Approve or reject what users have saved, and retrain the model.</p>
          <label className="block space-y-1.5">
            <span className="field-label">Password</span>
            <input type="password" className="control w-full" autoComplete="current-password" required value={password} onChange={(e) => setPassword(e.target.value)} />
          </label>
          <Button type="submit" variant="primary" className="w-full">
            Sign in
          </Button>
        </form>
      </div>
    );

  const approved = rows.filter((r) => r.status === "approved" || r.status === "auto_approved").length;
  const here = <T extends { source_system: string }>(list: T[]) => list.filter((r) => !system || r.source_system === system);
  const mapped = here(rows).filter((m) => m.rule !== "skip");
  const leftOut = here(rows).filter((m) => m.rule === "skip");
  const pending = [rows, values, shapes].reduce((sum, list) => sum + list.filter((r) => r.status === "pending").length, 0);
  const pct = (x: number) => `${Math.round(x * 100)}%`;
  // The queue: everything saved under the chosen status, in groups of one source system and what it is for.
  const under = <T extends Item>(list: T[]) => list.filter((r) => filter === "all" || r.status === filter);
  const forTable = (m: Mapping) => `${m.source_system} → ${m.target.split(".")[0]}`;
  const notMigrated = (m: Mapping) => `${m.source_system} → columns not migrated`;
  const forChoice = (s: StoredStructure) => `${s.source_system} → ${s.table_name}`;
  const forCodes = (v: ValueMapping) => `${v.source_system} → code list ${v.code_name}`;
  const groups = new Map<string, number>();
  const tally = <T extends Item>(list: T[], of: (r: T) => string) => under(list).forEach((r) => groups.set(of(r), (groups.get(of(r)) ?? 0) + 1));
  tally(mapped, forTable);
  tally(leftOut, notMigrated);
  tally(here(shapes), forChoice);
  tally(here(values), forCodes);
  const everything = [...here(rows), ...here(shapes), ...here(values)] as Item[];
  const unfilled = progress.filter((p) => p.mandatory_unfilled.length).length;
  // why a mapping was not approved on save
  const why = (m: Mapping) => {
    if (m.status !== "pending") return "";
    if (m.confidence == null) return "changed by the reviewer";
    if (m.rule === "sequence") return "a generated number: the reviewer set its start";
    const line = tables.find((t) => m.target.startsWith(t.table + "."))?.auto_approve;
    if (line == null) return "automatic approval is off for this table";
    return m.confidence < line ? `below the table's ${pct(line)} level` : "rests on the name or the values alone";
  };
  const meaning = (m: ValueMapping) => tables.find((t) => t.code_lists[m.code_name])?.code_lists[m.code_name].find((c) => c.value === m.target_value)?.description ?? "";
  return (
    <div className="space-y-4">
      <div className="sticky top-14 z-20 -mx-6 flex flex-wrap items-center gap-3 border-b border-edge-subtle bg-surface-page px-6 py-2">
        {part === "review" && (
          <Segmented
            label="Part of the review page" value={tab} onChange={setTab}
            options={[
              { value: "review", label: <>To review <span className="tabular-nums opacity-60">{pending}</span></> },
              { value: "changes", label: "Suggestions kept" },
              { value: "status", label: "Status and progress" },
            ]}
          />
        )}
        {part === "review" && tab === "review" && (
          <Segmented<Filter>
            label="Show by status" value={filter} onChange={setFilter}
            options={(["pending", "auto_approved", "approved", "rejected", "all"] as Filter[]).map((f) => ({
              value: f, label: <>{LABEL[f]} <span className="tabular-nums opacity-60">{f === "all" ? everything.length : everything.filter((r) => r.status === f).length}</span></>,
            }))}
          />
        )}
        {part === "review" && tab === "review" && systems.length > 1 && (
          <select className="control-sm w-auto" aria-label="Show one source system" value={system} onChange={(e) => setSystem(e.target.value)}>
            <option value="">Every source system</option>
            {systems.map((s) => (
              <option key={s.source_system}>{s.source_system}</option>
            ))}
          </select>
        )}
        <span className="flex-1" />
        <Button size="sm" icon={<RefreshCw className="h-4 w-4" aria-hidden />} onClick={train} loading={busy}
                title={`Learn from the ${n(approved, "approved mapping")}, so similar columns under other names are recognised too`}>
          Retrain the model
        </Button>
        <Button size="sm" variant="ghost" icon={<LogOut className="h-4 w-4" aria-hidden />} onClick={() => setToken("")}>
          Sign out
        </Button>
      </div>
      {banner}
      {waiting.length > 0 && (
        <Alert tone="warning">
          <strong>Waiting for a retrain:</strong> {waiting.join(", ")}. These do nothing until you press Retrain the model, above.
        </Alert>
      )}
      {part === "review" && (
        <p className="flex flex-wrap items-center gap-x-1 gap-y-1 text-body-sm">
          <span className="font-medium">Needs you:</span>
          {pending === 0 && unfilled === 0 && <span className="caption">nothing right now.</span>}
          {pending > 0 && (
            <Button size="xs" variant="ghost" onClick={() => { setTab("review"); setFilter("pending"); setSystem(""); }}>
              {pending} to decide
            </Button>
          )}
          {unfilled > 0 && (
            <Button size="xs" variant="ghost" onClick={() => setTab("status")}>
              {n(unfilled, "table")} with a mandatory column not filled
            </Button>
          )}
        </p>
      )}
      {part === "review" && tab === "review" && groups.size === 0 && (
        <p className="caption card-base px-4 py-6">{everything.length === 0 ? "Nothing has been saved yet." : `Nothing ${filter === "all" ? "here" : LABEL[filter].toLowerCase()}.`}</p>
      )}
      {part === "review" && tab === "review" && [...groups].sort(([a], [b]) => a.localeCompare(b)).map(([group, count]) => (
        <details key={group} className="card-base">
          <summary className="flex cursor-pointer items-center gap-3 px-4 py-3">
            <span className="section-title ident !text-body">{group}</span>
            <Badge tone={filter === "all" ? "neutral" : STATUS_TONE[filter]}>{count}{filter === "all" ? "" : ` ${LABEL[filter].toLowerCase()}`}</Badge>
          </summary>
          <div className="space-y-4 border-t border-edge-subtle p-4">
      <ReviewList
        title="Column mappings"
        help="An approved mapping is used whenever its source columns appear again from the same source system for the same table; a plain copy is also a hint for other systems. Auto-approved ones are already in effect: approve to confirm, reject to reverse. Rejecting stops a mapping being suggested for that system."
        {...reviewed("mapping", setStatusBulk, deleteMappings)}
        statuses={["pending", "auto_approved", "approved", "rejected"]}
        filter={filter}
        lead="Approved: used for this system's next file at once, and learned for other systems after a retrain."
        rows={mapped.filter((m) => forTable(m) === group)}
        columns={[
          { label: "File", cell: (m) => m.source_file, muted: true },
          { label: "Target column", cell: (m) => m.target, strong: true },
          { label: "Filled by", cell: (m) => describe(m),
            sub: (m) => [Object.entries(m.names ?? {}).map(([c, n]) => `${c}: ${n}`).join("; "), m.note ? `Note: ${m.note}` : ""].filter(Boolean).join(" · ") },
          { label: "Confidence", cell: (m) => (m.confidence == null ? "—" : pct(m.confidence)), sub: why },
        ]}
        describe={(m) => `${m.source_system} ${m.target} from ${describe(m)}`}
        deleteNote="A table choice goes with the last mapping of its table, and the stored file with the last thing saved from it. A model already retrained on it keeps it until the next retrain."
      />
      <ReviewList
        title="Columns left out"
        help="Each row says that a source column is deliberately not migrated. Once approved, the column is left out of that source system's next file without being asked about again."
        {...reviewed("left-out column", setStatusBulk, deleteMappings)}
        statuses={STATUSES}
        filter={filter}
        lead="Approved: left out of this system's next file without being asked about. At once."
        rows={leftOut.filter((m) => notMigrated(m) === group)}
        columns={[
          { label: "File", cell: (m) => m.source_file, muted: true },
          { label: "Source column", cell: (m) => m.sources.join(", "), strong: true },
        ]}
        describe={(m) => `${m.source_system} ${m.sources.join(", ")} left out`}
        deleteNote="The column is asked about again in that source system's next file."
      />
      <ReviewList
        title="Table choices"
        help="Each row says that a source system's file feeds a target table, and which of its rows do. Once approved, the table is chosen and its rows routed the same way for that system's next file."
        {...reviewed("table choice", setStructureStatus, deleteStructures)}
        statuses={STATUSES}
        filter={filter}
        lead="Approved: the table is chosen and its rows routed the same way for this system's next file. At once."
        rows={here(shapes).filter((m) => forChoice(m) === group)}
        columns={[
          { label: "File", cell: (m) => m.source_file, muted: true },
          { label: "Target table", cell: (m) => m.table_name, strong: true },
          { label: "Rows that feed it", cell: (m) => describeRows(m) },
        ]}
        describe={(m) => `${m.source_system} ${m.table_name}, ${describeRows(m)}`}
        deleteNote="The column mappings saved with it stay."
      />
      <ReviewList
        title="Code values"
        help="Each row says what one value means in one source system. Once approved, it is the suggestion for that value in every target column that uses the same code list. No retraining is needed."
        {...reviewed("code-value mapping", setValueStatus, deleteValueMappings)}
        statuses={STATUSES}
        filter={filter}
        lead="Approved: suggested for this value wherever the same code list is used. At once."
        rows={here(values).filter((m) => forCodes(m) === group)}
        columns={[
          { label: "Source value", cell: (m) => m.source_value, strong: true },
          { label: "Target code", cell: (m) => m.target_value, strong: true },
          { label: "Which means", cell: meaning },
        ]}
        describe={(m) => `${m.source_system} ${m.code_name} ${m.source_value} to ${m.target_value}`}
        deleteNote=""
      />
          </div>
        </details>
      ))}
      {part === "review" && tab === "changes" && changes && <ChangesView data={changes} />}
      {part === "review" && tab === "status" && status && <StatusView status={status} progress={progress} />}
      {part === "setup" && (
        <div className="grid gap-4 lg:grid-cols-[13rem_minmax(0,1fr)]">
          <nav aria-label="Admin panels" className="space-y-3 lg:sticky lg:top-28 lg:self-start">
            {["Target", "Source", "Matching"].map((g) => (
              <div key={g}>
                <div className="caption px-2 pb-1 font-medium uppercase tracking-wide">{g}</div>
                {PANELS.filter((x) => x.group === g).map((x) => (
                  <button key={x.id} type="button" aria-current={panel === x.id ? "page" : undefined} onClick={() => setPanel(x.id)}
                          className={cn("block w-full rounded-md px-2 py-1.5 text-left text-body-sm", panel === x.id ? "bg-surface-muted font-medium" : "hover:bg-surface-muted/50")}>
                    {x.label}
                  </button>
                ))}
              </div>
            ))}
          </nav>
          <div className="min-w-0 space-y-3">
            {PANELS.filter((x) => x.id === panel).map((x) => (
              <p key={x.id} className="flex flex-wrap items-center gap-2 text-body-sm">
                {x.lead} <Badge tone={WHEN_TONE(x.when)}>{x.when}</Badge>
              </p>
            ))}
      <Pane id="tables" now={panel}>
      {targets && (
        <TargetTables
          found={targets}
          busy={busy}
          onReadZip={(file, roles) => readTargetZip(token, file, roles)}
          onReadFields={(files, name) => readFields(token, files, name)}
          onKeepFields={(table, rows) =>
            act(async () => {
              setTargets(await keepTarget(token, table, rows));
              return `Added ${table} with ${n(rows.length, "column")}, as the model read them. Add its data, then retrain to use it.`;
            })
          }
          onReadData={(file) => readTargetData(token, file)}
          onAddData={(file, chosen) =>
            act(async () => {
              const r = await uploadTargetData(token, file, chosen);
              setTargets(r);
              const left = Object.values(r.dropped ?? {}).reduce((sum, cols) => sum + cols.length, 0);
              return `Added the data of ${n(r.added.length, "table")}: ${r.added.join(", ")}.${left ? ` ${n(left, "column")} not in the metadata left out.` : ""} Retrain to use it.`;
            })
          }
          onAddZip={(file, roles, chosen) =>
            act(async () => {
              const r = await uploadTargetZip(token, file, roles, chosen);
              setTargets(r);
              return `Added ${n(r.added.length, "table")}: ${r.added.join(", ")}. Retrain to use them.`;
            })
          }
          onDelete={(table) =>
            void act(async () => {
              setTargets(await deleteTarget(token, table));
              return `${table} is removed. Retrain for it to go.`;
            })
          }
          onDemo={(on) =>
            void act(async () => {
              setTargets(await setDemoTables(token, on));
              return `The demo tables are ${on ? "on" : "off"} from the next training.`;
            })
          }
          onRepeats={(table, several) =>
            void act(async () => {
              setTargets(await setRepeats(token, table, several));
              return `${table} ${several === null ? "goes by what its data shows" : several ? "takes repeating groups" : "takes no repeating group"}, from the next suggestion.`;
            })
          }
          onRetrain={train}
        />
      )}
      </Pane>
      <Pane id="drafts" now={panel}>
      <Drafts
        found={drafts}
        busy={busy}
        onDelete={(id) =>
          void act(async () => {
            await deleteDraft(id);
            setDrafts(await getAllDrafts(token));
            return "The draft is deleted.";
          })
        }
      />
      </Pane>
      <Pane id="systems" now={panel}>
      <Systems
        systems={systems}
        busy={busy}
        onDelete={async (names) => {
          const deleted = await act(async () => {
            const gone = await deleteSourceSystems(token, names);
            load();
            return `Deleted ${n(gone.mappings, "mapping")}, ${n(gone.code_values, "code value")}, ${n(gone.table_choices, "table choice")} and ${n(gone.files, "stored file")}.`;
          });
          if (deleted) train(); // so the model forgets what it learned from them
        }}
      />
      </Pane>
      <Pane id="glossary" now={panel}>
      <Glossary
        entries={glossary}
        busy={busy}
        onSet={(short, full) =>
          void act(async () => {
            setGlossary(await setGlossaryEntry(token, short, full));
            return full.trim() ? `${short} now stands for ${full.trim()}.` : `${short} is switched off.`;
          })
        }
        onReset={(short) =>
          void act(async () => {
            setGlossary(await resetGlossaryEntry(token, short));
            return `${short} is back to what the repository's glossary says.`;
          })
        }
      />
      </Pane>
      <Pane id="names" now={panel}>
      {names && (
        <Names
          names={names}
          busy={busy}
          onSet={(side, table, column, name) =>
            void act(async () => {
              setNames(await setName(token, side, table, column, name));
              return `${column || table}: ${name === null ? "back to what the files say" : name.trim() ? `called “${name.trim()}”` : "no logical name"}. Retrain for it to count.`;
            })
          }
          onImport={(file) =>
            void act(async () => {
              const got = await importNames(token, file);
              setNames(got);
              return `${n(got.updated, "name")} changed, ${got.unchanged} already so${got.refused ? `, ${got.refused} refused (no such table or column: ${got.refused_examples.join(", ")})` : ""}.${got.updated ? " Retrain for them to count." : ""}`;
            })
          }
          onRetrain={train}
        />
      )}
      </Pane>
      <Pane id="dictionaries" now={panel}>
      <Dictionaries
        found={dictionaries}
        busy={busy}
        onReadFiles={(files, roles) => readDictionaryFiles(token, files, roles)}
        onReadFields={(files, name) => readFields(token, files, name)}
        onKeepMany={(kept) =>
          act(async () => {
            for (const k of kept) setDictionaries(await keepDictionary(token, k.object, k.name, k.rows, k.copybook));
            return `Kept the ${kept.length === 1 ? "dictionary" : "dictionaries"} of ${kept.map((k) => k.object).join(", ")}: in use from the next file.`;
          })
        }
        onKeep={(object, name, rows) =>
          act(async () => {
            setDictionaries(await keepDictionary(token, object, name, rows));
            return `The dictionary of ${object} is in use from the next file.`;
          })
        }
        onDelete={(object) =>
          void act(async () => {
            setDictionaries(await deleteDictionary(token, object));
            return `The uploaded dictionary of ${object} is removed.`;
          })
        }
      />
      </Pane>
      <Pane id="examples" now={panel}>
      {examples && (
        <Examples
          tables={tables}
          found={examples}
          busy={busy}
          onAdd={(table, instruction, answer) =>
            act(async () => {
              setExamples(await addRuleExample(token, table, instruction, answer));
              return `The rule builder now has this example for ${table}.`;
            })
          }
          onDelete={(id) =>
            void act(async () => {
              setExamples(await deleteRuleExample(token, id));
              return "The example is removed.";
            })
          }
        />
      )}
      </Pane>
      <Pane id="families" now={panel}>
      {families && (
        <FamiliesPanel
          tables={tables}
          found={families}
          busy={busy}
          token={token}
          onSave={(table, groups) =>
            void act(async () => {
              setFamiliesFound(await setFamilies(token, table, groups));
              return `The lookalike columns of ${table} are kept: retrain to use them.`;
            })
          }
        />
      )}
      </Pane>
      <Pane id="weights" now={panel}>
      {weightsFound && (
        <WeightsPanel
          found={weightsFound}
          busy={busy}
          onPropose={(values, note) =>
            void act(async () => {
              setWeightsFound(await proposeWeights(token, values, note));
              return "The set is kept and being scored on the bench: a few minutes. Its figures appear below, beside the set in force.";
            })
          }
          onApply={(setId) =>
            void act(async () => {
              const got = await applyWeights(token, setId);
              setWeightsFound(got);
              if (got.in_force) Object.assign(BANDS, { high: got.in_force.weights["page.HIGH"], medium: got.in_force.weights["page.MEDIUM"] });
              return setId === null ? "The defaults are in force, from the next suggestion." : `Set ${setId} is in force, from the next suggestion.`;
            })
          }
          onExport={() =>
            void act(async () => {
              const got = await exportWeights(token);
              const a = document.createElement("a");
              a.href = URL.createObjectURL(new Blob([JSON.stringify(got, null, 1)], { type: "application/json" }));
              a.download = `weights_${got.set ?? "defaults"}.json`;
              a.click();
              URL.revokeObjectURL(a.href);
              return "The weights in force are downloaded.";
            })
          }
        />
      )}
      </Pane>
      <Pane id="model" now={panel}>
      {valueModel && (
        <ValueModelPanel
          found={valueModel}
          busy={busy}
          onSet={(kind) =>
            void act(async () => {
              const got = await setValueModel(token, kind);
              setValueModelFound(got);
              return `${got.models.find((m) => m.kind === kind)?.name} is chosen: retrain to use it.`;
            })
          }
        />
      )}
      </Pane>
      <Pane id="approval" now={panel}>
      <Thresholds
        tables={tables}
        waiting={rows.filter((m) => m.status === "pending" && m.rule !== "skip")}
        busy={busy}
        onSet={(table, value) =>
          act(async () => {
            const r = await setThreshold(token, table, value);
            onTables(tables.map((t) => (t.table === table ? { ...t, auto_approve: r.auto_approve } : t)));
            return r.auto_approve === null
              ? `Automatic approval is now off for ${table}.`
              : `${table}: unchanged suggestions at ${Math.round(r.auto_approve * 100)}% or above are approved on save.`;
          })
        }
      />
      </Pane>
          </div>
        </div>
      )}
    </div>
  );
}
