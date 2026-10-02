import { LogOut, RefreshCw, Trash2 } from "lucide-react";
import { useEffect, useState, type FormEvent } from "react";
import {
  deleteMappings, deleteStructures, deleteValueMappings, getMappings, getStructures, getValueMappings, login, retrain, setStatusBulk,
  setStructureStatus, setThreshold, setValueStatus, STATUSES,
} from "./api";
import type { Mapping, MappingStatus, Status, StoredStructure, TargetTable, ValueMapping } from "./api";
import { describe, describeRows } from "./ruleText";
import { Alert, Badge, Button, Help, Segmented, type Tone } from "./ui";

type Props = { enabled: boolean; visible: boolean; tables: TargetTable[]; onTables: (t: TargetTable[]) => void };
type Filter = MappingStatus | "all";
type Note = { kind: "" | "ok" | "error"; text: string };
type Item = { id: number; status: MappingStatus };

const LABEL: Record<Filter, string> = {
  pending: "Pending", auto_approved: "Auto-approved", approved: "Approved", rejected: "Rejected", all: "All",
};
const STATUS_TONE: Record<MappingStatus, Tone> = { pending: "warning", auto_approved: "info", approved: "success", rejected: "error" };

/** One reviewable list: status filters, select-and-decide in bulk, per-row decisions, delete with a confirm step. */
function ReviewList<T extends Item>(props: {
  title: string;
  help: string;
  noun: string; // "mapping", "code-value mapping"
  statuses: readonly MappingStatus[]; // the filters to offer, in order
  rows: T[];
  columns: { label: string; cell: (row: T) => string; strong?: boolean; muted?: boolean }[];
  describe: (row: T) => string; // for button labels read out by screen readers
  deleteNote: string;
  busy: boolean;
  onStatus: (ids: number[], status: Status) => void;
  onDelete: (ids: number[]) => void;
}) {
  const { rows, columns, busy, noun } = props;
  const [filter, setFilter] = useState<Filter>("pending");
  const [selected, setSelected] = useState<Set<number>>(new Set());
  const [toDelete, setToDelete] = useState<number[]>([]); // ids awaiting the "are you sure" step

  const count = (f: Filter) => (f === "all" ? rows.length : rows.filter((r) => r.status === f).length);
  const shown = rows.filter((r) => filter === "all" || r.status === filter);
  const picked = shown.filter((r) => selected.has(r.id)).map((r) => r.id); // only what is on screen is ever acted on
  const allPicked = shown.length > 0 && picked.length === shown.length;
  const clear = () => {
    setSelected(new Set());
    setToDelete([]);
  };
  const toggle = (id: number) =>
    setSelected((s) => {
      const next = new Set(s);
      if (!next.delete(id)) next.add(id);
      return next;
    });
  const decide = (ids: number[], status: Status) => {
    props.onStatus(ids, status);
    clear();
  };

  return (
    <section className="card-base">
      <div className="flex flex-wrap items-center gap-3 border-b border-edge-subtle px-4 py-3">
        <h2 className="section-title">{props.title}</h2>
        <Help label={`About ${props.title.toLowerCase()}`}>{props.help}</Help>
        <span className="flex-1" />
        <Segmented<Filter>
          label={`Filter ${noun}s by status`} value={filter}
          onChange={(f) => { setFilter(f); clear(); }}
          options={([...props.statuses, "all"] as Filter[]).map((f) => ({ value: f, label: <>{LABEL[f]} <span className="tabular-nums opacity-60">{count(f)}</span></> }))}
        />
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
                <th scope="col">Status</th>
                <th scope="col" />
              </tr>
            </thead>
            <tbody>
              {shown.map((m) => (
                <tr key={m.id}>
                  <td>
                    <input type="checkbox" aria-label={`Select ${props.describe(m)}`} checked={selected.has(m.id)} onChange={() => toggle(m.id)} />
                  </td>
                  {columns.map((c) => (
                    <td key={c.label} data-label={c.label} className={c.strong ? "ident font-medium" : c.muted ? "caption" : undefined}>
                      {c.cell(m)}
                    </td>
                  ))}
                  <td data-label="Status">
                    <Badge tone={STATUS_TONE[m.status]} dot>{LABEL[m.status]}</Badge>
                  </td>
                  <td>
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
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}

/** Per table: the confidence from which an unchanged suggestion is approved on save. */
function Thresholds({ tables, busy, onSet }: { tables: TargetTable[]; busy: boolean; onSet: (table: string, value: number | null) => void }) {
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

export default function Review({ enabled, visible, tables, onTables }: Props) {
  // ponytail: the token lives in memory only, so a page reload signs the admin out
  const [token, setToken] = useState("");
  const [password, setPassword] = useState("");
  const [rows, setRows] = useState<Mapping[]>([]);
  const [values, setValues] = useState<ValueMapping[]>([]);
  const [shapes, setShapes] = useState<StoredStructure[]>([]);
  const [note, setNote] = useState<Note>({ kind: "", text: "" });
  const [busy, setBusy] = useState(false);

  const fail = (e: unknown) => {
    const text = (e as Error).message;
    if (text === "admin sign-in required") {
      setToken("");
      setNote({ kind: "error", text: "Your session has ended. Sign in again." });
    } else setNote({ kind: "error", text });
  };

  useEffect(() => {
    if (!token || !visible) return;
    getMappings(token).then(setRows).catch(fail);
    getValueMappings(token).then(setValues).catch(() => setValues([])); // an API without code values yet
    getStructures(token).then(setShapes).catch(() => setShapes([]));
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
    } catch (e) {
      fail(e);
    } finally {
      setBusy(false);
    }
  };
  const n = (count: number, noun: string) => `${count} ${noun}${count === 1 ? "" : "s"}`;
  const withStatus = <T extends Item>(ids: number[], status: Status) => (all: T[]) => all.map((x) => (ids.includes(x.id) ? { ...x, status } : x));
  const without = <T extends Item>(ids: number[]) => (all: T[]) => all.filter((x) => !ids.includes(x.id));

  const train = () => {
    setNote({ kind: "", text: "Retraining… this can take a minute or more. Suggestions keep working meanwhile." });
    act(async () => {
      const t = await retrain(token);
      onTables(t);
      return `Retrained the models for ${t.length} tables.`;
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
  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center gap-3">
        <div className="min-w-0 flex-1">{banner}</div>
        <Button size="sm" icon={<RefreshCw className="h-4 w-4" aria-hidden />} onClick={train} loading={busy} disabled={approved === 0}
                title={`Learn from the ${n(approved, "approved mapping")}, so similar columns under other names are recognised too`}>
          Retrain the model
        </Button>
        <Button size="sm" variant="ghost" icon={<LogOut className="h-4 w-4" aria-hidden />} onClick={() => setToken("")}>
          Sign out
        </Button>
      </div>
      <ReviewList
        title="Column mappings"
        help="An approved mapping is used whenever its source columns appear again from the same source system for the same table; a plain copy is also a hint for other systems. Auto-approved ones are already in effect: approve to confirm, reject to reverse. Rejecting stops a mapping being suggested for that system."
        noun="mapping"
        statuses={["pending", "auto_approved", "approved", "rejected"]}
        rows={rows}
        columns={[
          { label: "Source system", cell: (m) => m.source_system },
          { label: "Target column", cell: (m) => m.target, strong: true },
          { label: "Filled by", cell: (m) => describe(m) },
          { label: "Confidence", cell: (m) => (m.confidence == null ? "changed by user" : `${Math.round(m.confidence * 100)}%`) },
          { label: "From file", cell: (m) => m.source_file, muted: true },
        ]}
        describe={(m) => `${m.source_system} ${m.target} from ${describe(m)}`}
        deleteNote="A table choice goes with the last mapping of its table, and the stored file with the last thing saved from it. A model already retrained on it keeps it until the next retrain."
        busy={busy}
        onStatus={(ids, status) =>
          act(async () => {
            await setStatusBulk(token, ids, status);
            setRows(withStatus(ids, status));
            return `${n(ids.length, "mapping")} now ${status}.`;
          })
        }
        onDelete={(ids) =>
          act(async () => {
            const { deleted, uploads_deleted } = await deleteMappings(token, ids);
            setRows(without(ids));
            getStructures(token).then(setShapes).catch(() => undefined); // a table choice may have gone with them
            return `Deleted ${n(deleted, "mapping")}${uploads_deleted ? ` and ${n(uploads_deleted, "stored file")}` : ""}.`;
          })
        }
      />
      <ReviewList
        title="Table choices"
        help="Each row says that a source system's file feeds a target table, and which of its rows do. Once approved, the table is chosen and its rows routed the same way for that system's next file."
        noun="table choice"
        statuses={STATUSES}
        rows={shapes}
        columns={[
          { label: "Source system", cell: (m) => m.source_system },
          { label: "Target table", cell: (m) => m.table_name, strong: true },
          { label: "Rows that feed it", cell: (m) => describeRows(m) },
          { label: "From file", cell: (m) => m.source_file, muted: true },
        ]}
        describe={(m) => `${m.source_system} ${m.table_name}, ${describeRows(m)}`}
        deleteNote="The column mappings saved with it stay."
        busy={busy}
        onStatus={(ids, status) =>
          act(async () => {
            await setStructureStatus(token, ids, status);
            setShapes(withStatus(ids, status));
            return `${n(ids.length, "table choice")} now ${status}.`;
          })
        }
        onDelete={(ids) =>
          act(async () => {
            const { deleted } = await deleteStructures(token, ids);
            setShapes(without(ids));
            return `Deleted ${n(deleted, "table choice")}.`;
          })
        }
      />
      <ReviewList
        title="Code values"
        help="Each row says what one value means in one source system. Once approved, it is the suggestion for that value in every target column that uses the same code list. No retraining is needed."
        noun="code-value mapping"
        statuses={STATUSES}
        rows={values}
        columns={[
          { label: "Source system", cell: (m) => m.source_system },
          { label: "Code list", cell: (m) => m.code_name },
          { label: "Source value", cell: (m) => m.source_value, strong: true },
          { label: "Target code", cell: (m) => m.target_value, strong: true },
        ]}
        describe={(m) => `${m.source_system} ${m.code_name} ${m.source_value} to ${m.target_value}`}
        deleteNote=""
        busy={busy}
        onStatus={(ids, status) =>
          act(async () => {
            await setValueStatus(token, ids, status);
            setValues(withStatus(ids, status));
            return `${n(ids.length, "code-value mapping")} now ${status}.`;
          })
        }
        onDelete={(ids) =>
          act(async () => {
            const { deleted } = await deleteValueMappings(token, ids);
            setValues(without(ids));
            return `Deleted ${n(deleted, "code-value mapping")}.`;
          })
        }
      />
      <Thresholds
        tables={tables}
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
    </div>
  );
}
