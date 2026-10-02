import { useEffect, useState, type FormEvent } from "react";
import {
  deleteMappings, deleteStructures, deleteValueMappings, getMappings, getStructures, getValueMappings, login, retrain, setStatusBulk,
  setStructureStatus, setThreshold, setValueStatus, STATUSES,
} from "./api";
import type { Mapping, MappingStatus, Status, StoredStructure, TargetTable, ValueMapping } from "./api";
import { describe, describeRows } from "./ruleText";

type Props = { enabled: boolean; visible: boolean; tables: TargetTable[]; onTables: (t: TargetTable[]) => void };
type Filter = MappingStatus | "all";
type Note = { kind: "" | "ok" | "error"; text: string };
type Item = { id: number; status: MappingStatus };

const LABEL: Record<Filter, string> = {
  pending: "Pending", auto_approved: "Auto-approved", approved: "Approved", rejected: "Rejected", all: "All",
};

/** One reviewable list: status filters, select-and-decide in bulk, per-row decisions, delete with a confirm step. */
function ReviewList<T extends Item>(props: {
  title: string;
  intro: string;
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
    <section className="card">
      <h2>{props.title}</h2>
      <p>{props.intro}</p>
      <div className="toolbar">
        <div className="pills" role="group" aria-label={`Filter ${noun}s by status`}>
          {([...props.statuses, "all"] as Filter[]).map((f) => (
            <button key={f} aria-pressed={filter === f} onClick={() => { setFilter(f); clear(); }}>
              {LABEL[f]} ({count(f)})
            </button>
          ))}
        </div>
        <span className="spacer" />
        {picked.length > 0 && (
          <>
            <span className="muted">{picked.length} selected</span>
            <button className="small primary" disabled={busy} onClick={() => decide(picked, "approved")}>
              Approve selected
            </button>
            <button className="small" disabled={busy} onClick={() => decide(picked, "rejected")}>
              Reject selected
            </button>
            <button className="small danger" disabled={busy} onClick={() => setToDelete(picked)}>
              Delete selected
            </button>
          </>
        )}
      </div>
      {toDelete.length > 0 && (
        <div className="banner warn" role="alertdialog" aria-label="Confirm delete">
          Delete {toDelete.length === 1 ? `this ${noun}` : `these ${toDelete.length} ${noun}s`} for good? This can't be undone. {props.deleteNote}
          <div className="actions" style={{ marginTop: 8 }}>
            <button className="small danger" disabled={busy} onClick={() => { props.onDelete(toDelete); clear(); }}>
              Yes, delete
            </button>
            <button className="small" disabled={busy} onClick={() => setToDelete([])}>
              Cancel
            </button>
          </div>
        </div>
      )}
      {shown.length === 0 ? (
        <p className="muted">{rows.length === 0 ? `No ${noun}s have been saved yet.` : `No ${LABEL[filter].toLowerCase()} ${noun}s.`}</p>
      ) : (
        <>
          <label className="check" style={{ paddingBottom: 4 }}>
            <input type="checkbox" checked={allPicked} onChange={() => setSelected(allPicked ? new Set() : new Set(shown.map((r) => r.id)))} />
            Select all {shown.length} shown
          </label>
          <div className="wrap">
            <table>
              <thead>
                <tr>
                  <th scope="col">Select</th>
                  {columns.map((c) => (
                    <th scope="col" key={c.label}>
                      {c.label}
                    </th>
                  ))}
                  <th scope="col">Status</th>
                  <th scope="col">Decision</th>
                </tr>
              </thead>
              <tbody>
                {shown.map((m) => (
                  <tr key={m.id}>
                    <td>
                      <input type="checkbox" aria-label={`Select ${props.describe(m)}`} checked={selected.has(m.id)} onChange={() => toggle(m.id)} />
                    </td>
                    {columns.map((c) => (
                      <td key={c.label} data-label={c.label} className={c.strong ? "name" : c.muted ? "muted" : undefined}>
                        {c.cell(m)}
                      </td>
                    ))}
                    <td data-label="Status">
                      <span className={`badge ${m.status}`}>{LABEL[m.status]}</span>
                    </td>
                    <td data-label="Decision">
                      <div className="chips">
                        {m.status !== "approved" && (
                          <button className="small" aria-label={`Approve ${props.describe(m)}`} onClick={() => decide([m.id], "approved")}>
                            Approve
                          </button>
                        )}
                        {m.status !== "rejected" && (
                          <button className="small" aria-label={`Reject ${props.describe(m)}`} onClick={() => decide([m.id], "rejected")}>
                            Reject
                          </button>
                        )}
                        {m.status !== "pending" && (
                          <button className="small" aria-label={`Move ${props.describe(m)} back to pending`} onClick={() => decide([m.id], "pending")}>
                            Undo
                          </button>
                        )}
                        <button className="small danger" aria-label={`Delete ${props.describe(m)}`} onClick={() => setToDelete([m.id])}>
                          Delete
                        </button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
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
    <section className="card">
      <h2>Automatic approval</h2>
      <p>
        When a user saves a suggestion unchanged and its confidence is at or above the table's level, it is approved at once and listed
        above as auto-approved for you to spot-check. Leave a level empty to switch automatic approval off for that table.
      </p>
      <div className="wrap">
        <table>
          <thead>
            <tr>
              <th scope="col">Target table</th>
              <th scope="col">Approve automatically from</th>
              <th scope="col" />
            </tr>
          </thead>
          <tbody>
            {tables.map((t) => {
              const text = shown(t);
              const changed = valid(text) && parsed(text) !== (t.auto_approve ?? null);
              return (
                <tr key={t.table}>
                  <td className="name" data-label="Target table">
                    {t.table}
                  </td>
                  <td data-label="Approve automatically from">
                    <input
                      type="number" min={0} max={100} step={5} inputMode="numeric" placeholder="off"
                      aria-label={`Automatic approval level for ${t.table}, percent`}
                      value={text}
                      onChange={(e) => setDraft({ ...draft, [t.table]: e.target.value })}
                    />{" "}
                    % {!valid(text) && <span className="note">Enter 0 to 100, or leave empty for off.</span>}
                  </td>
                  <td>
                    <button className="small" disabled={busy || !changed} onClick={() => { onSet(t.table, parsed(text)); setDraft(({ [t.table]: _, ...rest }) => rest); }}>
                      Save
                    </button>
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
      return `Retrained the models for ${t.length} tables. New suggestions now use the approved mappings.`;
    });
  };

  const banner = note.text && (
    <p className={`banner ${note.kind}`} role={note.kind === "error" ? "alert" : "status"}>
      {note.text}
    </p>
  );

  if (!enabled)
    return (
      <div className="card">
        <h2>Review is not available on this site</h2>
        <p>No admin password has been configured, so saved mappings can't be reviewed here.</p>
      </div>
    );

  if (!token)
    return (
      <>
        {banner}
        <form className="card" onSubmit={signIn}>
          <h2>Admin sign-in</h2>
          <p>Admins approve or reject the mappings users have saved, and retrain the model on the approved ones.</p>
          <div className="fields">
            <label className="field">
              Password
              <input type="password" autoComplete="current-password" required value={password} onChange={(e) => setPassword(e.target.value)} />
            </label>
            <button className="primary">Sign in</button>
          </div>
        </form>
      </>
    );

  const approved = rows.filter((r) => r.status === "approved" || r.status === "auto_approved").length;
  return (
    <>
      <div className="toolbar">
        <span className="spacer" />
        <button className="small" onClick={() => setToken("")}>
          Sign out
        </button>
      </div>
      {banner}
      <ReviewList
        title="Saved column mappings"
        intro="An approved mapping is used whenever its source columns appear again from the same source system for the same table; a plain copy is also offered as a hint for other systems. Auto-approved ones are already in effect: approve to confirm them, or reject to reverse them. Rejecting stops a mapping being suggested for that system."
        noun="mapping"
        statuses={["pending", "auto_approved", "approved", "rejected"]}
        rows={rows}
        columns={[
          { label: "Source system", cell: (m) => m.source_system },
          { label: "Target column", cell: (m) => m.target, strong: true },
          { label: "Filled from", cell: (m) => describe(m) },
          { label: "Confidence", cell: (m) => (m.confidence == null ? "changed by user" : `${Math.round(m.confidence * 100)}%`) },
          { label: "From file", cell: (m) => m.source_file, muted: true },
        ]}
        describe={(m) => `${m.source_system} ${m.target} from ${describe(m)}`}
        deleteNote="A stored file is removed too once none of its mappings are left. If the model was already retrained on an approved mapping, it keeps that until the next retrain."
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
            return `Deleted ${n(deleted, "mapping")}${uploads_deleted ? ` and ${n(uploads_deleted, "stored file")}` : ""}.`;
          })
        }
      />
      <ReviewList
        title="Saved code-value mappings"
        intro="Each row says what one value means in one source system. Once approved, it is the suggestion for that value in every target column that uses the same code list."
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
      <ReviewList
        title="Saved table choices"
        intro="Each row says that a source system's file feeds a target table, and which of its rows do. Once approved, the table is chosen and its rows routed the same way for that system's next file."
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

      <Thresholds
        tables={tables}
        busy={busy}
        onSet={(table, value) =>
          act(async () => {
            const r = await setThreshold(token, table, value);
            onTables(tables.map((t) => (t.table === table ? { ...t, auto_approve: r.auto_approve } : t)));
            return r.auto_approve === null
              ? `Automatic approval is now off for ${table}.`
              : `${table}: unchanged suggestions at ${Math.round(r.auto_approve * 100)}% or above are now approved on save.`;
          })
        }
      />

      <section className="card">
        <h2>Retrain the model</h2>
        <p>
          Approved column mappings apply straight away for the same column name. Retraining goes further: the model learns from the data of
          the {n(approved, "approved or auto-approved column mapping")}, so similar columns under other names are recognised too. Code-value mappings need no
          retraining.
        </p>
        <button className="primary" onClick={train} disabled={busy || approved === 0}>
          {busy ? "Working…" : "Retrain now"}
        </button>
      </section>
    </>
  );
}
