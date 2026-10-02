import { useEffect, useState, type FormEvent } from "react";
import { deleteMappings, getMappings, login, retrain, setStatus, setStatusBulk, STATUSES, type Mapping, type Status, type TargetTable } from "./api";

type Props = { enabled: boolean; visible: boolean; onRetrained: (t: TargetTable[]) => void };
type Filter = Status | "all";
type Note = { kind: "" | "ok" | "error"; text: string };

const LABEL: Record<Filter, string> = { pending: "Pending", approved: "Approved", rejected: "Rejected", all: "All" };

export default function Review({ enabled, visible, onRetrained }: Props) {
  // ponytail: the token lives in memory only, so a page reload signs the admin out
  const [token, setToken] = useState("");
  const [password, setPassword] = useState("");
  const [rows, setRows] = useState<Mapping[]>([]);
  const [filter, setFilter] = useState<Filter>("pending");
  const [selected, setSelected] = useState<Set<number>>(new Set());
  const [toDelete, setToDelete] = useState<number[]>([]); // ids awaiting the "are you sure" step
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
    if (token && visible) getMappings(token).then(setRows).catch(fail);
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

  const change = async (m: Mapping, status: Status) => {
    try {
      await setStatus(token, m.id, status);
      setRows((all) => all.map((x) => (x.id === m.id ? { ...x, status } : x)));
      setNote({ kind: "ok", text: `${m.source_column} → ${m.target} is now ${status}.` });
    } catch (e) {
      fail(e);
    }
  };

  const changeSelected = async (ids: number[], status: Status) => {
    setBusy(true);
    try {
      await setStatusBulk(token, ids, status);
      setRows((all) => all.map((x) => (ids.includes(x.id) ? { ...x, status } : x)));
      setSelected(new Set());
      setNote({ kind: "ok", text: `${ids.length} mapping${ids.length === 1 ? " is" : "s are"} now ${status}.` });
    } catch (e) {
      fail(e);
    } finally {
      setBusy(false);
    }
  };

  const remove = async () => {
    setBusy(true);
    try {
      const { deleted, uploads_deleted } = await deleteMappings(token, toDelete);
      setRows((all) => all.filter((x) => !toDelete.includes(x.id)));
      setSelected(new Set());
      const files = uploads_deleted ? ` and ${uploads_deleted} stored file${uploads_deleted === 1 ? "" : "s"}` : "";
      setNote({ kind: "ok", text: `Deleted ${deleted} mapping${deleted === 1 ? "" : "s"}${files}.` });
    } catch (e) {
      fail(e);
    } finally {
      setToDelete([]);
      setBusy(false);
    }
  };

  const train = async () => {
    setBusy(true);
    setNote({ kind: "", text: "Retraining… this can take a minute or more. Suggestions keep working meanwhile." });
    try {
      const t = await retrain(token);
      onRetrained(t);
      setNote({ kind: "ok", text: `Retrained the models for ${t.length} tables. New suggestions now use the approved mappings.` });
    } catch (e) {
      fail(e);
    } finally {
      setBusy(false);
    }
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

  const count = (f: Filter) => (f === "all" ? rows.length : rows.filter((r) => r.status === f).length);
  const shown = rows.filter((r) => filter === "all" || r.status === filter);
  const picked = shown.filter((r) => selected.has(r.id)).map((r) => r.id); // only what is on screen is ever acted on
  const allPicked = shown.length > 0 && picked.length === shown.length;
  const toggle = (id: number) =>
    setSelected((s) => {
      const next = new Set(s);
      if (!next.delete(id)) next.add(id);
      return next;
    });

  return (
    <>
      {banner}
      <section className="card">
        <div className="toolbar">
          <h2 style={{ margin: 0 }}>Saved mappings</h2>
          <span className="spacer" />
          <button className="small" onClick={() => setToken("")}>
            Sign out
          </button>
        </div>
        <p>Approving a mapping makes it the suggestion whenever that source column name appears again for the same table. Rejecting it stops it being suggested.</p>
        <div className="toolbar">
          <div className="pills" role="group" aria-label="Filter by status">
            {([...STATUSES, "all"] as Filter[]).map((f) => (
              <button key={f} aria-pressed={filter === f} onClick={() => { setFilter(f); setSelected(new Set()); setToDelete([]); }}>
                {LABEL[f]} ({count(f)})
              </button>
            ))}
          </div>
          <span className="spacer" />
          {picked.length > 0 && (
            <>
              <span className="muted">{picked.length} selected</span>
              <button className="small primary" disabled={busy} onClick={() => changeSelected(picked, "approved")}>
                Approve selected
              </button>
              <button className="small" disabled={busy} onClick={() => changeSelected(picked, "rejected")}>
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
            Delete {toDelete.length === 1 ? "this mapping" : `these ${toDelete.length} mappings`} for good? This can't be undone. A stored file
            is removed too once none of its mappings are left. If the model was already retrained on an approved mapping, it keeps
            that until the next retrain.
            <div className="actions" style={{ marginTop: 8 }}>
              <button className="small danger" disabled={busy} onClick={remove}>
                Yes, delete
              </button>
              <button className="small" disabled={busy} onClick={() => setToDelete([])}>
                Cancel
              </button>
            </div>
          </div>
        )}
        {shown.length > 0 && (
          <label className="check" style={{ paddingBottom: 4 }}>
            <input type="checkbox" checked={allPicked} onChange={() => setSelected(allPicked ? new Set() : new Set(shown.map((r) => r.id)))} />
            Select all {shown.length} shown
          </label>
        )}
        {shown.length === 0 ? (
          <p className="muted">{rows.length === 0 ? "No mappings have been saved yet." : `No ${LABEL[filter].toLowerCase()} mappings.`}</p>
        ) : (
          <div className="wrap">
            <table>
              <thead>
                <tr>
                  <th scope="col">Select</th>
                  <th scope="col">Source column</th>
                  <th scope="col">Target column</th>
                  <th scope="col">From file</th>
                  <th scope="col">Status</th>
                  <th scope="col">Decision</th>
                </tr>
              </thead>
              <tbody>
                {shown.map((m) => (
                  <tr key={m.id}>
                    <td>
                      <input type="checkbox" aria-label={`Select ${m.source_column} to ${m.target}`} checked={selected.has(m.id)} onChange={() => toggle(m.id)} />
                    </td>
                    <td className="name" data-label="Source column">{m.source_column}</td>
                    <td data-label="Target column">{m.target}</td>
                    <td className="muted" data-label="From file">{m.source_file}</td>
                    <td data-label="Status">
                      <span className={`badge ${m.status}`}>{LABEL[m.status]}</span>
                    </td>
                    <td data-label="Decision">
                      <div className="chips">
                        {m.status !== "approved" && (
                          <button className="small" aria-label={`Approve ${m.source_column} to ${m.target}`} onClick={() => change(m, "approved")}>
                            Approve
                          </button>
                        )}
                        {m.status !== "rejected" && (
                          <button className="small" aria-label={`Reject ${m.source_column} to ${m.target}`} onClick={() => change(m, "rejected")}>
                            Reject
                          </button>
                        )}
                        {m.status !== "pending" && (
                          <button className="small" aria-label={`Move ${m.source_column} to ${m.target} back to pending`} onClick={() => change(m, "pending")}>
                            Undo
                          </button>
                        )}
                        <button className="small danger" aria-label={`Delete ${m.source_column} to ${m.target}`} onClick={() => setToDelete([m.id])}>
                          Delete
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

      <section className="card">
        <h2>Retrain the model</h2>
        <p>
          Approved mappings apply straight away for the same column name. Retraining goes further: the model learns from the data of the{" "}
          {count("approved")} approved mapping{count("approved") === 1 ? "" : "s"}, so similar columns under other names are recognised too.
        </p>
        <button className="primary" onClick={train} disabled={busy || count("approved") === 0}>
          {busy ? "Retraining…" : "Retrain now"}
        </button>
      </section>
    </>
  );
}
