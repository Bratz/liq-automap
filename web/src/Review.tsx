import { useEffect, useState, type FormEvent } from "react";
import { getMappings, login, retrain, setStatus, STATUSES, type Mapping, type Status, type TargetTable } from "./api";

type Props = { enabled: boolean; visible: boolean; onRetrained: (t: TargetTable[]) => void };

export default function Review({ enabled, visible, onRetrained }: Props) {
  // ponytail: the token lives in memory only, so a page reload signs the admin out
  const [token, setToken] = useState("");
  const [password, setPassword] = useState("");
  const [rows, setRows] = useState<Mapping[]>([]);
  const [msg, setMsg] = useState("");
  const [busy, setBusy] = useState(false);

  const fail = (e: unknown) => {
    const text = (e as Error).message;
    if (text === "admin sign-in required") setToken(""); // token expired
    setMsg(`Error: ${text}`);
  };

  useEffect(() => {
    if (token && visible) getMappings(token).then(setRows).catch(fail);
  }, [token, visible]);

  const signIn = async (e: FormEvent) => {
    e.preventDefault();
    try {
      setToken((await login(password)).token);
      setPassword("");
      setMsg("");
    } catch (err) {
      fail(err);
    }
  };

  const change = async (m: Mapping, status: Status) => {
    try {
      await setStatus(token, m.id, status);
      setRows((all) => all.map((x) => (x.id === m.id ? { ...x, status } : x)));
      setMsg(`${m.source_column} → ${m.target}: ${status}`);
    } catch (e) {
      fail(e);
    }
  };

  const train = async () => {
    setBusy(true);
    setMsg("Retraining…");
    try {
      const t = await retrain(token);
      onRetrained(t);
      setMsg(`Retrained ${t.length} table models.`);
    } catch (e) {
      fail(e);
    } finally {
      setBusy(false);
    }
  };

  if (!enabled) return <p>Admin sign-in is not configured on this deployment.</p>;
  if (!token)
    return (
      <form onSubmit={signIn}>
        <label>
          Admin password{" "}
          <input type="password" autoComplete="current-password" required value={password} onChange={(e) => setPassword(e.target.value)} />
        </label>
        <button>Sign in</button>
        <span role="status">{msg}</span>
      </form>
    );

  const approved = rows.filter((r) => r.status === "approved").length;
  return (
    <section>
      <div className="actions">
        <button onClick={train} disabled={busy}>
          Retrain model with approved mappings ({approved})
        </button>
        <button onClick={() => setToken("")}>Sign out</button>
      </div>
      <div role="status">{rows.length === 0 && !msg ? "No mappings saved yet." : msg}</div>
      {rows.length > 0 && (
        <div className="wrap">
          <table>
            <thead>
              <tr>
                {["Source file", "Source column", "Target", "Status"].map((h) => (
                  <th key={h}>{h}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map((m) => (
                <tr key={m.id}>
                  <td>{m.source_file}</td>
                  <td>{m.source_column}</td>
                  <td>{m.target}</td>
                  <td>
                    <select
                      aria-label={`Status for ${m.source_column} to ${m.target}`}
                      value={m.status}
                      onChange={(e) => change(m, e.target.value as Status)}
                    >
                      {STATUSES.map((s) => (
                        <option key={s}>{s}</option>
                      ))}
                    </select>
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
