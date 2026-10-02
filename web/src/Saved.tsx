import { useEffect, useState } from "react";
import { getSaved, getSourceSystems } from "./api";
import type { Saved as SavedData, SourceSystem } from "./api";
import { describe, describeRows } from "./ruleText";

const LABEL: Record<string, string> = { pending: "Waiting for an admin", auto_approved: "Approved automatically", approved: "Approved", rejected: "Rejected" };

/** Read-only: what one source system has saved and where each mapping stands. */
export default function Saved({ visible }: { visible: boolean }) {
  const [systems, setSystems] = useState<SourceSystem[]>([]);
  const [system, setSystem] = useState("");
  const [data, setData] = useState<SavedData | null>(null);
  const [error, setError] = useState("");

  useEffect(() => {
    if (!visible) return;
    getSourceSystems().then(setSystems).catch((e: Error) => setError(e.message));
  }, [visible]);
  useEffect(() => {
    setData(null);
    if (visible && system) getSaved(system).then(setData).catch((e: Error) => setError(e.message));
  }, [visible, system]);

  const count = (status: string) => data?.mappings.filter((m) => m.status === status).length ?? 0;
  return (
    <>
      <section className="card">
        <h2>Saved mappings</h2>
        <p>Choose a source system to see what has been saved for it and whether it is in effect. Nothing can be changed here.</p>
        {error && (
          <p className="banner error" role="alert">
            {error}
          </p>
        )}
        <label className="field" style={{ maxWidth: 320 }}>
          Source system
          <select value={system} onChange={(e) => setSystem(e.target.value)}>
            <option value="">{systems.length ? "Choose a source system…" : "Nothing has been saved yet"}</option>
            {systems.map((s) => (
              <option key={s.source_system} value={s.source_system}>
                {s.source_system} ({s.mappings} mappings)
              </option>
            ))}
          </select>
        </label>
      </section>

      {data && (
        <>
          <section className="card">
            <h2>Column mappings for {data.source_system}</h2>
            <p>
              {count("approved") + count("auto_approved")} in effect ({count("auto_approved")} approved automatically), {count("pending")} waiting
              for an admin, {count("rejected")} rejected.
            </p>
            {data.mappings.length === 0 ? (
              <p className="muted">No column mappings saved for this source system.</p>
            ) : (
              <div className="wrap">
                <table>
                  <thead>
                    <tr>
                      <th scope="col">Target column</th>
                      <th scope="col">Filled from</th>
                      <th scope="col">Status</th>
                      <th scope="col">Confidence</th>
                      <th scope="col">From file</th>
                    </tr>
                  </thead>
                  <tbody>
                    {data.mappings.map((m, i) => (
                      <tr key={i}>
                        <td data-label="Target column" className="name">
                          {m.target}
                        </td>
                        <td data-label="Filled from">{describe(m)}</td>
                        <td data-label="Status">
                          <span className={`badge ${m.status}`}>{LABEL[m.status] ?? m.status}</span>
                        </td>
                        <td data-label="Confidence">{m.confidence == null ? "changed by user" : `${Math.round(m.confidence * 100)}%`}</td>
                        <td data-label="From file" className="muted">
                          {m.source_file}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </section>
          {(data.structures ?? []).length > 0 && (
            <section className="card">
              <h2>Target tables fed by {data.source_system}</h2>
              <div className="wrap">
                <table>
                  <thead>
                    <tr>
                      <th scope="col">Target table</th>
                      <th scope="col">Rows that feed it</th>
                      <th scope="col">Status</th>
                      <th scope="col">From file</th>
                    </tr>
                  </thead>
                  <tbody>
                    {data.structures!.map((s, i) => (
                      <tr key={i}>
                        <td data-label="Target table" className="name">
                          {s.table_name}
                        </td>
                        <td data-label="Rows that feed it">{describeRows(s)}</td>
                        <td data-label="Status">
                          <span className={`badge ${s.status}`}>{LABEL[s.status] ?? s.status}</span>
                        </td>
                        <td data-label="From file" className="muted">
                          {s.source_file}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          )}
          <section className="card">
            <h2>Code-value mappings for {data.source_system}</h2>
            {data.code_values.length === 0 ? (
              <p className="muted">No code-value mappings saved for this source system.</p>
            ) : (
              <div className="wrap">
                <table>
                  <thead>
                    <tr>
                      <th scope="col">Code list</th>
                      <th scope="col">Source value</th>
                      <th scope="col">Target code</th>
                      <th scope="col">Status</th>
                    </tr>
                  </thead>
                  <tbody>
                    {data.code_values.map((v, i) => (
                      <tr key={i}>
                        <td data-label="Code list">{v.code_name}</td>
                        <td data-label="Source value" className="name">
                          {v.source_value}
                        </td>
                        <td data-label="Target code" className="name">
                          {v.target_value}
                        </td>
                        <td data-label="Status">
                          <span className={`badge ${v.status}`}>{LABEL[v.status] ?? v.status}</span>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </section>
        </>
      )}
    </>
  );
}
