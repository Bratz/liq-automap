import { useState, type FormEvent } from "react";
import { predict, saveMappings, type Suggestion, type TargetTable } from "./api";

/** Split one CSV record into fields, honouring quotes. */
function splitCsvLine(line: string): string[] {
  const out: string[] = [];
  let field = "";
  let quoted = false;
  for (let i = 0; i < line.length; i++) {
    const c = line[i];
    if (quoted) {
      if (c === '"' && line[i + 1] === '"') field += line[i++];
      else if (c === '"') quoted = false;
      else field += c;
    } else if (c === '"') quoted = true;
    else if (c === ",") {
      out.push(field);
      field = "";
    } else field += c;
  }
  return [...out, field];
}

const quote = (s: string) => (/[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s);

/** Replace header i with targets[i]. By position, so duplicate headers are safe.
 *  ponytail: assumes the header record has no line break inside a quoted name. */
function renameHeaders(text: string, targets: string[]): string {
  const nl = text.indexOf("\n");
  const head = (nl < 0 ? text : text.slice(0, nl)).replace(/\r$/, "");
  const renamed = splitCsvLine(head).map((h, i) => targets[i] ?? h);
  return renamed.map(quote).join(",") + (nl < 0 ? "" : text.slice(nl));
}

const pct = (x: number) => `${Math.round(x * 100)}%`;

export default function Predict({ tables, writes }: { tables: TargetTable[]; writes: boolean }) {
  const [file, setFile] = useState<File | null>(null);
  const [table, setTable] = useState("");
  const [usedTable, setUsedTable] = useState(""); // the table the rows on screen were predicted for
  const chosen = tables.find((t) => t.table === table);
  const targets = tables.find((t) => t.table === usedTable)?.targets ?? [];
  const column = (target: string) => target.slice(usedTable.length + 1); // "loan.status" -> "status"
  const [header, setHeader] = useState(true);
  const [rows, setRows] = useState<Suggestion[]>([]);
  const [hadHeader, setHadHeader] = useState(true);
  const [msg, setMsg] = useState("");
  const [busy, setBusy] = useState(false);

  const run = async (action: () => Promise<string>) => {
    setBusy(true);
    try {
      setMsg(await action());
    } catch (e) {
      setMsg(`Error: ${(e as Error).message}`);
    } finally {
      setBusy(false);
    }
  };

  const submit = (e: FormEvent) => {
    e.preventDefault();
    if (!file || !table) return;
    run(async () => {
      const got = await predict(file, table, header);
      setRows(got);
      setUsedTable(table);
      setHadHeader(header);
      return `${got.length} columns. Change any target before saving.`;
    });
  };

  const dupes = [...new Set(rows.map((r) => r.target).filter((t, i, all) => all.indexOf(t) !== i))];

  const save = () =>
    run(async () => {
      const pairs = rows.map(({ source_column, target }) => ({ source_column, target }));
      const { added } = await saveMappings(file!, usedTable, hadHeader, pairs);
      return `Saved ${added} new mappings as pending (${pairs.length - added} were already stored).`;
    });

  const download = async () => {
    const text = renameHeaders(await file!.text(), rows.map((r) => column(r.target)));
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([text], { type: "text/csv" }));
    a.download = `mapped_${file!.name}`;
    a.click();
    URL.revokeObjectURL(a.href);
  };

  return (
    <section>
      <form onSubmit={submit}>
        <label>
          Source CSV{" "}
          <input type="file" accept=".csv" required onChange={(e) => { setFile(e.target.files?.[0] ?? null); setRows([]); }} />
        </label>
        <label>
          Target table{" "}
          <select required value={table} onChange={(e) => { setTable(e.target.value); setRows([]); }}>
            <option value="">Choose…</option>
            {tables.map((t) => (
              <option key={t.table}>{t.table}</option>
            ))}
          </select>
        </label>
        <label>
          <input type="checkbox" checked={header} onChange={(e) => setHeader(e.target.checked)} /> File has a header row
        </label>
        <button disabled={busy || !file || !table}>Suggest mappings</button>
      </form>
      {chosen && (
        <p className="muted">
          {chosen.table}: {chosen.targets.length} columns · model accuracy on single values: {pct(chosen.value_accuracy.column)} column name,{" "}
          {pct(chosen.value_accuracy.datatype)} datatype
        </p>
      )}
      <div role="status">{busy ? "Working…" : msg}</div>

      {rows.length > 0 && (
        <>
          <div className="wrap">
            <table>
              <thead>
                <tr>
                  {["Source column", "Sample", "Datatype", "Target", "Confidence", "Basis", "Other candidates"].map((h) => (
                    <th key={h}>{h}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {rows.map((r, i) => (
                  <tr key={r.source_column}>
                    <td>{r.source_column}</td>
                    <td>{r.sample}</td>
                    <td>{r.datatype}</td>
                    <td>
                      <select
                        aria-label={`Target for ${r.source_column}`}
                        value={r.target}
                        onChange={(e) => setRows(rows.map((x, j) => (j === i ? { ...x, target: e.target.value } : x)))}
                      >
                        {targets.map((t) => (
                          <option key={t} value={t}>
                            {column(t)}
                          </option>
                        ))}
                      </select>
                    </td>
                    <td>
                      <progress value={r.confidence} max={1} /> {r.confidence.toFixed(2)}
                    </td>
                    <td>{r.basis}</td>
                    <td className="muted">{r.other_candidates}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {dupes.length > 0 && <p className="warn">More than one source column is mapped to: {dupes.map(column).join(", ")}</p>}
          <div className="actions">
            {writes && (
              <button onClick={save} disabled={busy}>
                Save mappings for review
              </button>
            )}
            {/* renaming needs a header line to replace */}
            {hadHeader && <button onClick={download}>Download CSV with target headers</button>}
          </div>
        </>
      )}
    </section>
  );
}
