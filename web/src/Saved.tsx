import { useEffect, useState, type ReactNode } from "react";
import { Download } from "lucide-react";
import { DIALECTS, getSaved, getSourceSystems, packageFile, specificationFile } from "./api";
import type { MappingStatus, Saved as SavedData, SourceSystem } from "./api";
import { describe, describeRows } from "./ruleText";
import { Alert, Badge, Button, type Tone } from "./ui";

const LABEL: Record<string, string> = { pending: "Waiting for an admin", auto_approved: "Approved automatically", approved: "Approved", rejected: "Rejected" };
const TONE: Record<MappingStatus, Tone> = { pending: "warning", auto_approved: "info", approved: "success", rejected: "error" };
const StatusBadge = ({ status }: { status: MappingStatus }) => <Badge tone={TONE[status]} dot>{LABEL[status] ?? status}</Badge>;

const Panel = ({ title, note, empty, children }: { title: string; note?: string; empty?: string; children?: ReactNode }) => (
  <section className="card-base">
    <div className="flex flex-wrap items-baseline gap-3 border-b border-edge-subtle px-4 py-3">
      <h2 className="section-title">{title}</h2>
      {note && <span className="caption">{note}</span>}
    </div>
    {empty ? <p className="caption px-4 py-6">{empty}</p> : <div className="overflow-x-auto">{children}</div>}
  </section>
);

/** Read-only: what one source system has saved and where each mapping stands. */
export default function Saved({ visible }: { visible: boolean }) {
  const [systems, setSystems] = useState<SourceSystem[]>([]);
  const [system, setSystem] = useState("");
  const [data, setData] = useState<SavedData | null>(null);
  const [error, setError] = useState("");
  const [dialect, setDialect] = useState("ansi"); // the database the package's SQL is written for
  const slug = system.replace(/[^A-Za-z0-9_-]+/g, "_");
  const hand = (name: string) => (blob: Blob) => {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = name;
    a.click();
    URL.revokeObjectURL(a.href);
  };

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
    <div className="space-y-4">
      {error && (
        <Alert tone="error" role="alert">
          {error}
        </Alert>
      )}
      <div className="flex flex-wrap items-center gap-3">
        <select className="control min-w-[16rem]" aria-label="Source system" value={system} onChange={(e) => setSystem(e.target.value)}>
          <option value="">{systems.length ? "Choose a source system…" : "Nothing has been saved yet"}</option>
          {systems.map((s) => (
            <option key={s.source_system} value={s.source_system}>
              {s.source_system} ({s.mappings} mappings)
            </option>
          ))}
        </select>
        <span className="caption">Read-only: what a source system has saved, and whether it is in effect.</span>
        <span className="flex-1" />
        <Button size="sm" variant="outline" disabled={!data || data.mappings.length === 0} icon={<Download className="h-4 w-4" aria-hidden />}
                title="Every column of the tables this system fills, with its source, its rule in words and where the decision stands; the columns left out, the code values and the table choices"
                onClick={() => { setError(""); specificationFile(system).then(hand(`mapping_specification_${slug}.xlsx`)).catch((e: Error) => setError(e.message)); }}>
          Specification (Excel)
        </Button>
        <select className="control-sm w-auto" aria-label="The database the package's SQL is written for" value={dialect} onChange={(e) => setDialect(e.target.value)}>
          {DIALECTS.map(([value, label]) => <option key={value} value={value}>{label}</option>)}
        </select>
        <Button size="sm" variant="outline" disabled={!data || count("approved") + count("auto_approved") === 0} icon={<Download className="h-4 w-4" aria-hidden />}
                title="For the ETL team, from approved mappings only: the specification, the SQL of each table, the code crosswalks and a note of what is in it"
                onClick={() => { setError(""); packageFile(system, dialect).then(hand(`mapping_package_${slug}.zip`)).catch((e: Error) => setError(e.message)); }}>
          Package (zip)
        </Button>
      </div>

      {data && (
        <>
          <Panel
            title="Column mappings"
            note={`${count("approved") + count("auto_approved")} in effect · ${count("pending")} waiting · ${count("rejected")} rejected`}
            empty={data.mappings.length === 0 ? "No column mappings saved for this source system." : undefined}
          >
            <table className="data">
              <thead>
                <tr>
                  <th scope="col">Target column</th>
                  <th scope="col">Filled by</th>
                  <th scope="col">Status</th>
                  <th scope="col">Confidence</th>
                  <th scope="col">From file</th>
                </tr>
              </thead>
              <tbody>
                {data.mappings.map((m, i) => (
                  <tr key={i}>
                    <td data-label="Target column" className="ident font-medium">{m.target}</td>
                    <td data-label="Filled by">
                      {describe(m)}
                      {data.notes?.[m.target] && <div className="caption mt-0.5">Note: {data.notes[m.target]}</div>}
                    </td>
                    <td data-label="Status"><StatusBadge status={m.status} /></td>
                    <td data-label="Confidence" className="tabular-nums">{m.confidence == null ? "changed by user" : `${Math.round(m.confidence * 100)}%`}</td>
                    <td data-label="From file" className="caption">{m.source_file}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </Panel>
          {data.structures.length > 0 && (
            <Panel title="Target tables">
              <table className="data">
                <thead>
                  <tr>
                    <th scope="col">Target table</th>
                    <th scope="col">Rows that feed it</th>
                    <th scope="col">Status</th>
                    <th scope="col">From file</th>
                  </tr>
                </thead>
                <tbody>
                  {data.structures.map((s, i) => (
                    <tr key={i}>
                      <td data-label="Target table" className="ident font-medium">{s.table_name}</td>
                      <td data-label="Rows that feed it">{describeRows(s)}</td>
                      <td data-label="Status"><StatusBadge status={s.status} /></td>
                      <td data-label="From file" className="caption">{s.source_file}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </Panel>
          )}
          <Panel title="Code values" empty={data.code_values.length === 0 ? "No code-value mappings saved for this source system." : undefined}>
            <table className="data">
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
                    <td data-label="Source value" className="ident font-medium">{v.source_value}</td>
                    <td data-label="Target code" className="ident font-medium">{v.target_value}</td>
                    <td data-label="Status"><StatusBadge status={v.status} /></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </Panel>
        </>
      )}
    </div>
  );
}
