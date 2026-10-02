// Same-origin: Vite proxies /api in dev, vercel.json rewrites it in production.
const BASE = "/api/v1";

export const STATUSES = ["pending", "approved", "rejected"] as const;
export type Status = (typeof STATUSES)[number]; // what an admin can set
export type MappingStatus = Status | "auto_approved"; // auto_approved is only ever set on save

export type Health = { status: string; tables: number; writes: boolean; admin: boolean };
export type Code = { value: string; description: string };
export type TargetTable = {
  table: string;
  targets: string[];
  value_accuracy: { column: number; datatype: number };
  auto_approve?: number | null; // confidence from which an unchanged suggestion is approved on save; null = never
  mandatory?: string[]; // target columns that must be filled before a mapping can be saved
  coded?: Record<string, string>; // target column -> the code list it uses
  code_lists?: Record<string, Code[]>;
};

export type Params = Record<string, string | number>;
/** How one target column is filled: a rule over one or more source columns, or a constant over none. */
export type Assignment = { target: string; rule: string; sources: string[]; params: Params };
export type Outcome = { sample: string[]; misfits: { count: number; rows: number; examples: string[] } };
export type Planned = Assignment & Outcome & { confidence: number; basis: string; note: string };
export type Plan = {
  assignments: Planned[];
  unfilled: string[];
  mandatory_unfilled: string[];
  unused: string[];
  ranking: Record<string, { source: string; score: number }[]>; // per target: every source column, best first
  sources: { name: string; sample: string }[];
};
export type RuleCatalogue = {
  rules: { rule: string; family: string; sources: number | null; params: string[] }[];
  date_formats: string[];
  number_styles: string[];
};

export type ValueRow = { source_value: string; count: number; target_value: string | null; confidence: number; basis: string };
export type ColumnValues = { target: string; sources: string[]; code_name: string; distinct: number; too_many: boolean; values: ValueRow[] };
export type ValuePair = { target: string; source_value: string; target_value: string };
export type Mapping = Assignment & {
  id: number;
  source_system: string;
  source_file: string;
  status: MappingStatus;
  confidence: number | null;
};
export type ValueMapping = { id: number; source_system: string; code_name: string; source_value: string; target_value: string; status: Status };

async function request(path: string, init?: RequestInit): Promise<Response> {
  const r = await fetch(BASE + path, init);
  if (!r.ok) {
    const body = await r.json().catch(() => ({}));
    throw new Error(typeof body.detail === "string" ? body.detail : r.statusText);
  }
  return r;
}
const call = async <T,>(path: string, init?: RequestInit): Promise<T> => (await request(path, init)).json();

const auth = (token?: string): Record<string, string> => (token ? { Authorization: `Bearer ${token}` } : {});
const json = (method: string, body: unknown, token?: string): RequestInit => ({
  method,
  headers: { "Content-Type": "application/json", ...auth(token) },
  body: JSON.stringify(body),
});

function upload(file: File, extra: Record<string, string> = {}) {
  const body = new FormData();
  body.append("file", file);
  for (const [k, v] of Object.entries(extra)) body.append(k, v);
  return { method: "POST", body } satisfies RequestInit;
}

export const getHealth = () => call<Health>("/health");
export const getTables = () => call<TargetTable[]>("/tables");
export const getRules = () => call<RuleCatalogue>("/rules");

export const getPlan = (file: File, table: string, sourceSystem: string) =>
  call<Plan>(`/plan?table=${encodeURIComponent(table)}&source_system=${encodeURIComponent(sourceSystem)}`, upload(file));

// The calls below send the file again: the API keeps nothing between requests.
type Job = { file: File; table: string; assignments: Assignment[] };
const strip = (a: Assignment): Assignment => ({ target: a.target, rule: a.rule, sources: a.sources, params: a.params });
const job = (j: Job, extra: Record<string, string> = {}) =>
  upload(j.file, { table: j.table, assignments: JSON.stringify(j.assignments.map(strip)), ...extra });

/** What the given assignments produce on the file: sample outputs and the rows the rule does not fit. */
export const preview = (j: Job) => call<({ target: string } & Outcome)[]>("/preview", job(j));

export const valueSuggestions = (j: Job, sourceSystem: string) =>
  call<ColumnValues[]>("/value-suggestions", job(j, { source_system: sourceSystem }));

/** The backend keeps the whole upload, as in the article, for retraining. */
export const saveMappings = (j: Job, sourceSystem: string, values: ValuePair[]) =>
  call<{ added: number; auto_approved: number; pending: number; values_added: number }>(
    "/mappings", job(j, { source_system: sourceSystem, value_mappings: JSON.stringify(values) }));

/** The file in the target's shape, each column produced by its rule, codes translated. */
export const exportFile = async (j: Job, values: ValuePair[]) =>
  (await request("/export", job(j, { value_mappings: JSON.stringify(values) }))).blob();

/** The mapping as one INSERT ... SELECT in generic ANSI SQL, reading from the named staging table. */
export const sqlFile = async (j: Job, sourceSystem: string, stagingTable: string, values: ValuePair[]) =>
  (await request("/sql", job(j, { source_system: sourceSystem, staging_table: stagingTable, value_mappings: JSON.stringify(values) }))).blob();

// Read-only lookup of what a source system has saved
export type SourceSystem = { source_system: string; mappings: number; code_values: number };
export type Saved = {
  source_system: string;
  mappings: (Assignment & { status: MappingStatus; confidence: number | null; source_file: string })[];
  code_values: { code_name: string; source_value: string; target_value: string; status: Status }[];
};
export const getSourceSystems = () => call<SourceSystem[]>("/source-systems");
export const getSaved = (sourceSystem: string) => call<Saved>(`/saved?source_system=${encodeURIComponent(sourceSystem)}`);

// Admin
export const login = (password: string) => call<{ token: string }>("/login", json("POST", { password }));
export const getMappings = (token: string) => call<Mapping[]>("/mappings", { headers: auth(token) });
export const setStatusBulk = (token: string, ids: number[], status: Status) =>
  call<{ updated: number }>("/mappings/status", json("POST", { ids, status }, token));
export const deleteMappings = (token: string, ids: number[]) =>
  call<{ deleted: number; uploads_deleted: number }>("/mappings/delete", json("POST", { ids }, token));
export const setThreshold = (token: string, table: string, autoApprove: number | null) =>
  call<{ table: string; auto_approve: number | null }>(`/settings/${encodeURIComponent(table)}`, json("PUT", { auto_approve: autoApprove }, token));
export const getValueMappings = (token: string) => call<ValueMapping[]>("/value-mappings", { headers: auth(token) });
export const setValueStatus = (token: string, ids: number[], status: Status) =>
  call<{ updated: number }>("/value-mappings/status", json("POST", { ids, status }, token));
export const deleteValueMappings = (token: string, ids: number[]) =>
  call<{ deleted: number }>("/value-mappings/delete", json("POST", { ids }, token));
export const retrain = (token: string) => call<TargetTable[]>("/train", { method: "POST", headers: auth(token) });
