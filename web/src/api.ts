// Same-origin: Vite proxies /api in dev, vercel.json rewrites it in production.
const BASE = "/api/v1";

export const STATUSES = ["pending", "approved", "rejected"] as const;
export type Status = (typeof STATUSES)[number];

export type Health = { status: string; tables: number; writes: boolean; admin: boolean };
export type TargetTable = { table: string; targets: string[]; value_accuracy: { column: number; datatype: number } };
export type Suggestion = {
  source_column: string;
  sample: string;
  datatype: string;
  target: string;
  confidence: number;
  basis: string;
  other_candidates: string;
  candidates: { target: string; score: number }[];
};
export type Mapping = { id: number; source_file: string; source_column: string; target: string; status: Status };

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  const r = await fetch(BASE + path, init);
  if (!r.ok) {
    const body = await r.json().catch(() => ({}));
    throw new Error(typeof body.detail === "string" ? body.detail : r.statusText);
  }
  return r.json();
}

const json = (method: string, body: unknown, token?: string): RequestInit => ({
  method,
  headers: { "Content-Type": "application/json", ...auth(token) },
  body: JSON.stringify(body),
});

const auth = (token?: string): Record<string, string> => (token ? { Authorization: `Bearer ${token}` } : {});

function upload(file: File, extra: Record<string, string> = {}) {
  const body = new FormData();
  body.append("file", file);
  for (const [k, v] of Object.entries(extra)) body.append(k, v);
  return { method: "POST", body } satisfies RequestInit;
}

export const getHealth = () => call<Health>("/health");
export const getTables = () => call<TargetTable[]>("/tables");

export const predict = (file: File, table: string, header: boolean) =>
  call<Suggestion[]>(`/predict?table=${encodeURIComponent(table)}&header=${header}`, upload(file));

/** The file goes along: the backend keeps the whole upload, as in the article, for retraining. */
export const saveMappings = (file: File, table: string, header: boolean, mappings: { source_column: string; target: string }[]) =>
  call<{ added: number }>("/mappings", upload(file, { table, header: String(header), mappings: JSON.stringify(mappings) }));

// Admin
export const login = (password: string) => call<{ token: string }>("/login", json("POST", { password }));
export const getMappings = (token: string) => call<Mapping[]>("/mappings", { headers: auth(token) });
export const setStatus = (token: string, id: number, status: Status) =>
  call<{ id: number; status: Status }>(`/mappings/${id}`, json("PATCH", { status }, token));
export const setStatusBulk = (token: string, ids: number[], status: Status) =>
  call<{ updated: number; status: Status }>("/mappings/status", json("POST", { ids, status }, token));
export const deleteMappings = (token: string, ids: number[]) =>
  call<{ deleted: number; uploads_deleted: number }>("/mappings/delete", json("POST", { ids }, token));
export const retrain = (token: string) => call<TargetTable[]>("/train", { method: "POST", headers: auth(token) });
