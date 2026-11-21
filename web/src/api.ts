// Same-origin: Vite proxies /api in dev, vercel.json rewrites it in production.
const BASE = "/api/v1";

export const STATUSES = ["pending", "approved", "rejected"] as const;
export type Status = (typeof STATUSES)[number]; // what an admin can set
export type MappingStatus = Status | "auto_approved"; // auto_approved is only ever set on save

export type Health = { status: string; tables: number; writes: boolean; admin: boolean; describe: boolean; logical_names: boolean }; // describe: rules can be built from words; logical_names: they are scored
export type Code = { value: string; description: string };
export type TargetTable = {
  table: string;
  targets: string[];
  auto_approve: number | null; // confidence from which an unchanged suggestion is approved on save; null = never
  mandatory: string[]; // target columns that must be filled before a mapping can be saved
  keys: string[]; // what identifies a row: the table's output holds one row per key
  coded: Record<string, string>; // target column -> the code list it uses
  code_lists: Record<string, Code[]>;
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
  fits_none: string[]; // unused columns that look like one of a family of lookalike targets and fit none of them well
  hints?: Record<string, string>; // what the specification says of a column under a condition ("Defaulted to English. if none applicable")
  held?: Record<string, "na" | "derived">; // target columns the specification says are not mapped here, or are worked out: not filled by matching
  ranking: Record<string, Ranked[]>; // per target: every source column, best first
  sources: { name: string; sample: string }[]; // the columns the table's rules can read
  rows: number; // how many rows of the file feed the table
  offered: string[]; // the columns the suggestions were made from
  names_unavailable?: boolean; // logical names were to be compared and the service did not answer
  join?: Join | null;
};
// The best few of a ranking also say what the score was made of: the share of values voting for the target, how alike
// the names are, how much of the column is labels of its code list, the two logical-name terms, and how alike what the
// values say is to what the target's say (null = left out).
export type Ranked = { source: string; score: number; votes?: number | null; name?: number | null; labels?: number | null; field?: number | null; table?: number | null; meaning?: number | null };
export type RuleCatalogue = {
  bands?: { high: number; medium: number }; // the confidences from which a suggestion is shown as High and as Medium
  rules: { rule: string; family: string; sources: number | null; params: string[] }[];
  date_formats: string[];
  number_styles: string[];
};

// Which rows of the file feed a table: only those a filter selects, and one per member of a repeating group.
export type RowFilter = { column: string; values: string[] };
export type Group = { members: string[][] }; // the columns of each repeat, in the same order; rules read the first
// main: with several files, the source object whose file gives the table its rows
export type Structure = { filter: RowFilter | null; group: Group | null; main?: string };
// How a table's rows are put together from several files: per looked-up file, the columns it is joined on,
// the main rows that found no partner in it and the rows added because a row found several.
export type Join = { main: string; files: Record<string, { path: string; no_partner: number; extra_rows: number }> };
/** One target table's part of a request. */
export type TableJob = Structure & { table: string; assignments: Assignment[]; value_mappings?: ValuePair[]; notes?: Record<string, string> };
export type Numbered = { template: string; columns: Record<string, string> }; // "collateral # type" -> {1: name, 2: name}
export type SuggestedTable = Structure & { table: string; suggested: boolean; basis: string; matched: number; own: string[] };
export type Suggestion = {
  unwrapped?: boolean; // every line was one quoted value holding the real line (an Excel re-save): read from inside
  read_as?: string; // a mainframe file: the record format it was read as (fixed, rdw, bdw, occurs)
  tables: SuggestedTable[]; // every target table, the likely ones first
  columns: string[];
  rows: number;
  not_migrated: string[]; // columns an admin approved as left out for this source system
  filter_values: Record<string, string[]>; // columns that could route rows, with their values
  numbered: Numbered[]; // columns that differ only in a number: candidates for a repeating group
  source_object: string; // the source object the file was taken for ("" = none): its dictionary gives logical names, key and mandatory columns
  source_objects: { object: string; name: string }[]; // every source object there is a dictionary for
  files?: { object: string; name: string; rows: number; columns: string[] }[]; // several files: what each one is, in the order sent
  links?: { from: string; columns: string[]; to: string; to_columns: string[] }[]; // what the dictionaries declare between them
};
export type TableReport = {
  table: string;
  rows: number;
  written: number;
  blank_key: number;
  duplicates: number;
  conflicts: number;
  conflict_examples: { key: Record<string, string>; differs: Record<string, string[]> }[];
  mandatory_unfilled: string[];
  blank_mandatory: Record<string, number>; // mandatory target column -> rows that leave it blank
  type_misfits: Record<string, { count: number; why: string; examples: string[] }>; // target column -> values its declared type will not take
  join?: Join | null;
  declared?: Record<string, string>; // target column -> what the source's dictionary declares that may not fit it
};
// source_blank: columns the source's own dictionary calls mandatory -> rows of the file that leave them blank
export type Check = { unused: string[]; tables: TableReport[]; source_blank: Record<string, number> };

export type ValueRow = { source_value: string; count: number; target_value: string | null; confidence: number; basis: string };
export type ColumnValues = { target: string; sources: string[]; code_name: string; distinct: number; too_many: boolean; values: ValueRow[] };
export type ValuePair = { target: string; source_value: string; target_value: string };
export type Mapping = Assignment & {
  note: string; // what the reviewer wanted said about it
  names?: Record<string, string>; // the source columns' names in words, as the reviewer had them when it was saved
  id: number;
  source_system: string;
  source_file: string;
  status: MappingStatus;
  confidence: number | null;
};
export type ValueMapping = { id: number; source_system: string; code_name: string; source_value: string; target_value: string; status: Status };
export type SavedStructure = { table_name: string; filter: RowFilter | null; group: Group | null; status: Status; source_file: string };
export type StoredStructure = SavedStructure & { id: number; source_system: string };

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

// The source object the uploader has said the file is: sent with every call that sends the file. "" = let the server tell.
let sourceObject = "";
// the source objects a dictionary describes, by name: offered before a file is read
export const getSourceObjects = () => call<{ object: string; name: string }[]>("/source-objects");
export const setSourceObject = (object: string) => {
  sourceObject = object;
};

// What the reviewer accepted as each column's name in words: sent with every call that sends the file. {} = none.
let sourceNames: Record<string, string> = {};
export const setSourceNames = (names: Record<string, string>) => {
  sourceNames = names;
};

// The files of the upload after the first: what is looked up from a table's main file. Sent with every call that sends the file.
let moreFiles: File[] = [];
export const setMoreFiles = (files: File[]) => {
  moreFiles = files;
};

function upload(file: File, extra: Record<string, string> = {}) {
  const body = new FormData();
  body.append("file", file);
  for (const f of moreFiles) body.append("more", f);
  if (sourceObject) body.append("source_object", sourceObject);
  if (Object.keys(sourceNames).length) body.append("source_names", JSON.stringify(sourceNames));
  if (reading) body.append("reading", reading);
  for (const [k, v] of Object.entries(extra)) body.append(k, v);
  return { method: "POST", body } satisfies RequestInit;
}

export const getHealth = () => call<Health>("/health");
export const getTables = () => call<TargetTable[]>("/tables");
export const getRules = () => call<RuleCatalogue>("/rules");

// The calls below send the file every time: the API keeps nothing between requests.
const strip = (a: Assignment): Assignment => ({ target: a.target, rule: a.rule, sources: a.sources, params: a.params });
const tables = (jobs: TableJob[]) => JSON.stringify(jobs.map((j) => ({ ...j, assignments: j.assignments.map(strip) })));

/** Which target tables the file seems to feed, and how its rows are routed to each. */
export const suggestTables = (file: File, sourceSystem: string) => call<Suggestion>("/suggest", upload(file, { source_system: sourceSystem }));

/** Each column's name in words, as proposed: from the source dictionary, the glossary, or (job) the language model. */
export type ProposedName = { column: string; name: string; by: "dictionary" | "remembered" | "glossary" | "model" | "" };
export const proposeNames = (file: File, sourceSystem: string) =>
  call<{ columns: ProposedName[]; job: string | null; estimate: number | null }>("/source-names", upload(file, { source_system: sourceSystem }));
// left: about how many seconds the model still needs, by how long it took per column last time (null the first time)
export const namesJob = (id: string) => call<{ names: Record<string, string>; done: boolean; message: string; left: number | null }>(`/source-names/${id}`);

/** The suggested way to fill one table; jobs names every table the file feeds, with its structure. */
export const getPlan = (file: File, table: string, sourceSystem: string, jobs: TableJob[]) =>
  call<Plan>("/plan", upload(file, { table, source_system: sourceSystem, tables: tables(jobs) }));

/** What the given assignments produce on the file: sample outputs and the rows the rule does not fit. */
export const preview = (file: File, job: TableJob) => call<({ target: string } & Outcome)[]>("/preview", upload(file, { tables: tables([job]) }));

/** Across all tables: source columns nothing uses, rows read and written, keys whose rows disagree. */
export const check = (file: File, jobs: TableJob[]) => call<Check>("/check", upload(file, { tables: tables(jobs) }));

// Rows for the reviewer to look at: the table as written ("output"), or the rows behind something reported of a target
export type RowsShown = { columns: string[]; rows: string[][]; total: number };
export const getRows = (file: File, job: TableJob, what: "output" | "rule" | "blank" | "unfit", target = "") =>
  call<RowsShown>("/rows", upload(file, { tables: tables([job]), table: job.table, what, target }));

// Rules from instructions in words: a request starts a job (the model takes seconds per line), then its progress is asked for.
export type Described = { lines: { line: string; status: "ok" | "unsupported" | "failed"; assignment?: Assignment; message?: string }[]; total: number; done: boolean };
/** No instructions: only has the model read this table and file, so the first real answer comes sooner. */
export const startDescribe = (file: File, job: TableJob, instructions: string) =>
  call<{ id: string }>("/describe", upload(file, { table: job.table, tables: tables([job]), instructions }));
export const getDescribed = (id: string) => call<Described>(`/describe/${id}`);

export const valueSuggestions = (file: File, job: TableJob, sourceSystem: string) =>
  call<ColumnValues[]>("/value-suggestions", upload(file, { tables: tables([job]), source_system: sourceSystem }));

/** Stores one table's part; every table is checked first. The backend keeps the whole upload, as in the article, for retraining. */
export const saveMappings = (file: File, jobs: TableJob[], table: string, sourceSystem: string, notMigrated: string[]) =>
  call<{ added: number; auto_approved: number; pending: number; values_added: number; structure_added: number; not_migrated_added: number }>(
    "/mappings", upload(file, { tables: tables(jobs), table, source_system: sourceSystem, not_migrated: JSON.stringify(notMigrated) }));

/** The file in the targets' shape: a CSV for one table, a zip of CSVs for several. */
export const exportFile = async (file: File, jobs: TableJob[]) => (await request("/export", upload(file, { tables: tables(jobs) }))).blob();

// The databases the SQL can be written for. Only the generic and the PostgreSQL forms are ever run (in tests); each file says so.
export const DIALECTS: [string, string][] = [["ansi", "ANSI SQL"], ["postgresql", "PostgreSQL"], ["oracle", "Oracle (never run)"], ["db2", "DB2 LUW (never run)"]];
/** The mapping as SQL, one INSERT ... SELECT per table, reading from the named staging table. */
export const sqlFile = async (file: File, jobs: TableJob[], sourceSystem: string, stagingTable: string, dialect = "ansi") =>
  (await request("/sql", upload(file, { tables: tables(jobs), source_system: sourceSystem, staging_table: stagingTable, dialect }))).blob();
/** What happens to the file's rows under the mapping, as an Excel workbook: read, written, left out and why. */
export const reconciliationFile = async (file: File, jobs: TableJob[], sourceSystem: string) =>
  (await request("/reconciliation", upload(file, { tables: tables(jobs), source_system: sourceSystem }))).blob();

// A mapping specification read for import: a row has a rule (read exactly, or a plain copy) or an instruction for the rule builder
export type SpecRow = { table: string; column: string; sources: string[]; rule: string; params: Params; instruction: string; note: string };
export type SpecRead = { own: boolean; headings: string[]; roles: Record<string, string>; rows: SpecRow[]; sheets: string[]; sheet: string };
export const readSpecification = (file: File, roles?: Record<string, string>, sheet?: string) => {
  const body = new FormData();
  body.append("file", file);
  if (roles) body.append("roles", JSON.stringify(roles));
  if (sheet) body.append("sheet", sheet);
  return call<SpecRead>("/specification/read", { method: "POST", body });
};

// Drafts: work in progress kept on the server, listed per source system and open to whoever names it
export type DraftInfo = { id: number; source_system: string; files: string[]; size: number; updated_at: string };
export const getDrafts = (sourceSystem: string) => call<DraftInfo[]>(`/drafts?source_system=${encodeURIComponent(sourceSystem)}`);
export const getAllDrafts = (token: string) => call<DraftInfo[]>("/drafts/all", { headers: auth(token) });
/** Keeps the files (the first and those set by setMoreFiles) with the page's state; the id to go on with. */
export const startDraft = (file: File, sourceSystem: string, state: string) => call<{ id: number }>("/drafts", upload(file, { source_system: sourceSystem, state }));
export const keepDraft = (id: number, state: string) => call<{ id: number }>(`/drafts/${id}`, json("PUT", { state }));
export const openDraft = (id: number) => call<{ id: number; source_system: string; files: string[]; state: string }>(`/drafts/${id}`);
export const draftFile = async (id: number, n: number, name: string) => new File([await (await request(`/drafts/${id}/files/${n}`)).blob()], name, { type: "text/csv" });
export const deleteDraft = (id: number) => call<{ deleted: number }>(`/drafts/${id}`, { method: "DELETE" });

// Read-only lookup of what a source system has saved
export type SourceSystem = { source_system: string; mappings: number; code_values: number; table_choices: number; files: number };
export type Saved = {
  source_system: string;
  mappings: (Assignment & { status: MappingStatus; confidence: number | null; source_file: string })[];
  notes: Record<string, string>; // target column -> the reviewer's note
  structures: SavedStructure[];
  code_values: { code_name: string; source_value: string; target_value: string; status: Status }[];
};
export const getSourceSystems = () => call<SourceSystem[]>("/source-systems");
export const getSaved = (sourceSystem: string) => call<Saved>(`/saved?source_system=${encodeURIComponent(sourceSystem)}`);
/** The mapping specification of a source system as an Excel workbook: what has been saved, with where each decision stands. */
export const specificationFile = async (sourceSystem: string) => (await request(`/saved/specification?source_system=${encodeURIComponent(sourceSystem)}`)).blob();

/** Everything for the ETL team in one zip, from approved mappings only: the specification, SQL per table, the code crosswalks. */
export const packageFile = async (sourceSystem: string, dialect: string) =>
  (await request(`/saved/package?source_system=${encodeURIComponent(sourceSystem)}&dialect=${dialect}`)).blob();

// Admin
export type ServiceStatus = {
  model_run: string; trained: string; tables: number; columns: number; waiting: string[]; services: { name: string; state: string }[];
  saving: boolean; source_systems: number; mappings: number; drafts: number;
};
export type Progress = { source_system: string; table: string; columns: number | null; mapped: number; approved: number; pending: number; rejected: number; mandatory_unfilled: string[] };
export const getStatus = (token: string) => call<ServiceStatus>("/status", { headers: auth(token) });
export const getProgress = (token: string) => call<Progress[]>("/progress", { headers: auth(token) });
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
export const getStructures = (token: string) => call<StoredStructure[]>("/structures", { headers: auth(token) });
export const setStructureStatus = (token: string, ids: number[], status: Status) =>
  call<{ updated: number }>("/structures/status", json("POST", { ids, status }, token));
export const deleteStructures = (token: string, ids: number[]) => call<{ deleted: number }>("/structures/delete", json("POST", { ids }, token));
/** Everything saved for these source systems, for good. */
export const deleteSourceSystems = (token: string, sourceSystems: string[]) =>
  call<{ mappings: number; code_values: number; table_choices: number; files: number }>(
    "/source-systems/delete", json("POST", { source_systems: sourceSystems }, token));
// Examples an admin gives the rule builder for a table: an instruction and the rule it should give
export type RuleAnswer = { target: string; rule: string; sources: string[]; params: Params; then?: { rule: string; params: Params }[] };
// How single values are read: the linear model on character n-grams, or a character-level CNN where PyTorch is installed.
export type ValueModels = { chosen: string; in_use: string; models: { kind: string; name: string; available: boolean }[] };

// The hand-set weights and thresholds (weights.json): each set an admin proposed, scored on the bench before it is applied
export type WeightSpec = { group: string; value: number; min: number; max: number; what: string };
export type Figures = Record<string, { right: number; placed: number; "with a target": number }>;
export type WeightSet = {
  id: number; weights: Record<string, number>; note: string; status: "scoring" | "scored" | "failed";
  bench: { "this set"?: Figures; "in force"?: Figures; error?: string } | null; created_at: string; applied_at: string;
};
export type Weights = { specs: Record<string, WeightSpec>; defaults: Record<string, number>; in_force: { set: number | null; weights: Record<string, number> }; sets: WeightSet[] };
export const getWeights = (token: string) => call<Weights>("/weights", { headers: auth(token) });
export const proposeWeights = (token: string, weights: Record<string, number>, note: string) => call<Weights>("/weights", json("POST", { weights, note }, token));
export const applyWeights = (token: string, setId: number | null) => call<Weights>("/weights/apply", json("POST", { set_id: setId }, token));
export const exportWeights = (token: string) => call<{ set: number | null; model_run: string; weights: Record<string, number> }>("/weights/export", { headers: auth(token) });
export const getValueModel = (token: string) => call<ValueModels>("/value-model", { headers: auth(token) });
export const setValueModel = (token: string, kind: string) => call<ValueModels>("/value-model", json("PUT", { kind }, token));
export type Family = { what: string; columns: string[] };
export type Families = { families: Record<string, Family[]>; model: boolean };
export const getFamilies = (token: string) => call<Families>("/families", { headers: auth(token) });
export const setFamilies = (token: string, table: string, groups: Family[]) => call<Families>(`/families/${encodeURIComponent(table)}`, json("PUT", { groups }, token));
export const proposeFamilies = (token: string, table: string) => call<{ id: string }>(`/families/${encodeURIComponent(table)}/propose`, { method: "POST", headers: auth(token) });
export const getProposed = (id: string) => call<{ groups: Family[]; problem: string; done: boolean }>(`/describe/${id}`);
export const getWaiting = (token: string) => call<string[]>("/waiting", { headers: auth(token) }); // what counts only once the model is retrained
export type RuleExamples = { examples: { id: number; table: string; instruction: string; answer: RuleAnswer }[]; max: number };
export const getRuleExamples = (token: string) => call<RuleExamples>("/rule-examples", { headers: auth(token) });
export const addRuleExample = (token: string, table: string, instruction: string, answer: RuleAnswer) =>
  call<RuleExamples>("/rule-examples", json("POST", { table, instruction, answer }, token));
export const deleteRuleExample = (token: string, id: number) => call<RuleExamples>(`/rule-examples/${id}`, { method: "DELETE", headers: auth(token) });

// What reviewers did with what was suggested: per save, and in total
export type Changes = {
  saves: { source_system: string; table: string; file: string; model_run: string; suggested: number; kept: number;
           rows: { target: string; outcome: "changed" | "removed" | "added"; suggested: string; saved: string; confidence: number | null }[] }[];
  by_confidence: { band: string; kept: number; changed: number; removed: number }[];
  by_table: { table: string; kept: number; changed: number; removed: number; added: number }[];
};
export const getChanges = (token: string) => call<Changes>("/changes", { headers: auth(token) });

// Target tables: those the model is trained on, where each comes from, and the ones an admin adds
export type Targets = { demo: boolean; zip: { files: number; mb: number }; tables: { table: string; origin: "demo" | "repository" | "uploaded"; columns: number; mappings: number; waiting: "" | "added" | "removed"; data: boolean;
  repeats: { learned: boolean | null; set: boolean | null } }[] }; // several rows per parent: what the data showed, and what an admin set
export const getTargets = (token: string) => call<Targets>("/targets", { headers: auth(token) });
// Several target tables in one zip: one workbook per table, named after it, with a dictionary sheet and a data sheet.
export type ZipFile = {
  file: string; table: string; columns: number; rows: number; kept: number; code_lists: number; problem: string;
  replaces: boolean | "repository" | "demo"; // an uploaded table of this name, or one that comes with the application
  note: string; // what is missing from a table that will be added: a CSV is the data alone
  prose?: boolean; // a PDF or Word document with no table of fields: the model can read them from its words
  detail?: { columns: { column: string; name: string; datatype: string; length: string; code: string }[]; codes: Record<string, string[]> }; // to look inside before adding
};
export type ZipRead = { roles: Record<string, string>; headings: string[]; files: ZipFile[]; sample_rows: number };
// several files chosen at once go as one upload; the server reads each, or each file of a zip
const zipBody = (files: File[], roles?: Record<string, string>, tables?: string[]) => {
  const body = new FormData();
  files.forEach((f) => body.append("file", f));
  if (roles) body.append("roles", JSON.stringify(roles));
  if (tables) body.append("tables", JSON.stringify(tables));
  return body;
};
export const readTargetZip = (token: string, files: File[], roles?: Record<string, string>) =>
  call<ZipRead>("/targets/zip/read", { method: "POST", body: zipBody(files, roles), headers: auth(token) });
export const uploadTargetZip = (token: string, files: File[], roles: Record<string, string>, tables: string[]) =>
  call<Targets & { added: string[]; left_out: { file: string; problem: string }[] }>("/targets/zip", { method: "POST", body: zipBody(files, roles, tables), headers: auth(token) });
// Data CSVs for target tables added from their metadata, paired by name.
// guess: the table the file's name suggests ("" if none); the admin pairs each file with a table.
export type DataFile = { file: string; guess: string; columns: string[]; rows: number; kept: number; problem: string };
export type DataRead = { files: DataFile[]; tables: Record<string, { columns: string[]; data: boolean }>; sample_rows: number };
export const readTargetData = (token: string, files: File[]) => call<DataRead>("/targets/data/read", { method: "POST", body: zipBody(files), headers: auth(token) });
export const uploadTargetData = (token: string, files: File[], pairs: Record<string, string>) => {
  const body = zipBody(files);
  body.append("pairs", JSON.stringify(pairs));
  return call<Targets & { added: string[]; left_out: { file: string; problem: string }[]; dropped: Record<string, string[]> }>("/targets/data", { method: "POST", body, headers: auth(token) });
};
// a target table kept from its columns as rows: the model's reading of a document, checked
export const keepTarget = (token: string, table: string, rows: FieldRow[]) =>
  call<Targets>(`/targets/${encodeURIComponent(table)}`, json("PUT", { rows }, token));
export const deleteTarget = (token: string, table: string) => call<Targets>(`/targets/${encodeURIComponent(table)}`, { method: "DELETE", headers: auth(token) });
export const setDemoTables = (token: string, on: boolean) => call<Targets>("/targets/demo", json("PUT", { on }, token));
export const setRepeats = (token: string, table: string, several: boolean | null) =>
  call<Targets>(`/targets/${encodeURIComponent(table)}/repeats`, json("PUT", { several }, token));

// Source dictionaries: what each source object's columns are, and which column refers to which of another object
// One column of a dictionary, in the form every dictionary is kept in. key and mandatory: "Y" or "".
export type DictionaryRow = { column: string; name: string; key: string; mandatory: string; datatype: string; length: string; refers: string };
export type Dictionary = {
  object: string; name: string; origin: "file" | "admin"; columns: number; key: string[]; mandatory: string[]; refers: Record<string, string>; rows: DictionaryRow[];
};
export const getDictionaries = (token: string) => call<Dictionary[]>("/dictionaries", { headers: auth(token) });
// Several dictionaries read at once, as target tables are: one per source object, named after its file
export type DictionaryFile = {
  file: string; object: string; rows: DictionaryRow[]; replaces: boolean; problem: string; prose: boolean;
  copybook?: string; labels?: number; redefines?: string[]; // a COBOL copybook: its text, fields with 88-level values, layouts not read
};
export type DictionaryFilesRead = { roles: Record<string, string>; headings: string[]; files: DictionaryFile[] };
export const readDictionaryFiles = (token: string, files: File[], roles?: Record<string, string>) =>
  call<DictionaryFilesRead>("/dictionaries/files/read", { method: "POST", body: zipBody(files, roles), headers: auth(token) });

// The fields a PDF or Word document describes in words, as the language model reads them (minutes): name is the
// document within the upload. Asked in the background and waited for here.
export type FieldRow = { column: string; name: string; datatype: string; length: string };
export const readFields = async (token: string, files: File[], name: string): Promise<FieldRow[]> => {
  const body = zipBody(files);
  body.append("name", name);
  const { job } = await call<{ job: string }>("/documents/fields", { method: "POST", body, headers: auth(token) });
  for (;;) {
    await new Promise((r) => setTimeout(r, 3000));
    const state = await call<{ rows: FieldRow[]; done: boolean; message: string }>(`/documents/fields/${job}`, { headers: auth(token) });
    if (state.done) {
      if (state.message) throw new Error(state.message);
      return state.rows;
    }
  }
};
// copybook: the text it was read from; "" for a dictionary read from another file; undefined for an edit (the object keeps its copybook)
export const keepDictionary = (token: string, object: string, name: string, rows: DictionaryRow[], copybook?: string) =>
  call<Dictionary[]>(`/dictionaries/${encodeURIComponent(object)}`, json("PUT", { name, rows, ...(copybook === undefined ? {} : { copybook }) }, token));

// A mainframe file is read with its source object's copybook, as chosen for the file: "code page,record format,floats"
let reading = "";
export const setReading = (how: string) => {
  reading = how;
};
export type Copybooks = {
  objects: { object: string; name: string }[]; code_pages: Record<string, string>; record_formats: Record<string, string>; floats: Record<string, string>;
};
export const getCopybooks = () => call<Copybooks>("/copybooks");
export const deleteDictionary = (token: string, object: string) =>
  call<Dictionary[]>(`/dictionaries/${encodeURIComponent(object)}`, { method: "DELETE", headers: auth(token) });

// The glossary: short forms written out before column names are compared (dcmnt = document)
export type GlossaryEntry = { short: string; full: string; origin: string; edited: boolean }; // full "" = switched off
export const getGlossary = (token: string) => call<GlossaryEntry[]>("/glossary", { headers: auth(token) });
export const setGlossaryEntry = (token: string, short: string, full: string) =>
  call<GlossaryEntry[]>(`/glossary/${encodeURIComponent(short)}`, json("PUT", { full }, token));
export const resetGlossaryEntry = (token: string, short: string) =>
  call<GlossaryEntry[]>(`/glossary/${encodeURIComponent(short)}`, { method: "DELETE", headers: auth(token) });
// Logical names: what a table or column is called in words. An edit counts once the models are retrained.
export type NamedColumn = { column: string; name: string; origin: string }; // origin: "file" or "admin"
export type NamedTable = { table: string; name: string; origin: string; columns: NamedColumn[] };
export type LogicalNames = { target: NamedTable[]; source: NamedTable[]; pending: boolean }; // pending: edits wait for a retrain
export const getNames = (token: string) => call<LogicalNames>("/names", { headers: auth(token) });
/** name null = forget the edit: back to what the files say. column "" = the table's own name. */
export const setName = (token: string, side: "source" | "target", table: string, column: string, name: string | null) =>
  call<LogicalNames>("/names", json("POST", { side, table, column, name }, token));
/** A CSV of side, table, column, name: every row that differs from what is so becomes an edit. */
export const importNames = (token: string, file: File) => {
  const body = new FormData();
  body.append("file", file);
  return call<LogicalNames & { updated: number; unchanged: number; refused: number; refused_examples: string[] }>("/names/import", { method: "POST", body, headers: auth(token) });
};
export const retrain = (token: string) => call<{ tables: number; model_run: string }>("/train", { method: "POST", headers: auth(token) });
