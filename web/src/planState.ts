import { preview } from "./api";
import type { Assignment, ColumnValues, Outcome, Plan, Planned, Structure, TableJob, ValuePair, ValueRow } from "./api";
import type { Tone } from "./MappingDiagram";
import { DEFAULT_PARAMS, keyOf } from "./ruleText";

// What the mapping screen keeps per target table, and the edits that can be made to it. Shared by
// the overview (all tables in one picture) and the per-table view.

export const pct = (x: number) => `${Math.round(x * 100)}%`;

export type Level = "approved" | "high" | "medium" | "low";
export const LEVEL_LABEL: Record<Level, string> = { approved: "Approved rule", high: "High", medium: "Medium", low: "Low — check" };
const band = (approved: boolean, confidence: number, high: number, medium: number): Level =>
  approved ? "approved" : confidence >= high ? "high" : confidence >= medium ? "medium" : "low";
export const HEADER_ONLY = "header only"; // chosen from the header while the values do not look like that target
export const VALUES_ONLY = "values only"; // chosen by the value network alone: the header matches nothing
export const APPROVED = "approved earlier"; // already approved for this source system
export const ELSEWHERE = "approved for another source system"; // a hint, not a rule
export const GENERATED = "generated"; // a running number where no source column fits: the reviewer sets its start
export const DESCRIBED = "described"; // built by the language model from the reviewer's words: to be checked
export const IMPORTED = "imported"; // brought in from a mapping specification: to be checked
const DOUBT_SCORE = 0.3; // a described rule is questioned when the app's own matching scores its column under this for the target
export const BESIDE = "spread of values"; // chosen among lookalike dates by how they stand to each other in a row: order, gap, how often filled
export const FAMILY = "lookalike columns"; // chosen among target columns that look alike, by what each is like: check which
export const SPEC_DEFAULT = "specification default"; // the constant the specification defaults a column to: never approved automatically
export const REMEMBERED = "remembered"; // like a column approved before in this source system: never approved automatically
export const ONE_SIDED = [HEADER_ONLY, VALUES_ONLY, BESIDE, FAMILY, SPEC_DEFAULT, REMEMBERED];
// Column suggestions: High from 0.8, Low below 0.6. Measured with bench.py (three seeds): on simulated
// sources with headers that say something, 1,369 placements at 0.8 and above, 11 wrong; of the 1,301
// resting on header and values, 2 wrong. On the two sample files, 28 placements at 0.6 and above, none
// wrong; the three wrong ones were all below 0.6.
export const BANDS = { high: 0.8, medium: 0.6 }; // as the server's weights say (page.HIGH, page.MEDIUM), once the rule catalogue is read
export const levelOf = (r: { basis: string; confidence: number }) => band(r.basis === APPROVED, r.confidence, BANDS.high, BANDS.medium);
// Code values: the score is how the label matched (1 exact, 0.95 a word, 0.85 initials, 0.8 a prefix, 0.7 one letter).
export const valueLevel = (v: ValueRow) => band(v.basis === "approved earlier", v.confidence, 0.8, 0.5);

// One filled target column on screen. `suggested` is what the planner proposed for it (absent when
// the reviewer filled a target the planner had left empty); `error` is why the rule cannot run as edited.
// `checked`: the reviewer has ticked the rule as looked at; changing the rule unticks it.
export type Row = Planned & { suggested?: Planned; error?: string; checked?: boolean };
export type CodeRow = ValueRow & { chosen: string }; // chosen = the target code picked for this value; "" = leave as it is
export type CodeColumn = Omit<ColumnValues, "values"> & { values: CodeRow[] };
export type TableState = {
  table: string;
  structure: Structure; // which rows of the file feed the table
  plan: Plan;
  rows: Row[];
  codes: CodeColumn[] | null; // null = not asked for yet (or stale)
  notes?: Record<string, string>; // target -> what the reviewer wants said about it; kept on save
};
/** Change one table's state. Always a function of the current state: answers from the server arrive late. */
export type Update = (table: string, change: (s: TableState) => TableState) => void;

export const edited = (r: Row) => !r.suggested || keyOf(r) !== keyOf(r.suggested);
export const needsCheck = (r: Row) =>
  !!r.error || r.misfits.count > 0 || r.basis === DESCRIBED || r.basis === IMPORTED || (!edited(r) && (["medium", "low"].includes(levelOf(r)) || [...ONE_SIDED, ELSEWHERE, GENERATED].includes(r.basis)));
/** The colour of a line in the picture. */
export const toneOf = (r: Row): Tone => {
  if (r.error) return "bad";
  if (edited(r)) return "info";
  const level = levelOf(r);
  return level === "low" ? "bad" : level === "medium" || needsCheck(r) ? "warn" : "good";
};

export const valuePairs = (s: TableState): ValuePair[] =>
  (s.codes ?? []).flatMap((c) => c.values.filter((v) => v.chosen).map((v) => ({ target: c.target, source_value: v.source_value, target_value: v.chosen })));
export const valuesEdited = (s: TableState) => (s.codes ?? []).some((c) => c.values.some((v) => v.chosen !== (v.target_value ?? "")));
/** The table's part of a request to the server. */
export const jobOf = (s: TableState): TableJob => ({ table: s.table, ...s.structure, assignments: s.rows, value_mappings: valuePairs(s), notes: s.notes ?? {} });

/** The first member's column for any column of the table's repeating group; other columns as they are. */
export function canonical(structure: Structure, source: string): string {
  const members = structure.group?.members ?? [];
  for (const m of members) {
    const i = m.indexOf(source);
    if (i >= 0) return members[0][i];
  }
  return source;
}

/** The file's columns a table uses: what its rules read (a grouped column counts in every member) and what its row filter reads. */
export function usedColumns(s: TableState): Set<string> {
  const members = s.structure.group?.members ?? [];
  const out = new Set<string>();
  for (const r of s.rows)
    for (const c of r.sources) {
      const i = members.length ? members[0].indexOf(c) : -1;
      if (i >= 0) members.forEach((m) => out.add(m[i]));
      else out.add(c);
    }
  if (s.structure.filter) out.add(s.structure.filter.column);
  return out;
}

const BLANK = { confidence: 0, basis: "", note: "", sample: [], misfits: { count: 0, rows: 0, examples: [] } };

/** The edits a reviewer can make to one table. arity: how many source columns a rule reads (null = any number). */
export function editor(file: File, s: TableState, update: Update, arity: (rule: string) => number | null) {
  const set = (change: (cur: TableState) => TableState) => update(s.table, change);
  // after a change, ask the server what the assignment now produces
  const refresh = async (a: Assignment) => {
    let outcome: Partial<Outcome> & { error?: string };
    try {
      outcome = { ...(await preview(file, { table: s.table, ...s.structure, assignments: [a] }))[0], error: undefined };
    } catch (e) {
      outcome = { sample: [], error: (e as Error).message };
    }
    // only if the row still holds this very assignment: a later edit may have overtaken the answer
    set((cur) => ({ ...cur, rows: cur.rows.map((r) => (r.target === a.target && keyOf(r) === keyOf(a) ? { ...r, ...outcome } : r)) }));
  };
  const put = (next: Row) => {
    set((cur) => ({
      ...cur,
      codes: null, // code values were suggested for the old assignments
      rows: cur.rows.some((r) => r.target === next.target) ? cur.rows.map((r) => (r.target === next.target ? next : r)) : [...cur.rows, next],
    }));
    return refresh(next);
  };
  const used = new Set(s.rows.flatMap((r) => r.sources));
  const spare = () => (s.plan.sources.find((c) => !used.has(c.name)) ?? s.plan.sources[0]).name; // a column this table does not use yet
  const edit = (r: Row, change: Partial<Assignment>) => put({ ...r, ...change, basis: r.basis === DESCRIBED || r.basis === IMPORTED ? "" : r.basis, error: undefined, checked: false });
  // ticking changes no rule: nothing to ask the server, and the code values stand
  const tick = (targets: string[], on: boolean) => set((cur) => ({ ...cur, rows: cur.rows.map((r) => (targets.includes(r.target) ? { ...r, checked: on } : r)) }));
  const clear = (target: string) => set((cur) => ({ ...cur, codes: null, rows: cur.rows.filter((r) => r.target !== target) }));
  const fill = (target: string, source: string) => put({ target, rule: "copy", sources: [source], params: {}, ...BLANK });
  return {
    edit,
    tick,
    /** What the reviewer wants said about a target, filled or not; "" forgets it. Changes no rule. */
    note: (target: string, text: string) => set((cur) => ({ ...cur, notes: { ...cur.notes, [target]: text } })),
    /** Empty many targets at once. */
    clearMany: (targets: string[]) => set((cur) => ({ ...cur, codes: null, rows: cur.rows.filter((r) => !targets.includes(r.target)) })),
    /** Many targets back to what was suggested for them: filled as suggested, or empty where nothing was. */
    reset: (targets: string[]) =>
      set((cur) => ({
        ...cur,
        codes: null,
        rows: [...cur.rows.filter((r) => !targets.includes(r.target)), ...cur.plan.assignments.filter((a) => targets.includes(a.target)).map((a) => ({ ...a, suggested: a }))],
      })),
    clear,
    fill,
    spare,
    setRule: (r: Row, rule: string) => {
      // a constant reads no column; coming back from one, start with a column nothing uses yet
      const from = r.sources.length ? r.sources : [spare()];
      // a condition starts from the one column it tests
      edit(r, { rule, params: DEFAULT_PARAMS[rule] ?? {}, sources: arity(rule) === 0 ? [] : arity(rule) === 1 || rule === "when" ? from.slice(0, 1) : from });
    },
    setParam: (r: Row, name: string, value: string | number) => edit(r, { params: { ...r.params, [name]: value } }),
    /** A rule built from the reviewer's words, or brought in from a specification (basis): it replaces what filled
     *  the target and is marked until it is changed. */
    apply: (a: Assignment, basis = DESCRIBED) => {
      const was = s.rows.find((r) => r.target === a.target)?.suggested;
      // the same rule the planner suggested: that suggestion stands, with its own confidence
      // a second opinion from the app's own matching (names and values): the column the words picked scores low for this target
      const ranked = a.sources.length === 1 ? s.plan.ranking[a.target] ?? [] : [];
      const at = ranked.findIndex((c) => c.source === a.sources[0]);
      const note = at >= 0 && ranked[at].score < DOUBT_SCORE
        ? `${a.sources[0]} does not look like this target to the app's own matching (${pct(ranked[at].score)}): check the column` : "";
      return put(was && keyOf(was) === keyOf(a) ? { ...was, suggested: was } : { ...BLANK, ...a, basis, note, suggested: was });
    },
    fillSequence: (target: string) => put({ target, rule: "sequence", sources: [], params: DEFAULT_PARAMS.sequence, ...BLANK }),
    // nothing to ask the server until a value is typed, so the row starts out asking for one
    fillConstant: (target: string) =>
      set((cur) => ({
        ...cur,
        codes: null,
        rows: [...cur.rows, { target, rule: "constant", sources: [], params: { value: "" }, ...BLANK, error: "type the value to put on every row" }],
      })),
    /** Fill a target from one column, replacing whatever filled it. */
    useSource: (target: string, source: string) => {
      const row = s.rows.find((r) => r.target === target);
      return row ? edit(row, { rule: "copy", sources: [source], params: {} }) : fill(target, source);
    },
    undo: (r: Row) => (r.suggested ? put({ ...r.suggested, suggested: r.suggested }) : clear(r.target)),
  };
}
export type Editor = ReturnType<typeof editor>;

export type { Plan };
