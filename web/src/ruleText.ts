import type { Assignment, Params, Structure } from "./api";

/** What each rule is called on screen, grouped as the rule picker shows them. */
export const RULE_GROUPS: { label: string; rules: [string, string][] }[] = [
  { label: "As it is", rules: [["copy", "Copy"]] },
  { label: "Tidy", rules: [["trim", "Trim spaces"], ["upper", "UPPER CASE"], ["lower", "lower case"], ["lpad", "Pad to a length"]] },
  {
    label: "Split",
    rules: [
      ["first_word", "First word"],
      ["middle_words", "Words in between"],
      ["last_word", "Last word"],
      ["split_part", "Part of delimited text"],
      ["substring", "Characters from–to"],
    ],
  },
  { label: "Join", rules: [["join", "Join columns"]] },
  { label: "Format", rules: [["date", "Date format"], ["number", "Number format"]] },
  { label: "No source column", rules: [["constant", "Constant value"], ["sequence", "Running number"]] },
];
const LABEL = Object.fromEntries(RULE_GROUPS.flatMap((g) => g.rules));

/** The parameters a rule starts with when the reviewer picks it. */
export const DEFAULT_PARAMS: Record<string, Params> = {
  lpad: { width: 10, fill: "0" },
  split_part: { delimiter: ",", index: 1 },
  substring: { start: 1, length: 1 },
  join: { separator: " " },
  date: { format: "DD/MM/YYYY" },
  number: { style: "1,234.56" },
  constant: { value: "" },
  sequence: { prefix: "", width: 10, start: 1 },
};

/** A few words for a line in the picture; nothing for a plain copy. */
export const SHORT: Record<string, string> = {
  trim: "trim", upper: "upper case", lower: "lower case", lpad: "pad", first_word: "first word", middle_words: "middle words",
  last_word: "last word", split_part: "part", substring: "characters", join: "join", date: "date", number: "number",
};

const quote = (v: string | number) => (v === " " ? "a space" : `"${v}"`);

/** One line saying how a target column is filled, for lists that cannot show the editor. */
export function describe(a: Pick<Assignment, "rule" | "sources" | "params">): string {
  const from = a.sources.join(" + ");
  const p = a.params ?? {};
  switch (a.rule) {
    case "copy":
      return from;
    case "constant":
      return `the constant ${quote(p.value ?? "")} on every row`;
    case "sequence":
      return `a running number from ${p.prefix ?? ""}${String(p.start ?? 1).padStart(Number(p.width ?? 1), "0")}`;
    case "skip":
      return `${from} is not migrated`;
    case "join":
      return `${from}, joined with ${quote(p.separator ?? " ")}`;
    case "split_part":
      return `part ${p.index} of ${from}, split on ${quote(p.delimiter ?? ",")}`;
    case "substring":
      return `characters ${p.start}–${Number(p.start) + Number(p.length) - 1} of ${from}`;
    case "date":
      return `${from}, read as ${p.format}`;
    case "number":
      return `${from}, read as ${p.style}`;
    case "lpad":
      return `${from}, padded to ${p.width} with ${quote(p.fill ?? "0")}`;
    default:
      return `${(LABEL[a.rule] ?? a.rule).toLowerCase()} of ${from}`;
  }
}

/** What makes two assignments the same; matches planner.key on the server. */
export const keyOf = (a: Assignment) =>
  JSON.stringify([a.target, a.rule, a.sources, Object.entries(a.params ?? {}).sort(([x], [y]) => x.localeCompare(y)).map(([k, v]) => [k, String(v)])]);

/** One line saying which rows of the file feed a table. */
export const describeRows = (s: Structure) =>
  [
    s.filter ? `only rows where ${s.filter.column} is ${s.filter.values.join(" or ")}` : "every row",
    s.group ? `one row for each of ${s.group.members.length} sets of ${s.group.members[0].join(", ")}` : "",
  ].filter(Boolean).join("; ");
