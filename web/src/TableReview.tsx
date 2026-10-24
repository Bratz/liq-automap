import { Download, GitBranch, MessageSquare, Plus, Table2, Undo2, Wand2, X } from "lucide-react";
import { useEffect, useState } from "react";
import Describe from "./Describe";
import { getRows, valueSuggestions } from "./api";
import type { Params, Ranked, RowsShown, RuleCatalogue, TableReport, TargetTable } from "./api";
import MappingDiagram, { type DiagramLink } from "./MappingDiagram";
import {
  APPROVED, BESIDE, DESCRIBED, edited, FAMILY, SPEC_DEFAULT, editor, ELSEWHERE, GENERATED, HEADER_ONLY, IMPORTED, jobOf, LEVEL_LABEL, levelOf, needsCheck, pct, REMEMBERED, toneOf, valueLevel, VALUES_ONLY,
  type Level, type Row, type TableState, type Update,
} from "./planState";
import { DEFAULT_PARAMS, LABEL, MAX_STEPS, RULE_GROUPS, SHORT, TESTS, stepsOf, type Step } from "./ruleText";
import { Alert, Badge, Button, Help, Segmented, type Tone } from "./ui";

type Props = {
  state: TableState;
  info: TargetTable;
  rules: RuleCatalogue | null;
  file: File;
  system: string;
  update: Update;
  report?: TableReport; // rows read and written, and keys whose rows disagree; absent while it is being worked out
  loose: Set<string>; // columns of the file that no table uses
  several: boolean; // the file feeds more than one table
  open: { target: string } | null; // a target chosen in the overview: show it in the table
  busy: boolean;
  run: (action: () => Promise<string>) => void;
  onDownload: (kind: "file" | "sql") => void;
};

export const GENERATED_TAG: Record<string, string | undefined> = { constant: "constant", sequence: "numbered" }; // rules that read no column
const LEVEL_TONE: Record<Level, Tone> = { approved: "accent", high: "success", medium: "warning", low: "error" };
const chip = "inline-flex h-6 items-center gap-1 rounded-full border border-edge px-2 text-caption transition-colors hover:border-accent-500 hover:text-accent-700 dark:hover:text-accent-300";
const link = "text-caption font-medium text-accent-700 hover:underline dark:text-accent-300";

/** One target table: which rows feed it, how each of its columns is filled, and its code values. */
export default function TableReview({ state, info, rules, file, system, update, report, loose, several, open, busy, run, onDownload }: Props) {
  const [view, setView] = useState<"picture" | "table" | "data">("picture");
  const [written, setWritten] = useState<RowsShown | null>(null);                        // the table as it would be written
  const [behind, setBehind] = useState<(RowsShown & { title: string }) | null>(null);  // the rows behind something reported
  const [onlyCheck, setOnlyCheck] = useState(false);
  const [query, setQuery] = useState(""); // part of a target or source column's name
  const [unticked, setUnticked] = useState(false); // only the rules not yet ticked as checked
  const [expanded, setExpanded] = useState<Set<string>>(new Set()); // targets showing their full ranking
  const [noting, setNoting] = useState<string | null>(null); // the target whose note is being written

  const { table, plan, rows, codes, structure } = state;
  const notes = state.notes ?? {};
  // what a score was made of, for the pairs the server says it of
  const made = (c?: Ranked) =>
    c?.votes == null ? "" : [`values ${pct(c.votes)}`, `name ${pct(c.name ?? 0)}`, c.labels ? `code labels ${pct(c.labels)}` : "",
                             c.field != null ? `logical name ${pct(c.field)}` : "", c.table != null ? `table name ${pct(c.table)}` : "",
                             c.meaning != null ? `what the values say ${pct(c.meaning)}` : ""].filter(Boolean).join(" · ");
  const column = (target: string) => target.slice(table.length + 1); // "loan.status" -> "status"
  const codeListOf = (target: string) => info.coded[target];
  const arity = (rule: string) => rules?.rules.find((r) => r.rule === rule)?.sources ?? 1; // null = any number (join)
  const ed = editor(file, state, update, arity);

  const showInTable = (target: string) => {
    setOnlyCheck(false);
    setView("table");
    setTimeout(() => document.getElementById(`row-${target}`)?.scrollIntoView({ block: "center" }), 0);
  };
  useEffect(() => {
    if (open) showInTable(open.target);
  }, [open]);
  // a column named in a red message opens its rule; a coded column's values open the code values
  const goTo = (target: string) => (
    <button type="button" className="font-mono underline hover:no-underline" onClick={() => showInTable(target)}>{column(target)}</button>
  );
  const showCodes = () => document.getElementById(`codes-${table}`)?.scrollIntoView({ block: "start", behavior: "smooth" });
  // the Data view is read when it is opened, and again when a rule has changed
  const rulesKey = JSON.stringify(state.rows.map((r) => [r.target, r.rule, r.sources, r.params]));
  useEffect(() => {
    setWritten(null);
    setBehind(null);
    if (view !== "data" || state.rows.length === 0 || state.rows.some((r) => r.error)) return;
    let stale = false;
    getRows(file, jobOf(state), "output").then((got) => !stale && setWritten(got)).catch(() => !stale && setWritten({ columns: [], rows: [], total: 0 }));
    return () => { stale = true; };
  }, [view, rulesKey]);

  const byTarget = new Map(rows.map((r) => [r.target, r]));
  const targets = info.targets;
  const mandatory = new Set(info.mandatory);
  const keys = new Set(info.keys);
  const required = targets.filter((t) => mandatory.has(t) && !byTarget.has(t)); // must be filled, and are not
  // what the check of the whole file found about this table's columns
  const blankIn = new Map(Object.entries(report?.blank_mandatory ?? {})); // target -> rows that leave it blank
  const differs = new Set((report?.conflict_examples ?? []).flatMap((e) => Object.keys(e.differs)).map((c) => `${table}.${c}`));
  const unfit = new Map(Object.entries(report?.type_misfits ?? {})); // target -> values its declared type will not take
  const attention = (t: string) => blankIn.has(t) || unfit.has(t) || differs.has(t) || (byTarget.has(t) ? needsCheck(byTarget.get(t)!) : mandatory.has(t));
  const said = query.trim().toLowerCase();
  const named = (t: string) => !said || column(t).toLowerCase().includes(said) || (byTarget.get(t)?.sources ?? []).some((c) => c.toLowerCase().includes(said));
  const shownTargets = targets.filter((t) => (!onlyCheck || attention(t)) && named(t) && (!unticked || (byTarget.has(t) && !byTarget.get(t)!.checked)));
  const shownFilled = shownTargets.filter((t) => byTarget.has(t));
  const ticked = rows.filter((r) => r.checked).length;
  const sure = rows.filter((r) => !r.checked && !r.error && r.confidence >= 0.8 && !attention(r.target)).map((r) => r.target);
  const toCheck = targets.filter((t) => byTarget.has(t) && attention(t)).length;
  const routing = structure.filter?.column; // decides which rows feed the table
  const usedHere = new Set(rows.flatMap((r) => r.sources));
  const links: DiagramLink[] = rows.flatMap((r) => r.sources.map((source) => ({ source, target: r.target, tone: toneOf(r), label: SHORT[r.rule] ?? "" })));
  const codedRows = rows.filter((r) => codeListOf(r.target));
  const broken = rows.filter((r) => r.error).length;
  // the key the conflicting rows share: the table's own, or the source's when the table's is a running number
  const keyNames = Object.keys(report?.conflict_examples[0]?.key ?? {}).join(", ") || [...keys].map(column).join(", ");
  const blanks = Object.entries(report?.blank_mandatory ?? {});

  const suggestCodes = () =>
    run(async () => {
      const got = await valueSuggestions(file, { ...jobOf(state), value_mappings: [] }, system);
      update(table, (cur) => ({ ...cur, codes: got.map((c) => ({ ...c, values: c.values.map((v) => ({ ...v, chosen: v.target_value ?? "" })) })) }));
      const missing = got.reduce((n, c) => n + c.values.filter((v) => v.target_value === null).length, 0);
      return `Code values suggested for ${got.length} column${got.length === 1 ? "" : "s"} of ${table}${missing ? `; ${missing} need a code picked` : ""}.`;
    });
  const setCode = (ci: number, vi: number, value: string) =>
    update(table, (cur) => ({
      ...cur,
      codes: cur.codes!.map((c, i) => (i !== ci ? c : { ...c, values: c.values.map((v, j) => (j === vi ? { ...v, chosen: value } : v)) })),
    }));

  // The inputs of one rule's parameters. set: what a change does (the rule itself, or a rule that follows it).
  const inputsFor = (rule: string, params: Params, set: (name: string, value: string | number) => void, what: string) => {
    const field = "flex items-center gap-1.5 text-caption text-neutral-500 dark:text-neutral-400";
    const text = (name: string, label: string, width = 5, hint = "") => (
      <label className={field}>
        {label}
        <input type="text" className="control-sm" size={width} placeholder={hint} value={String(params[name] ?? "")} aria-label={`${label || name} for ${what}`}
               onChange={(e) => set(name, e.target.value)} />
      </label>
    );
    const num = (name: string, label: string) => (
      <label className={field}>
        {label}
        <input type="number" className="control-sm w-16" min={1} value={String(params[name] ?? "")} aria-label={`${label} for ${what}`}
               onChange={(e) => set(name, e.target.value === "" ? "" : Number(e.target.value))} />
      </label>
    );
    const pick = (name: string, label: string, options: (string | [string, string])[]) => (
      <label className={field}>
        {label}
        <select className="control-sm" value={String(params[name] ?? "")} aria-label={`${label || name} for ${what}`} onChange={(e) => set(name, e.target.value)}>
          {options.map((o) => (typeof o === "string" ? <option key={o}>{o}</option> : <option key={o[0]} value={o[0]}>{o[1]}</option>))}
        </select>
      </label>
    );
    const columns = plan.sources.map((s) => s.name);
    switch (rule) {
      case "lpad":
        return <>{num("width", "to length")}{text("fill", "with", 1)}</>;
      case "split_part":
        return <>{text("delimiter", "split on", 2)}{num("index", "part")}</>;
      case "substring":
        return <>{num("start", "from")}{num("length", "length")}</>;
      case "join":
        return text("separator", "with", 2);
      case "date":
        return pick("format", "read as", rules?.date_formats ?? []);
      case "number":
        return pick("style", "read as", rules?.number_styles ?? []);
      case "constant":
        return text("value", "value", 16);
      case "sequence":
        return <>{text("prefix", "prefix", 4)}{num("width", "digits")}{num("start", "from")}</>;
      case "when": {
        const test = String(params.test ?? "in");
        const dated = /^\d{4}-\d{2}-\d{2}$/.test(String(params.than ?? ""));
        return (
          <>
            {pick("test", "", TESTS)}
            {test === "in" && text("values", "", 14, "A|B")}
            {(test === "gt" || test === "lt") && text("than", "", 10, "100 or 2024-12-31")}
            {(test === "gt" || test === "lt") && dated && pick("format", "read as", rules?.date_formats ?? [])}
            {test === "same_as" && pick("same_as", "", columns)}
            {text("value", "write", 8)}
            {pick("otherwise_from", "otherwise", [["value", "the value"], ["column", "the column"]])}
            {params.otherwise_column ? pick("otherwise_column", "", columns) : text("otherwise", "", 8)}
          </>
        );
      }
      default:
        return null;
    }
  };
  // A condition names columns in its parameters; they are among the columns the rule reads.
  const setWhen = (r: Row, name: string, value: string | number) => {
    const p: Params = { ...r.params, [name]: value };
    if (name === "otherwise_from") {
      delete p.otherwise_from; // a switch on the page, not a parameter
      if (value === "column") p.otherwise_column = String(p.otherwise_column || r.sources[0]);
      else delete p.otherwise_column;
    }
    if (p.test === "same_as") p.same_as = String(p.same_as || plan.sources.find((s) => s.name !== r.sources[0])?.name || r.sources[0]);
    else delete p.same_as;
    const named = [p.same_as, p.otherwise_column].filter((c): c is string => typeof c === "string" && c !== "");
    ed.edit(r, { params: p, sources: [...new Set([r.sources[0], ...named])] });
  };
  const paramInputs = (r: Row) =>
    inputsFor(r.rule, r.rule === "when" ? { ...r.params, otherwise_from: r.params.otherwise_column ? "column" : "value" } : r.params,
              (name, value) => (r.rule === "when" ? setWhen(r, name, value) : ed.setParam(r, name, value)), column(r.target));

  // The rules that follow a rule, each on the output of the one before.
  const stepRules = (rules?.rules ?? []).filter((x) => x.sources === 1 && x.rule !== "copy").map((x) => x.rule);
  const setSteps = (r: Row, steps: Step[]) => {
    const { then: _, ...rest } = r.params;
    ed.edit(r, { params: steps.length ? { ...rest, then: JSON.stringify(steps) } : rest });
  };
  const stepInputs = (r: Row) => {
    const steps = stepsOf(r.params);
    const change = (i: number, s: Step) => setSteps(r, steps.map((x, j) => (j === i ? s : x)));
    return (
      <>
        {steps.map((s, i) => (
          <span key={i} className="inline-flex flex-wrap items-center gap-1.5">
            <span className="text-caption text-neutral-500 dark:text-neutral-400">then</span>
            <select className="control-sm" aria-label={`Rule ${i + 2} for ${column(r.target)}`} value={s.rule}
                    onChange={(e) => change(i, { rule: e.target.value, params: DEFAULT_PARAMS[e.target.value] ?? {} })}>
              {stepRules.map((x) => (
                <option key={x} value={x}>{LABEL[x] ?? x}</option>
              ))}
            </select>
            {inputsFor(s.rule, s.params, (name, value) => change(i, { ...s, params: { ...s.params, [name]: value } }), `rule ${i + 2} of ${column(r.target)}`)}
            <button type="button" className="rounded-sm p-1 text-neutral-400 hover:text-error-700" aria-label={`Remove rule ${i + 2} from ${column(r.target)}`}
                    onClick={() => setSteps(r, steps.filter((_, j) => j !== i))}>
              <X className="h-3.5 w-3.5" aria-hidden />
            </button>
          </span>
        ))}
        {steps.length < MAX_STEPS && stepRules.length > 0 && r.rule !== "sequence" && (
          <button type="button" className={link} title="Apply another rule to what this one writes"
                  onClick={() => setSteps(r, [...steps, { rule: "trim", params: {} }])}>
            <Plus className="mr-0.5 inline h-3.5 w-3.5" aria-hidden />
            then
          </button>
        )}
      </>
    );
  };

  // The rows behind something reported of a target: its source columns beside what is written.
  const showRows = (r: Row, what: "rule" | "blank" | "unfit", why: string) => (
    <button type="button" className={link}
            onClick={() => void run(async () => {
              const got = await getRows(file, jobOf(state), what, r.target);
              setBehind({ ...got, title: `${column(r.target)}: rows where ${why}` });
              return `${got.total} ${got.total === 1 ? "row" : "rows"} of ${column(r.target)} shown above the rules.`;
            })}>
      show rows
    </button>
  );
  const rowsTable = (shown: RowsShown) => (
    <div className="max-h-[26rem] overflow-auto">
      <table className="data">
        <thead>
          <tr>{shown.columns.map((c) => <th key={c} scope="col" className="whitespace-nowrap">{c}</th>)}</tr>
        </thead>
        <tbody>
          {shown.rows.map((row, i) => (
            <tr key={i}>{row.map((v, j) => <td key={j} className="whitespace-nowrap font-mono text-[0.8125rem]">{v}</td>)}</tr>
          ))}
        </tbody>
      </table>
      {shown.total > shown.rows.length && <p className="caption px-1 py-2">The first {shown.rows.length} of {shown.total} rows.</p>}
    </div>
  );

  const fromCell = (r: Row) => (
    <div className="flex min-w-[22.5rem] flex-wrap items-center gap-1.5">
      <select className="control-sm w-[9.25rem]" aria-label={`Rule for ${column(r.target)}`} value={r.rule}
              onChange={(e) => (e.target.value === "" ? ed.clear(r.target) : ed.setRule(r, e.target.value))}>
        {RULE_GROUPS.map((g) => (
          <optgroup key={g.label} label={g.label}>
            {g.rules.map(([rule, label]) => (
              <option key={rule} value={rule}>
                {label}
              </option>
            ))}
          </optgroup>
        ))}
        <option value="">Leave empty</option>
      </select>
      {(r.rule === "when" ? r.sources.slice(0, 1) : r.sources).map((_, i) => (
        <span key={i} className="inline-flex items-center gap-0.5">
          <select
            className="control-sm w-auto max-w-[12.5rem] font-mono text-[0.8125rem]"
            title={r.sources[i]}
            aria-label={`Source column ${i + 1} for ${column(r.target)}`}
            value={r.sources[i]}
            onChange={(e) => ed.edit(r, { sources: r.sources.map((s, j) => (j === i ? e.target.value : s)) })}
          >
            {plan.sources.map((s) => (
              <option key={s.name}>{s.name}</option>
            ))}
          </select>
          {r.rule === "join" && r.sources.length > 1 && (
            <button type="button" className="rounded-sm p-1 text-neutral-400 hover:text-error-700" aria-label={`Remove ${r.sources[i]} from ${column(r.target)}`}
                    onClick={() => ed.edit(r, { sources: r.sources.filter((_, j) => j !== i) })}>
              <X className="h-3.5 w-3.5" aria-hidden />
            </button>
          )}
        </span>
      ))}
      {r.rule === "join" && (
        <button type="button" className={link} onClick={() => ed.edit(r, { sources: [...r.sources, ed.spare()] })}>
          <Plus className="mr-0.5 inline h-3.5 w-3.5" aria-hidden />
          column
        </button>
      )}
      {paramInputs(r)}
      {stepInputs(r)}
    </div>
  );

  const resultCell = (r: Row) =>
    r.error ? (
      <span className="text-caption text-error-700 dark:text-error-300">Cannot run: {r.error}</span>
    ) : (
      <>
        <div className="min-w-[9rem] max-w-[15rem] break-words font-mono text-caption text-neutral-600 dark:text-neutral-300">
          {r.sample.length ? r.sample.join(" · ") : "(no values)"}
        </div>
        {r.misfits.count > 0 && (
          <div className="mt-1 text-caption text-warning-700 dark:text-warning-300" title={`e.g. ${r.misfits.examples.join(", ")}. These rows get the rule's best effort.`}>
            {r.misfits.count} of the {r.misfits.rows} rows read {r.misfits.count === 1 ? "does" : "do"} not fit {showRows(r, "rule", "the rule does not fit")}
          </div>
        )}
        {blankIn.has(r.target) && (
          <div className="mt-1 text-caption text-error-700 dark:text-error-300">
            Blank in {blankIn.get(r.target)} {blankIn.get(r.target) === 1 ? "row" : "rows"}: this column is required {showRows(r, "blank", "it is left blank")}
          </div>
        )}
        {unfit.has(r.target) && (
          <div className="mt-1 text-caption text-error-700 dark:text-error-300" title={`e.g. ${unfit.get(r.target)!.examples.join(", ")}`}>
            {unfit.get(r.target)!.count} {unfit.get(r.target)!.count === 1 ? "value" : "values"} will not load: {unfit.get(r.target)!.why}
            {codeListOf(r.target) ? ". Give them a target code." : ""} {showRows(r, "unfit", "the value will not load")}
          </div>
        )}
        {differs.has(r.target) && <div className="mt-1 text-caption text-error-700 dark:text-error-300">Differs between rows that share the key</div>}
        {report?.declared?.[r.target] && !unfit.has(r.target) && (
          <div className="mt-1 text-caption text-warning-700 dark:text-warning-300" title="From the source's dictionary: the values of this file may fit, others may not">
            {report.declared[r.target]}
          </div>
        )}
        {r.note && <div className="mt-1 text-caption text-warning-700 dark:text-warning-300">{r.note}</div>}
      </>
    );

  const confidenceCell = (r: Row) => {
    if (edited(r))
      return (
        <span className="inline-flex items-center gap-1.5">
          <Badge tone={r.basis === DESCRIBED || r.basis === IMPORTED ? "warning" : "info"}>{r.basis === DESCRIBED ? "From your words" : r.basis === IMPORTED ? "Imported" : "Changed"}</Badge>
          <button type="button" className="rounded-sm p-1 text-neutral-400 hover:text-primary-900 dark:hover:text-neutral-50" aria-label={`Undo the change to ${column(r.target)}`} onClick={() => ed.undo(r)}>
            <Undo2 className="h-3.5 w-3.5" aria-hidden />
          </button>
        </span>
      );
    const level = levelOf(r);
    const why = r.basis === ELSEWHERE ? "Approved for another source system" : r.basis === VALUES_ONLY ? "From the values alone"
      : r.basis === HEADER_ONLY ? "From the name alone" : r.basis === GENERATED ? "Generated: set where it starts"
        : r.basis === BESIDE ? "From the order and gaps between the dates" : r.basis === FAMILY ? "Chosen among lookalike columns"
          : r.basis === SPEC_DEFAULT ? r.note || "The specification's default" : r.basis === REMEMBERED ? "Like a column approved before in this system" : "";
    // a score resting on one kind of evidence is not "High", whatever the number
    const check = why !== "" && (level === "high" || level === "medium");
    // an approved rule or a generated number has no score to explain
    const scored = r.sources.length === 1 && ![APPROVED, ELSEWHERE, GENERATED, BESIDE, FAMILY, SPEC_DEFAULT].includes(r.basis) ? made(plan.ranking[r.target]?.find((c) => c.source === r.sources[0])) : "";
    return (
      <>
        <Badge tone={check ? "warning" : LEVEL_TONE[level]} dot>
          {check ? "Check" : LEVEL_LABEL[level]}
          {level !== "approved" && <span className="font-normal opacity-80">{pct(r.confidence)}</span>}
        </Badge>
        {why && <div className="mt-1 text-caption text-warning-700 dark:text-warning-300">{why}</div>}
        {scored && <div className="caption mt-1 whitespace-nowrap" title="What the score was made of">{scored}</div>}
      </>
    );
  };

  const otherSources = (target: string, current: string[]) => {
    const ranked = (plan.ranking[target] ?? []).filter((c) => !current.includes(c.source));
    const isOpen = expanded.has(target);
    // alternatives are offered where there is doubt; a settled row keeps them one click away
    const shown = isOpen ? ranked : attention(target) || !byTarget.has(target) ? ranked.filter((c) => c.score > 0).slice(0, 2) : [];
    return (
      <div className="flex flex-wrap items-center gap-1">
        {shown.map((c) => (
          <button type="button" key={c.source} className={chip} title={`Fill ${column(target)} from ${c.source} instead${made(c) ? ` (${made(c)})` : ""}`} onClick={() => ed.useSource(target, c.source)}>
            <span className="font-mono">{c.source}</span> <span className="text-neutral-400">{pct(c.score)}</span>
          </button>
        ))}
        {ranked.length > 2 && (
          <button
            type="button" className={link} aria-expanded={isOpen}
            onClick={() =>
              setExpanded((s) => {
                const next = new Set(s);
                if (!next.delete(target)) next.add(target);
                return next;
              })
            }
          >
            {isOpen ? "fewer" : `all ${ranked.length}`}
          </button>
        )}
      </div>
    );
  };

  return (
    <div className="space-y-4">
      <div className="card-base">
        <div className="flex flex-wrap items-center gap-x-5 gap-y-2 border-b border-edge-subtle px-4 py-3">
          <h2 className="section-title ident !text-body">{table}</h2>
          <span className="caption">
            <strong className="body-strong">{rows.length}</strong> of {targets.length} filled
          </span>
          <span className="caption">
            <strong className="body-strong">{toCheck}</strong> to check
          </span>
          <span className="caption">
            {report ? (
              <>
                <strong className="body-strong">{report.rows}</strong> rows in, <strong className="body-strong">{report.written}</strong> out
              </>
            ) : (
              <>
                <strong className="body-strong">{plan.rows}</strong> rows in
              </>
            )}
          </span>
          {structure.filter && (
            <Badge>
              {structure.filter.column} = {structure.filter.values.join(", ")}
            </Badge>
          )}
          {structure.group && <Badge>{structure.group.members.length} sets per row</Badge>}
          {report && report.duplicates > 0 && <Badge>{report.duplicates} repeated {report.duplicates === 1 ? "row" : "rows"} written once</Badge>}
          {report && report.blank_key > 0 && <Badge tone="warning">{report.blank_key} blank key</Badge>}
          <span className="flex-1" />
          {view === "table" && (
            <label className="flex items-center gap-1.5 text-caption text-neutral-600 dark:text-neutral-300">
              <input type="checkbox" checked={onlyCheck} onChange={(e) => setOnlyCheck(e.target.checked)} /> Needs attention only
            </label>
          )}
          <Segmented
            label={`How to show the mapping for ${table}`} value={view} onChange={setView}
            options={[
              { value: "picture", label: <><GitBranch className="h-3.5 w-3.5" aria-hidden /> Picture</> },
              { value: "table", label: <><Table2 className="h-3.5 w-3.5" aria-hidden /> Rules</> },
              { value: "data", label: <><Download className="h-3.5 w-3.5 rotate-180" aria-hidden /> Data</> },
            ]}
          />
        </div>

        <Describe file={file} state={state} ed={ed} />

        {(required.length > 0 || blanks.length > 0 || unfit.size > 0 || (report && report.conflicts > 0)) && (
          <div id={`alerts-${table}`} className="space-y-2 border-b border-edge-subtle px-4 py-3">
            {unfit.size > 0 && (
              <Alert tone="error" role="alert">
                <strong>Values that will not load.</strong>{" "}
                {[...unfit].map(([t, m], i) => (
                  <span key={t}>
                    {i > 0 && "; "}
                    {goTo(t)}: {m.count} ({m.why})
                    {codeListOf(t) && <> · <button type="button" className="underline hover:no-underline" onClick={showCodes}>give them a target code</button></>}
                  </span>
                ))}
                . Change the rule, give the values a target code, or correct the file: the mapping cannot be saved while the declared type will not take them.
              </Alert>
            )}
            {blanks.length > 0 && (
              <Alert tone="error" role="alert">
                <strong>Mandatory values are missing.</strong>{" "}
                {blanks.map(([t, n], i) => <span key={t}>{i > 0 && ", "}{goTo(t)} in {n} {n === 1 ? "row" : "rows"}</span>)}.
                Correct the file: the mapping cannot be saved until every row has them.
              </Alert>
            )}
            {report && report.conflicts > 0 && (
              <Alert tone="error" role="alert">
                <strong>
                  {report.conflicts} {report.conflicts === 1 ? "value" : "values"} of {keyNames} {report.conflicts === 1 ? "has" : "have"} rows that disagree.
                </strong>{" "}
                Change what fills these columns, or correct the file.
                <ul className="mt-1 list-disc pl-5">
                  {report.conflict_examples.map((e, i) => (
                    <li key={i}>
                      {Object.entries(e.key).map(([k, v]) => `${k} ${v}`).join(", ")}:{" "}
                      {Object.entries(e.differs).map(([c, values]) => `${c} is ${values.map((v) => `“${v}”`).join(" and ")}`).join("; ")}
                    </li>
                  ))}
                </ul>
              </Alert>
            )}
            {required.length > 0 && (
              <Alert tone="warning">
                <strong>Required, not filled:</strong>{" "}
                <span className="font-mono">{required.map((t, i) => <span key={t}>{i > 0 && ", "}{goTo(t)}</span>)}</span>
              </Alert>
            )}
          </div>
        )}

        <div className="p-4">
          {view === "picture" && (
            <MappingDiagram
              // a column this table leaves alone is only a problem when no other table uses it either
              sources={plan.sources.map((s) => ({ name: s.name, used: usedHere.has(s.name) || !loose.has(s.name), role: s.name === routing ? "routes rows" : undefined }))}
              targets={targets.map((t) => {
                const r = byTarget.get(t);
                const flag = blankIn.has(t) ? "blank values" : unfit.has(t) ? "will not load" : differs.has(t) ? "rows disagree" : r?.error ? "cannot run" : r?.misfits.count ? "values do not fit" : undefined;
                return { id: t, label: column(t), filled: !!r, coded: !!codeListOf(t), mandatory: mandatory.has(t), generated: GENERATED_TAG[r?.rule ?? ""], flag };
              })}
              links={links}
              onLink={(source, target) => ed.useSource(target, source)}
              onOpen={showInTable}
            />
          )}
          {view === "data" && (written ? rowsTable(written) : <p className="caption">Working out the table as it would be written…</p>)}
          {behind && view === "table" && (
            <div className="mb-4 rounded-lg border border-edge">
              <div className="flex items-center gap-2 border-b border-edge-subtle px-3 py-2">
                <strong className="text-body-sm">{behind.title}</strong>
                <span className="flex-1" />
                <button type="button" className={link} onClick={() => setBehind(null)}>Close</button>
              </div>
              {rowsTable(behind)}
            </div>
          )}
          <div className="overflow-x-auto lg:overflow-visible" hidden={view !== "table"}>
            <div className="mb-3 flex flex-wrap items-center gap-x-4 gap-y-2">
              <input type="search" className="control-sm w-56" placeholder="Find a target or source column" aria-label={`Find a column of ${table}`}
                     value={query} onChange={(e) => setQuery(e.target.value)} />
              <label className="flex items-center gap-1.5 caption">
                <input type="checkbox" checked={unticked} onChange={(e) => setUnticked(e.target.checked)} />
                Not ticked only
              </label>
              <span className="caption">
                <strong className="body-strong">{ticked}</strong> of {rows.length} ticked as checked
              </span>
              <span className="flex-1" />
              <button type="button" className={link} disabled={sure.length === 0} title="Rules at 80% or above that nothing is reported against"
                      onClick={() => ed.tick(sure, true)}>
                Tick the {sure.length} at 80% and above
              </button>
              <button type="button" className={link} onClick={() => ed.tick(shownFilled, true)}>
                Tick those shown
              </button>
              <button type="button" className={link} title="The columns shown go back to what was suggested for them"
                      onClick={() => window.confirm(`Put the ${shownTargets.length} columns shown back to what was suggested? Your changes to them are lost.`) && ed.reset(shownTargets)}>
                Reset those shown
              </button>
              <button type="button" className={link} disabled={shownFilled.length === 0} title="The filled columns shown are emptied"
                      onClick={() => window.confirm(`Empty the ${shownFilled.length} filled columns shown?`) && ed.clearMany(shownFilled)}>
                Clear those shown
              </button>
              {ticked > 0 && (
                <button type="button" className={link} onClick={() => ed.tick(rows.map((r) => r.target), false)}>
                  Untick all
                </button>
              )}
            </div>
            <table className="data pinned">
              <thead>
                <tr>
                  <th scope="col">Target column</th>
                  <th scope="col">Filled by</th>
                  <th scope="col">Result</th>
                  <th scope="col">Confidence</th>
                  <th scope="col">Other sources</th>
                </tr>
              </thead>
              <tbody>
                {shownTargets.map((t) => {
                  const r = byTarget.get(t);
                  const name = (
                    <>
                    <span className="inline-flex flex-wrap items-center gap-1.5">
                      {r && (
                        <input type="checkbox" aria-label={`${column(t)} is checked`} title="Tick when you have checked this rule" checked={!!r.checked}
                               onChange={(e) => ed.tick([t], e.target.checked)} />
                      )}
                      <span className="ident font-medium">{column(t)}</span>
                      {keys.has(t) && <Badge tone="accent">key</Badge>}
                      {mandatory.has(t) && !keys.has(t) && <Badge tone={r ? "neutral" : "error"}>required</Badge>}
                      {codeListOf(t) && <span className="caption" title={`Code list ${codeListOf(t)}`}>coded</span>}
                      <button type="button" className={`rounded-sm p-1 hover:text-primary-900 dark:hover:text-neutral-50 ${notes[t] ? "text-accent-700 dark:text-accent-300" : "text-neutral-400"}`}
                              aria-label={`Note on ${column(t)}`} aria-expanded={noting === t || !!notes[t]} title="A note for the admin and the specification"
                              onClick={() => setNoting(noting === t ? null : t)}>
                        <MessageSquare className="h-3.5 w-3.5" aria-hidden />
                      </button>
                    </span>
                    {(noting === t || notes[t]) && (
                      <input type="text" className="control-sm mt-1 block w-full min-w-[11rem]" maxLength={500} placeholder="Note" aria-label={`The note on ${column(t)}`}
                             value={notes[t] ?? ""} onChange={(e) => ed.note(t, e.target.value)} />
                    )}
                    {plan.hints?.[t] && <div className="caption mt-1 max-w-[16rem]">Specification: {plan.hints[t]}</div>}
                    </>
                  );
                  if (!r)
                    return (
                      <tr key={t} id={`row-${t}`} className={mandatory.has(t) ? "attention" : undefined}>
                        <td data-label="Target column">{name}</td>
                        <td data-label="Filled by" colSpan={3}>
                          <span className="inline-flex flex-wrap items-center gap-1.5">
                            <select className="control-sm" aria-label={`Fill ${column(t)} from`} value="" onChange={(e) => e.target.value && ed.fill(t, e.target.value)}>
                              <option value="">Not filled — choose a source…</option>
                              {plan.sources.map((s) => (
                                <option key={s.name}>{s.name}</option>
                              ))}
                            </select>
                            <Button size="xs" variant="ghost" aria-label={`Fill ${column(t)} with a constant`} onClick={() => ed.fillConstant(t)}>
                              Use a constant
                            </Button>
                            <Button size="xs" variant="ghost" aria-label={`Fill ${column(t)} with a running number`} onClick={() => ed.fillSequence(t)}>
                              Number the rows
                            </Button>
                            {plan.held?.[t] && (
                              <Badge tone="neutral">{plan.held[t] === "na" ? "Not mapped in this migration (specification: NA)" : "Derived: needs a rule (specification)"}</Badge>
                            )}

                          </span>
                        </td>
                        <td data-label="Other sources">{otherSources(t, [])}</td>
                      </tr>
                    );
                  return (
                    <tr key={t} id={`row-${t}`} className={attention(t) ? "attention" : undefined}>
                      <td data-label="Target column">{name}</td>
                      <td data-label="Filled by">{fromCell(r)}</td>
                      <td data-label="Result">{resultCell(r)}</td>
                      <td data-label="Confidence">{confidenceCell(r)}</td>
                      <td data-label="Other sources">{otherSources(t, r.sources)}</td>
                    </tr>
                  );
                })}
                {shownTargets.length === 0 && (
                  <tr>
                    <td colSpan={5} className="caption">
                      Nothing needs attention.
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      {codedRows.length > 0 && (
        <div id={`codes-${table}`} className="card-base">
          <div className="flex flex-wrap items-center gap-3 border-b border-edge-subtle px-4 py-3">
            <h3 className="section-title">Code values</h3>
            <Help label="About code values">
              These columns hold codes, not text. Pick the target code each source value stands for; a value left without one is passed
              through unchanged. Your choices wait for an admin and are then reused for this source system.
            </Help>
            <span className="caption">{codedRows.length} coded column{codedRows.length === 1 ? "" : "s"}</span>
            <span className="flex-1" />
            {codes === null && (
              <Button size="sm" icon={<Wand2 className="h-4 w-4" aria-hidden />} onClick={suggestCodes} disabled={busy || broken > 0}>
                Suggest code values
              </Button>
            )}
          </div>
          {codes !== null && (
            <div className="divide-y divide-edge-subtle">
              {codes.map((c, ci) => (
                <div key={c.target} className="p-4">
                  <h4 className="mb-2 flex flex-wrap items-center gap-2">
                    <span className="ident">{c.sources.join(" + ")}</span>
                    <span className="text-neutral-400">→</span>
                    <span className="ident font-medium">{column(c.target)}</span>
                    <span className="caption">{c.code_name}</span>
                  </h4>
                  {c.too_many ? (
                    <Alert tone="warning">{c.distinct} different values: too many for a code list. Check that the right source fills it.</Alert>
                  ) : (
                    <div className="overflow-x-auto">
                      <table className="data">
                        <thead>
                          <tr>
                            <th scope="col">Source value</th>
                            <th scope="col">Rows</th>
                            <th scope="col">Target code</th>
                            <th scope="col">Suggestion</th>
                          </tr>
                        </thead>
                        <tbody>
                          {c.values.map((v, vi) => {
                            const changed = v.chosen !== (v.target_value ?? "");
                            const level = valueLevel(v);
                            return (
                              <tr key={v.source_value} className={!v.chosen || (!changed && level !== "high" && level !== "approved") ? "attention" : undefined}>
                                <td data-label="Source value" className="ident font-medium">
                                  {v.source_value}
                                </td>
                                <td data-label="Rows" className="tabular-nums">{v.count}</td>
                                <td data-label="Target code">
                                  <select
                                    className="control-sm"
                                    aria-label={`Target code for ${column(c.target)} value ${v.source_value}`}
                                    value={v.chosen}
                                    onChange={(e) => setCode(ci, vi, e.target.value)}
                                  >
                                    <option value="">Leave as it is</option>
                                    {info.code_lists[c.code_name].map((o) => (
                                      <option key={o.value} value={o.value}>
                                        {o.value} – {o.description}
                                      </option>
                                    ))}
                                  </select>
                                </td>
                                <td data-label="Suggestion">
                                  {changed ? (
                                    <Badge tone="info">Changed</Badge>
                                  ) : v.target_value === null ? (
                                    <Badge tone="error" dot>Pick one</Badge>
                                  ) : (
                                    <span className="inline-flex items-center gap-2">
                                      <Badge tone={LEVEL_TONE[level]} dot>{LEVEL_LABEL[level]}</Badge>
                                      {level !== "approved" && <span className="caption">{v.basis}</span>}
                                    </span>
                                  )}
                                </td>
                              </tr>
                            );
                          })}
                        </tbody>
                      </table>
                    </div>
                  )}
                </div>
              ))}
            </div>
          )}
        </div>
      )}

      {several && (
        <div className="flex flex-wrap gap-2">
          <Button size="sm" variant="ghost" icon={<Download className="h-4 w-4" aria-hidden />} onClick={() => onDownload("file")}
                  disabled={busy || broken > 0 || rows.length === 0 || (report?.conflicts ?? 0) > 0}>
            {table}.csv
          </Button>
          <Button size="sm" variant="ghost" icon={<Download className="h-4 w-4" aria-hidden />} onClick={() => onDownload("sql")} disabled={busy || broken > 0 || rows.length === 0}>
            SQL for {table}
          </Button>
        </div>
      )}
    </div>
  );
}
