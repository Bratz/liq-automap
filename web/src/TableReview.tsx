import { useEffect, useState } from "react";
import { valueSuggestions } from "./api";
import type { RuleCatalogue, TableReport, TargetTable } from "./api";
import MappingDiagram, { type DiagramLink } from "./MappingDiagram";
import {
  edited, editor, ELSEWHERE, HEADER_ONLY, jobOf, LEVEL_LABEL, levelOf, needsCheck, pct, toneOf, valueLevel, VALUES_ONLY,
  type Row, type TableState, type Update,
} from "./planState";
import { RULE_GROUPS, SHORT } from "./ruleText";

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

/** One target table: which rows feed it, how each of its columns is filled, and its code values. */
export default function TableReview({ state, info, rules, file, system, update, report, loose, several, open, busy, run, onDownload }: Props) {
  const [view, setView] = useState<"picture" | "table">("picture");
  const [onlyCheck, setOnlyCheck] = useState(false);
  const [expanded, setExpanded] = useState<Set<string>>(new Set()); // targets showing their full ranking

  const { table, plan, rows, codes, structure } = state;
  const column = (target: string) => target.slice(table.length + 1); // "loan.status" -> "status"
  const codeListOf = (target: string) => info.coded?.[target];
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

  const byTarget = new Map(rows.map((r) => [r.target, r]));
  const targets = info.targets;
  const mandatory = new Set(info.mandatory ?? []);
  const keys = new Set(info.keys ?? []);
  const required = targets.filter((t) => mandatory.has(t) && !byTarget.has(t)); // must be filled, and are not
  const shownTargets = targets.filter((t) => !onlyCheck || (byTarget.has(t) ? needsCheck(byTarget.get(t)!) : mandatory.has(t)));
  const toCheck = rows.filter(needsCheck).length;
  const usedHere = new Set(rows.flatMap((r) => r.sources));
  const links: DiagramLink[] = rows.flatMap((r) => r.sources.map((source) => ({ source, target: r.target, tone: toneOf(r), label: SHORT[r.rule] ?? "" })));
  const codedRows = rows.filter((r) => codeListOf(r.target));
  const broken = rows.filter((r) => r.error).length;

  const suggestCodes = () =>
    run(async () => {
      const got = await valueSuggestions(file, { ...jobOf(state), value_mappings: [] }, system);
      update(table, (cur) => ({ ...cur, codes: got.map((c) => ({ ...c, values: c.values.map((v) => ({ ...v, chosen: v.target_value ?? "" })) })) }));
      const missing = got.reduce((n, c) => n + c.values.filter((v) => v.target_value === null).length, 0);
      return `Code values suggested for ${got.length} column${got.length === 1 ? "" : "s"} of ${table}${missing ? `; ${missing} values need you to pick a code` : ""}.`;
    });
  const setCode = (ci: number, vi: number, value: string) =>
    update(table, (cur) => ({
      ...cur,
      codes: cur.codes!.map((c, i) => (i !== ci ? c : { ...c, values: c.values.map((v, j) => (j === vi ? { ...v, chosen: value } : v)) })),
    }));

  const paramInputs = (r: Row) => {
    const text = (name: string, label: string, width = 5) => (
      <label className="param">
        {label}{" "}
        <input type="text" size={width} value={String(r.params[name] ?? "")} aria-label={`${label} for ${column(r.target)}`}
               onChange={(e) => ed.setParam(r, name, e.target.value)} />
      </label>
    );
    const num = (name: string, label: string) => (
      <label className="param">
        {label}{" "}
        <input type="number" min={1} value={String(r.params[name] ?? "")} aria-label={`${label} for ${column(r.target)}`}
               onChange={(e) => ed.setParam(r, name, e.target.value === "" ? "" : Number(e.target.value))} />
      </label>
    );
    const pick = (name: string, label: string, options: string[]) => (
      <label className="param">
        {label}{" "}
        <select value={String(r.params[name] ?? "")} aria-label={`${label} for ${column(r.target)}`} onChange={(e) => ed.setParam(r, name, e.target.value)}>
          {options.map((o) => (
            <option key={o}>{o}</option>
          ))}
        </select>
      </label>
    );
    switch (r.rule) {
      case "lpad":
        return <>{num("width", "to length")}{text("fill", "with", 1)}</>;
      case "split_part":
        return <>{text("delimiter", "split on", 2)}{num("index", "take part")}</>;
      case "substring":
        return <>{num("start", "from character")}{num("length", "length")}</>;
      case "join":
        return text("separator", "joined with", 2);
      case "date":
        return pick("format", "source writes dates as", rules?.date_formats ?? []);
      case "number":
        return pick("style", "source writes numbers as", rules?.number_styles ?? []);
      case "constant":
        return text("value", "value on every row", 16);
      default:
        return null;
    }
  };

  const fromCell = (r: Row) => (
    <>
      <div className="editor">
        <select aria-label={`Rule for ${column(r.target)}`} value={r.rule} onChange={(e) => (e.target.value === "" ? ed.clear(r.target) : ed.setRule(r, e.target.value))}>
          {RULE_GROUPS.map((g) => (
            <optgroup key={g.label} label={g.label}>
              {g.rules.map(([rule, label]) => (
                <option key={rule} value={rule}>
                  {label}
                </option>
              ))}
            </optgroup>
          ))}
          <option value="">— leave this target empty —</option>
        </select>
        {r.sources.map((_, i) => (
          <span key={i} className="source">
            <select
              aria-label={`Source column ${i + 1} for ${column(r.target)}`}
              value={r.sources[i]}
              onChange={(e) => ed.edit(r, { sources: r.sources.map((s, j) => (j === i ? e.target.value : s)) })}
            >
              {plan.sources.map((s) => (
                <option key={s.name}>{s.name}</option>
              ))}
            </select>
            {r.rule === "join" && r.sources.length > 1 && (
              <button type="button" className="link" aria-label={`Remove ${r.sources[i]} from ${column(r.target)}`}
                      onClick={() => ed.edit(r, { sources: r.sources.filter((_, j) => j !== i) })}>
                remove
              </button>
            )}
          </span>
        ))}
        {r.rule === "join" && (
          <button type="button" className="link" onClick={() => ed.edit(r, { sources: [...r.sources, ed.spare()] })}>
            + add a column
          </button>
        )}
        {paramInputs(r)}
      </div>
      {codeListOf(r.target) && <div className="muted">Coded: {codeListOf(r.target)}</div>}
    </>
  );

  const resultCell = (r: Row) =>
    r.error ? (
      <div className="note">This rule cannot run: {r.error}</div>
    ) : (
      <>
        <div className="sample">{r.sample.length ? r.sample.join(" · ") : "(no values)"}</div>
        {r.misfits.count > 0 && (
          <div className="note">
            {r.misfits.count} of {r.misfits.rows} rows don't fit this rule, e.g. {r.misfits.examples.map((x) => `“${x}”`).join(", ")}. They get its
            best effort.
          </div>
        )}
        {r.note && <div className="note">{r.note}</div>}
      </>
    );

  const confidenceCell = (r: Row) => {
    if (edited(r))
      return (
        <>
          <span className="badge">Changed by you</span>{" "}
          <button type="button" className="small" onClick={() => ed.undo(r)}>
            Undo
          </button>
        </>
      );
    const level = levelOf(r);
    return (
      <>
        <span className={`badge ${level}`}>{LEVEL_LABEL[level]}</span>
        {level !== "approved" && <span className="pct">{pct(r.confidence)}</span>}
        {r.basis === ELSEWHERE && <div className="note">Approved for another source system; check it holds for this one.</div>}
        {r.basis === VALUES_ONLY && <div className="note">Chosen from the values alone; the column name matches nothing here.</div>}
        {r.basis === HEADER_ONLY && <div className="note">Chosen from the column name; the values look different.</div>}
      </>
    );
  };

  const otherSources = (target: string, current: string[]) => {
    const ranked = (plan.ranking[target] ?? []).filter((c) => !current.includes(c.source));
    const isOpen = expanded.has(target);
    const shown = isOpen ? ranked : ranked.filter((c) => c.score > 0).slice(0, 2);
    return (
      <div className="chips">
        {shown.length === 0 && <span>—</span>}
        {shown.map((c) => (
          <button type="button" key={c.source} title={`Fill ${column(target)} from ${c.source} instead`} onClick={() => ed.useSource(target, c.source)}>
            {c.source} <span>{pct(c.score)}</span>
          </button>
        ))}
        {ranked.length > 2 && (
          <button
            type="button"
            className="link"
            aria-expanded={isOpen}
            onClick={() =>
              setExpanded((s) => {
                const next = new Set(s);
                if (!next.delete(target)) next.add(target);
                return next;
              })
            }
          >
            {isOpen ? "Show fewer" : `Show all ${ranked.length}`}
          </button>
        )}
      </div>
    );
  };

  const keyNames = [...keys].map(column).join(", ");
  return (
    <>
      <p className="muted">
        {structure.filter && (
          <>
            Only rows where <strong>{structure.filter.column}</strong> is {structure.filter.values.join(" or ")} feed this table.{" "}
          </>
        )}
        {structure.group && (
          <>
            Each row repeats {structure.group.members[0].length} column{structure.group.members[0].length === 1 ? "" : "s"}{" "}
            {structure.group.members.length} times; every set that is not empty becomes a row, and rules are written against the first set.{" "}
          </>
        )}
        {report ? (
          <>
            <strong>{report.rows}</strong> rows feed {table}, <strong>{report.written}</strong> are written
            {report.duplicates > 0 && <>; {report.duplicates} identical rows collapsed to one per {keyNames}</>}
            {report.blank_key > 0 && <>; {report.blank_key} left out because {keyNames} is blank</>}.
          </>
        ) : (
          <>{plan.rows} rows feed {table}.</>
        )}
      </p>
      {report && report.conflicts > 0 && (
        <div className="banner error" role="alert">
          <strong>
            {report.conflicts} {report.conflicts === 1 ? "value" : "values"} of {keyNames} {report.conflicts === 1 ? "has" : "have"} rows that disagree.
          </strong>{" "}
          {table} holds one row per {keyNames}, so nothing can be saved or downloaded for it until they agree: change what fills the
          columns below, or correct the file.
          <ul>
            {report.conflict_examples.map((e, i) => (
              <li key={i}>
                {Object.entries(e.key).map(([k, v]) => `${k} ${v}`).join(", ")}:{" "}
                {Object.entries(e.differs).map(([c, values]) => `${c} is ${values.map((v) => `“${v}”`).join(" and ")}`).join("; ")}
              </li>
            ))}
          </ul>
        </div>
      )}
      {required.length > 0 && (
        <p className="banner warn" role="status">
          <strong>Required and not filled:</strong> {required.map(column).join(", ")}. The target insists on these, so saving waits until
          each is filled: from a source column, or with a constant if the file has nothing for it.
        </p>
      )}
      <div className="toolbar">
        <span>
          <strong>{rows.length}</strong> of {targets.length} target columns filled · <strong>{toCheck}</strong> to check
          {required.length > 0 && (
            <>
              {" "}
              · <strong>{required.length}</strong> required column{required.length === 1 ? "" : "s"} not filled
            </>
          )}
        </span>
        <span className="spacer" />
        <div className="pills" role="group" aria-label={`How to show the mapping for ${table}`}>
          <button type="button" aria-pressed={view === "picture"} onClick={() => setView("picture")}>
            Picture
          </button>
          <button type="button" aria-pressed={view === "table"} onClick={() => setView("table")}>
            Table
          </button>
        </div>
      </div>
      {view === "picture" && (
        <MappingDiagram
          // a column this table leaves alone is only a problem when no other table uses it either
          sources={plan.sources.map((s) => ({ name: s.name, used: usedHere.has(s.name) || !loose.has(s.name) }))}
          targets={targets.map((t) => ({
            id: t, label: column(t), filled: byTarget.has(t), coded: !!codeListOf(t),
            mandatory: mandatory.has(t), constant: byTarget.get(t)?.rule === "constant",
          }))}
          links={links}
          onLink={(source, target) => ed.useSource(target, source)}
          onOpen={showInTable}
        />
      )}
      <div hidden={view !== "table"}>
        <label className="check">
          <input type="checkbox" checked={onlyCheck} onChange={(e) => setOnlyCheck(e.target.checked)} /> Show only columns that need attention
        </label>
      </div>
      <div className="wrap" hidden={view !== "table"}>
        <table className="plan">
          <thead>
            <tr>
              <th scope="col">Target column</th>
              <th scope="col">Filled from</th>
              <th scope="col">Result</th>
              <th scope="col">Confidence</th>
              <th scope="col">Other source columns</th>
            </tr>
          </thead>
          <tbody>
            {shownTargets.map((t) => {
              const r = byTarget.get(t);
              const tags = (
                <>
                  {keys.has(t) && <span className="tag">key</span>} {mandatory.has(t) && <span className={r ? "tag" : "tag bad"}>required</span>}
                </>
              );
              if (!r)
                return (
                  <tr key={t} id={`row-${t}`} className={mandatory.has(t) ? "flag" : undefined}>
                    <td data-label="Target column" className="name">
                      {column(t)} {tags}
                    </td>
                    <td data-label="Filled from" colSpan={3}>
                      <span className="muted">Not filled. </span>
                      <select aria-label={`Fill ${column(t)} from`} value="" onChange={(e) => e.target.value && ed.fill(t, e.target.value)}>
                        <option value="">Fill from…</option>
                        {plan.sources.map((s) => (
                          <option key={s.name}>{s.name}</option>
                        ))}
                      </select>{" "}
                      <button type="button" className="small" aria-label={`Fill ${column(t)} with a constant`} onClick={() => ed.fillConstant(t)}>
                        Use a constant
                      </button>
                    </td>
                    <td data-label="Other source columns">{otherSources(t, [])}</td>
                  </tr>
                );
              return (
                <tr key={t} id={`row-${t}`} className={needsCheck(r) ? "flag" : undefined}>
                  <td data-label="Target column" className="name">
                    {column(t)} {tags}
                  </td>
                  <td data-label="Filled from">{fromCell(r)}</td>
                  <td data-label="Result">{resultCell(r)}</td>
                  <td data-label="Confidence">{confidenceCell(r)}</td>
                  <td data-label="Other source columns">{otherSources(t, r.sources)}</td>
                </tr>
              );
            })}
            {shownTargets.length === 0 && (
              <tr>
                <td colSpan={5} className="muted">
                  Nothing needs attention.
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>

      <h3 className="sub">Code values of {table}</h3>
      {codedRows.length === 0 ? (
        <p className="muted">None of the filled columns of {table} uses a code list, so there is nothing to translate.</p>
      ) : (
        <>
          <p className="muted">
            {codedRows.length} of the filled columns hold codes, not text. For each, pick the target code that every source value stands for.
          </p>
          {codes === null ? (
            <button onClick={suggestCodes} disabled={busy || broken > 0}>
              Suggest code values for {codedRows.length} column{codedRows.length === 1 ? "" : "s"}
            </button>
          ) : (
            codes.map((c, ci) => (
              <div key={c.target} className="codes">
                <h3>
                  {c.sources.join(" + ")} → {column(c.target)} <span className="muted">code list {c.code_name}</span>
                </h3>
                {c.too_many ? (
                  <p className="banner warn">
                    This column has {c.distinct} different values, too many for a code list. Check that the right source fills it.
                  </p>
                ) : (
                  <div className="wrap">
                    <table>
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
                            <tr key={v.source_value} className={!v.chosen || (!changed && level !== "high" && level !== "approved") ? "flag" : undefined}>
                              <td data-label="Source value" className="name">
                                {v.source_value}
                              </td>
                              <td data-label="Rows">{v.count}</td>
                              <td data-label="Target code">
                                <select
                                  aria-label={`Target code for ${column(c.target)} value ${v.source_value}`}
                                  value={v.chosen}
                                  onChange={(e) => setCode(ci, vi, e.target.value)}
                                >
                                  <option value="">(leave as it is)</option>
                                  {(info.code_lists?.[c.code_name] ?? []).map((o) => (
                                    <option key={o.value} value={o.value}>
                                      {o.value} – {o.description}
                                    </option>
                                  ))}
                                </select>
                              </td>
                              <td data-label="Suggestion">
                                {changed ? (
                                  <span className="badge">Changed by you</span>
                                ) : v.target_value === null ? (
                                  <span className="badge low">No suggestion — pick one</span>
                                ) : (
                                  <>
                                    <span className={`badge ${level}`}>{LEVEL_LABEL[level]}</span>
                                    {level !== "approved" && <span className="pct">{v.basis}</span>}
                                  </>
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
            ))
          )}
        </>
      )}
      {several && (
        <div className="actions">
          <button className="small" onClick={() => onDownload("file")} disabled={busy || broken > 0 || rows.length === 0 || (report?.conflicts ?? 0) > 0}>
            Download {table} as a file
          </button>
          <button className="small" onClick={() => onDownload("sql")} disabled={busy || broken > 0 || rows.length === 0}>
            Download the SQL for {table}
          </button>
        </div>
      )}
    </>
  );
}
