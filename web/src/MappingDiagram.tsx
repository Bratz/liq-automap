import { useRef, useState, type PointerEvent } from "react";

export type Tone = "good" | "warn" | "bad" | "info";
export type DiagramLink = { source: string; target: string; tone: Tone; label: string };
type Props = {
  sources: { name: string; used: boolean; role?: string }[]; // role: what the column does other than fill a target ("routes rows")
  // generated: "constant", "numbered"; flag: what is wrong with what fills it ("blank values")
  targets: { id: string; label: string; filled: boolean; coded: boolean; mandatory?: boolean; generated?: string; flag?: string }[];
  links: DiagramLink[];
  onLink?: (source: string, target: string) => void; // absent = a read-only picture
  onOpen?: (target: string) => void; // a target was chosen with nothing picked up: show its details
};

const ROW = 38; // px from one box to the next; the lines are drawn from these, not measured
const BOX = 32;
const TAG = "shrink-0 rounded-full px-1.5 text-[0.6875rem] leading-4 font-medium";
const TAGS = {
  plain: `${TAG} bg-accent-50 text-accent-700 dark:bg-accent-500/15 dark:text-accent-300`,
  bad: `${TAG} bg-error-50 text-error-700 dark:bg-error-500/15 dark:text-error-300`,
  quiet: `${TAG} border border-dashed border-edge-strong text-neutral-500 dark:text-neutral-400`,
  soft: `${TAG} text-neutral-500 dark:text-neutral-400`,
};
const y = (i: number) => i * ROW + BOX / 2;

/** Source columns on the left, target columns on the right, a line for every source a target is filled from. */
export default function MappingDiagram({ sources: inFileOrder, targets, links, onLink, onOpen }: Props) {
  const [picked, setPicked] = useState(""); // a source chosen by click or keyboard, waiting for its target
  const [hot, setHot] = useState(""); // the box under the pointer or focus: its lines stand out
  const [drag, setDrag] = useState<{ source: string; x0: number; y0: number; x: number; y: number; over: string } | null>(null);
  const moved = useRef(false);

  const targetRow = new Map(targets.map((t, i) => [t.id, i]));
  // a source sits beside the first target it fills, so the lines run across instead of through each other;
  // columns that fill nothing follow, in the file's order
  const beside = new Map<string, number>();
  for (const l of links) {
    const row = targetRow.get(l.target);
    if (row !== undefined) beside.set(l.source, Math.min(beside.get(l.source) ?? row, row));
  }
  const sources = [...inFileOrder].sort((a, b) => (beside.get(a.name) ?? 1e9) - (beside.get(b.name) ?? 1e9));
  const sourceRow = new Map(sources.map((s, i) => [s.name, i]));
  const height = Math.max(sources.length, targets.length, 1) * ROW;
  const drawn = links.filter((l) => sourceRow.has(l.source) && targetRow.has(l.target));
  const lit = (l: DiagramLink) => hot === "" || hot === `s:${l.source}` || hot === `t:${l.target}`;
  const link = (source: string, target: string) => {
    setPicked("");
    onLink?.(source, target);
  };

  const targetAt = (x: number, yy: number) =>
    (document.elementFromPoint(x, yy)?.closest("[data-target]") as HTMLElement | null)?.dataset.target ?? "";
  const down = (e: PointerEvent<HTMLButtonElement>, source: string) => {
    if (!onLink || e.button !== 0) return;
    const box = e.currentTarget.getBoundingClientRect();
    e.currentTarget.setPointerCapture(e.pointerId);
    moved.current = false;
    setDrag({ source, x0: box.right, y0: box.top + box.height / 2, x: e.clientX, y: e.clientY, over: "" });
  };
  const move = (e: PointerEvent<HTMLButtonElement>) => {
    if (!drag) return;
    if (Math.hypot(e.clientX - drag.x0, e.clientY - drag.y0) > 8) moved.current = true;
    setDrag({ ...drag, x: e.clientX, y: e.clientY, over: targetAt(e.clientX, e.clientY) });
  };
  const up = () => {
    if (!drag) return;
    if (moved.current && drag.over) link(drag.source, drag.over);
    setDrag(null);
  };

  return (
    <div>
      <div className="mb-1.5 grid grid-cols-[minmax(0,1fr)_minmax(72px,20%)_minmax(0,1fr)]">
        <span className="label">Source columns</span>
        <span />
        <span className="label">Target columns</span>
      </div>
      {picked && (
        <p className="caption mb-2">
          <span className="ident">{picked}</span> is selected: choose its target.{" "}
          <button type="button" className="text-accent-700 underline dark:text-accent-300" onClick={() => setPicked("")}>
            Cancel
          </button>
        </p>
      )}
      <div className="diagram" style={{ minHeight: height }}>
        <ul aria-label="Source columns">
          {sources.map((s) => (
            <li key={s.name} style={{ height: ROW }}>
              <button
                type="button"
                className={`box source${s.used ? "" : " loose"}${picked === s.name || drag?.source === s.name ? " picked" : ""}`}
                aria-pressed={onLink ? picked === s.name : undefined}
                title={s.role ? `${s.name}: ${s.role}` : s.used ? s.name : `${s.name}: not used anywhere yet`}
                onPointerDown={(e) => down(e, s.name)}
                onPointerMove={move}
                onPointerUp={up}
                onPointerCancel={() => setDrag(null)}
                onClick={() => onLink && !moved.current && setPicked(picked === s.name ? "" : s.name)}
                onMouseEnter={() => setHot(`s:${s.name}`)}
                onMouseLeave={() => setHot("")}
                onFocus={() => setHot(`s:${s.name}`)}
                onBlur={() => setHot("")}
              >
                <span className="text">{s.name}</span>
                {s.role ? <span className={TAGS.plain}>{s.role}</span> : !s.used && <span className={TAGS.bad}>not used</span>}
              </button>
            </li>
          ))}
        </ul>
        <div className="lines" style={{ height }}>
          <svg viewBox={`0 0 100 ${height}`} preserveAspectRatio="none" aria-hidden="true">
            {drawn.map((l) => {
              const a = y(sourceRow.get(l.source)!);
              const b = y(targetRow.get(l.target)!);
              return <path key={`${l.source}>${l.target}`} className={`${l.tone}${lit(l) ? "" : " dim"}`} d={`M0,${a} C50,${a} 50,${b} 100,${b}`} />;
            })}
          </svg>
          {/* one label per target, where its line arrives: in the middle the lines cross and the labels piled up */}
          {[...new Map(drawn.filter((l) => l.label && lit(l)).map((l) => [l.target, l])).values()].map((l) => (
            <span key={l.target} className={`rule ${l.tone}`} style={{ top: y(targetRow.get(l.target)!) }}>
              {l.label}
            </span>
          ))}
        </div>
        <ul aria-label="Target columns">
          {targets.map((t) => (
            <li key={t.id} style={{ height: ROW }}>
              <button
                type="button"
                data-target={t.id}
                className={`box target${t.filled ? "" : " loose"}${drag?.over === t.id ? " over" : ""}`}
                title={t.filled ? t.label : `${t.label}: ${t.mandatory ? "must be filled before saving" : "not filled"}`}
                onClick={() => (picked ? link(picked, t.id) : onOpen?.(t.id))}
                onMouseEnter={() => setHot(`t:${t.id}`)}
                onMouseLeave={() => setHot("")}
                onFocus={() => setHot(`t:${t.id}`)}
                onBlur={() => setHot("")}
              >
                <span className="text">{t.label}</span>
                {t.coded && <span className={TAGS.plain}>code</span>}
                {t.generated && <span className={TAGS.plain}>{t.generated}</span>}
                {t.flag && <span className={TAGS.bad}>{t.flag}</span>}
                {t.filled && t.mandatory && <span className={TAGS.soft}>required</span>}
                {!t.filled && (t.mandatory ? <span className={TAGS.bad}>required</span> : <span className={TAGS.quiet}>not filled</span>)}
              </button>
            </li>
          ))}
        </ul>
      </div>
      {drag && moved.current && (
        <svg className="rubber" aria-hidden="true">
          <line x1={drag.x0} y1={drag.y0} x2={drag.x} y2={drag.y} />
        </svg>
      )}
      <p className="caption mt-3 flex flex-wrap items-center gap-x-4 gap-y-1">
        <span><span className="key good" /> high or approved</span>
        <span><span className="key warn" /> check</span>
        <span><span className="key bad" /> low or cannot run</span>
        <span><span className="key info" /> changed by you</span>
        {onLink && <span className="ml-auto">Drag a source onto a target, or select one then the other.</span>}
      </p>
    </div>
  );
}
