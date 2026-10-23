import { ArrowRightLeft, BookOpen, Library, Monitor, Moon, Settings, ShieldCheck, Sun, Workflow } from "lucide-react";
import { useEffect, useState } from "react";
import { getHealth, getRules, getTables, type Health, type RuleCatalogue, type TargetTable } from "./api";
import { BANDS } from "./planState";
import Guide from "./Guide";
import Predict from "./Predict";
import Review from "./Review";
import Saved from "./Saved";
import { Alert, cn, Segmented, useThemeMode, type ThemeMode } from "./ui";

type Page = "predict" | "saved" | "admin" | "setup" | "guide";
const PAGES: { id: Page; label: string; icon: typeof Workflow }[] = [
  { id: "predict", label: "Map a file", icon: Workflow },
  { id: "saved", label: "Saved mappings", icon: Library },
  { id: "admin", label: "Review", icon: ShieldCheck },
  { id: "setup", label: "Admin", icon: Settings },
  { id: "guide", label: "How this works", icon: BookOpen },
];

export default function App() {
  const [page, setPage] = useState<Page>("predict");
  const [health, setHealth] = useState<Health | null>(null);
  const [tables, setTables] = useState<TargetTable[]>([]);
  const [rules, setRules] = useState<RuleCatalogue | null>(null);
  const [error, setError] = useState("");
  const [rail, setRail] = useState<HTMLDivElement | null>(null); // where the current page puts its controls
  const [mode, setMode] = useThemeMode();

  useEffect(() => {
    Promise.all([getHealth(), getTables(), getRules()])
      .then(([h, t, r]) => {
        setHealth(h);
        setTables(t);
        setRules(r);
        if (r.bands) Object.assign(BANDS, r.bands);
      })
      .catch((e: Error) => setError(e.message));
  }, []);

  return (
    <div className="min-h-screen">
      <aside className="border-b border-edge bg-surface-card lg:fixed lg:inset-y-0 lg:left-0 lg:z-40 lg:flex lg:w-80 lg:flex-col lg:border-b-0 lg:border-r">
        <div className="flex h-14 shrink-0 items-center gap-3 border-b border-edge-subtle px-5">
          <span className="flex h-8 w-8 items-center justify-center rounded-lg bg-primary-900 text-white ring-1 ring-accent-500/60 dark:bg-primary-800">
            <ArrowRightLeft className="h-4 w-4" aria-hidden />
          </span>
          <span className="text-body font-medium tracking-[-0.01em]">Dovetail</span>
        </div>
        <nav aria-label="Pages" className="flex shrink-0 flex-wrap gap-1 p-3 lg:flex-col lg:flex-nowrap">
          {PAGES.map((p) => (
            <button
              key={p.id} onClick={() => setPage(p.id)} aria-current={page === p.id ? "page" : undefined}
              className={cn(
                "flex h-9 shrink-0 items-center gap-2.5 rounded-lg px-3 text-body-sm font-medium transition-colors",
                page === p.id
                  ? "bg-primary-900 text-white dark:bg-primary-700"
                  : "text-neutral-600 hover:bg-primary-50 hover:text-primary-900 dark:text-neutral-300 dark:hover:bg-primary-800/50 dark:hover:text-neutral-50",
              )}
            >
              <p.icon className={cn("h-4 w-4", page === p.id ? "text-white" : "text-neutral-400")} aria-hidden />
              {p.label}
            </button>
          ))}
        </nav>
        <div ref={setRail} className="min-h-0 flex-1 overflow-y-auto border-t border-edge-subtle" />
      </aside>

      <div className="lg:pl-80">
        <header className="sticky top-0 z-30 flex h-14 items-center gap-4 border-b border-edge bg-surface-card/80 px-6 backdrop-blur">
          <h1 className="page-title">{PAGES.find((p) => p.id === page)!.label}</h1>
          <span className="flex-1" />
          <Segmented<ThemeMode>
            label="Colour mode" value={mode} onChange={setMode}
            options={[
              { value: "system", label: <Monitor className="h-4 w-4" aria-label="Follow the system" /> },
              { value: "light", label: <Sun className="h-4 w-4" aria-label="Light" /> },
              { value: "dark", label: <Moon className="h-4 w-4" aria-label="Dark" /> },
            ]}
          />
        </header>
        <main className="px-6 py-6">
          {error && (
            <Alert tone="error" role="alert">
              The mapping service can't be reached ({error}). Reload the page to try again.
            </Alert>
          )}
          {!error && !health && <p className="caption">Loading…</p>}
          {/* every page stays mounted: an upload and its edits, and the admin sign-in, survive switching pages */}
          {health && (
            <>
              <div hidden={page !== "predict"}>
                <Predict tables={tables} rules={rules} writes={health.writes} rail={page === "predict" ? rail : null} />
              </div>
              <div hidden={page !== "saved"}>
                <Saved visible={page === "saved"} />
              </div>
              <div hidden={page !== "admin" && page !== "setup"}>
                <Review part={page === "setup" ? "setup" : "review"} enabled={health.admin} visible={page === "admin" || page === "setup"} tables={tables} onTables={setTables} />
              </div>
              <div hidden={page !== "guide"}>
                <Guide />
              </div>
            </>
          )}
        </main>
      </div>
    </div>
  );
}
