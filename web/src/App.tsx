import { useEffect, useState } from "react";
import { getHealth, getTables, type Health, type TargetTable } from "./api";
import Predict from "./Predict";
import Review from "./Review";

type Page = "predict" | "admin";
const PAGES: { id: Page; label: string }[] = [
  { id: "predict", label: "Map a file" },
  { id: "admin", label: "Review (admin)" },
];

export default function App() {
  const [page, setPage] = useState<Page>("predict");
  const [health, setHealth] = useState<Health | null>(null);
  const [tables, setTables] = useState<TargetTable[]>([]);
  const [error, setError] = useState("");

  useEffect(() => {
    Promise.all([getHealth(), getTables()])
      .then(([h, t]) => {
        setHealth(h);
        setTables(t);
      })
      .catch((e: Error) => setError(e.message));
  }, []);

  return (
    <>
      <header>
        <h1>Column automapper</h1>
        <p>Upload a source file and get a suggested target column and datatype for each of its columns.</p>
      </header>
      <nav aria-label="Pages">
        {PAGES.map((p) => (
          <button key={p.id} onClick={() => setPage(p.id)} aria-current={page === p.id ? "page" : undefined}>
            {p.label}
          </button>
        ))}
      </nav>
      {error && (
        <p className="banner error" role="alert">
          The mapping service can't be reached right now ({error}). Reload the page to try again.
        </p>
      )}
      {!error && !health && <p className="banner">Loading…</p>}
      {/* both stay mounted: an upload and its edits, and the admin sign-in, survive switching pages */}
      {health && (
        <>
          <div hidden={page !== "predict"}>
            <Predict tables={tables} writes={health.writes} />
          </div>
          <div hidden={page !== "admin"}>
            <Review enabled={health.admin} visible={page === "admin"} tables={tables} onTables={setTables} />
          </div>
        </>
      )}
    </>
  );
}
