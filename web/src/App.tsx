import { useEffect, useState } from "react";
import { getHealth, getTables, type Health, type TargetTable } from "./api";
import Predict from "./Predict";
import Review from "./Review";

type Page = "predict" | "admin";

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
      .catch((e: Error) => setError(`Cannot reach the API: ${e.message}`));
  }, []);

  return (
    <>
      <h1>Column automapper</h1>
      <nav>
        {(["predict", "admin"] as const).map((p) => (
          <button key={p} onClick={() => setPage(p)} aria-current={page === p ? "page" : undefined}>
            {p === "predict" ? "Predict" : "Admin"}
          </button>
        ))}
        {health && (
          <span className="muted">
            {tables.length} target tables
            {!health.writes && " · saving is switched off"}
          </span>
        )}
      </nav>
      {error && <p role="alert">{error}</p>}
      {/* both stay mounted: an upload and its edits, and the admin sign-in, survive switching pages */}
      <div hidden={page !== "predict"}>
        <Predict tables={tables} writes={health?.writes ?? false} />
      </div>
      <div hidden={page !== "admin"}>
        <Review enabled={health?.admin ?? false} visible={page === "admin"} onRetrained={setTables} />
      </div>
    </>
  );
}
