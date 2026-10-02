import type { ReactNode } from "react";

const Section = ({ title, children }: { title: string; children: ReactNode }) => (
  <section className="card-base p-5">
    <h2 className="section-title mb-2">{title}</h2>
    <div className="space-y-2 text-body-sm text-neutral-600 dark:text-neutral-300">{children}</div>
  </section>
);

/** The longer explanations, kept off the working screens. */
export default function Guide() {
  return (
    <div className="mx-auto grid max-w-4xl gap-4">
      <Section title="From a file to target tables">
        <p>
          Upload a CSV with column names in its first row and name the source system it comes from. The tables the file fills are
          suggested from its column names; you confirm them. One file can fill several tables, and every column of the file has to be
          used by at least one of them before the mapping can be saved.
        </p>
        <p>
          A table can take every row, only the rows a record-type column selects (rows where rec_type is LOAN), or one row for each
          numbered set of columns in a row (collateral_1, collateral_2). A table holds one row per key: identical rows are collapsed, a
          row with a blank key is left out, and rows that share a key but disagree block saving until the mapping or the file is corrected.
        </p>
      </Section>
      <Section title="How a column is filled">
        <p>
          Each target column is filled by one rule: a copy, a tidy-up (trim, case, padding), a split (part of a name or of delimited
          text), a join of several columns, a date or number reformat, or a constant. Rules are suggested and can be changed; the
          result shows a few output values and how many rows the rule does not fit. Those rows still get the rule's best effort.
        </p>
        <p>
          Columns marked required must be filled before saving: from a source column, or with a constant when the file has nothing
          for them. Columns that hold codes have their source values matched to the target's code list in the code-values step.
        </p>
      </Section>
      <Section title="Confidence and approval">
        <p>
          A suggestion comes from the column's name and from its values. High is 80% and above, low is below 60%. A suggestion resting
          on the name alone or the values alone is marked for checking and is never approved automatically.
        </p>
        <p>
          On save, a suggestion you left unchanged, at or above the level an admin set for its table and supported by both name and
          values, is approved straight away; everything else waits for an admin. Which tables a file feeds, and which rows feed each,
          always waits for an admin. Once approved, a mapping is reused for the same source system, and code values need no retraining.
        </p>
      </Section>
      <Section title="What you can download">
        <p>
          The mapped file has one column per filled target column, with code values translated: a CSV for one table, a zip of CSVs for
          several. The SQL is one INSERT … SELECT per target table in generic ANSI SQL, reading from a staging table that holds the
          file as loaded. It is a specification for review, with notes on what needs a dialect-specific function, and is never run here.
        </p>
      </Section>
    </div>
  );
}
