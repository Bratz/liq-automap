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
      <Section title="What Dovetail does">
        <p>
          Dovetail fits source files to target tables. For every column of a target table it suggests which source column fills it and
          by what rule, shows what the suggestion rests on, and leaves the decision with you. What you save is reviewed by an admin, and
          the approved mappings are handed to the ETL team as SQL and a specification.
        </p>
      </Section>
      <Section title="From a file to target tables">
        <p>
          Upload a CSV with column names in its first row and name the source system it comes from. The tables the file fills are
          suggested from its column names; you confirm them. One file can fill several tables, and every column of the file has to be
          used by at least one of them, or marked as not migrated, before the mapping can be saved.
        </p>
        <p>
          A table can take every row, only the rows a record-type column selects (rows where rec_type is LOAN), or one row for each
          numbered set of columns in a row (collateral_1, collateral_2). A table holds one row per key: identical rows are collapsed, a
          row with a blank key is left out, and rows that share a key but disagree block saving until the mapping or the file is corrected.
        </p>
        <p>
          Several files can be uploaded together and read as one source. They are joined only where the source dictionaries say how one
          file points at another; files with no such link are refused, with the reason.
        </p>
        <p>
          A mainframe file (.dat, EBCDIC or ASCII) is read with its COBOL copybook, which an admin adds as the source object's
          dictionary: choose that source object and the code page, and the file becomes rows. Fixed, variable (RDW) and variable
          blocked (BDW) records are found by themselves, or can be chosen, and so can IBM or IEEE floats. Repeated sets (OCCURS) are named ADR-TYP-1,
          ADR-TYP-2, and the names a copybook gives its values (88 levels) help match them to the target's codes.
        </p>
        <p>
          Under Column names, each column's name in words is shown: from the source dictionary, from what this source system's
          approved mappings remember, from the glossary, or as the language model reads it. Correct what is wrong and use the names: a
          name counts like a column name. They can be downloaded as a dictionary for an admin to add.
        </p>
      </Section>
      <Section title="How a column is filled">
        <p>
          Each target column is filled by one rule: a copy, a tidy-up (trim, case, padding), a split (part of a name or of delimited
          text), a join of several columns, a date or number reformat, one value or another by a test on a column, a constant, or a
          running number. A rule can be followed by up to two more. Rules are suggested and can be changed; the result shows a few
          output values and how many rows the rule does not fit. Those rows still get the rule's best effort.
        </p>
        <p>
          Columns marked required must be filled before saving: from a source column, or with a constant when the file has nothing
          for them. Columns that hold codes have their source values matched to the target's code list in the code-values step; values
          the target cannot take block saving until they are given a code.
        </p>
        <p>
          Where it is set up, a rule can also be written in words, one line each ("Issue date from ISSUE_DATE"). The answer fills the
          rule's row for you to check; it is never approved by itself.
        </p>
      </Section>
      <Section title="How a suggestion is made">
        <p>
          Several things are weighed into one score. The values of a source column are read by a model trained on the target table's
          own data, and each value votes for the target column it looks like. The column's name is compared with the names known for
          each target, with short forms written out (dcmnt for document). Where dictionaries give them, the names of columns and
          tables in business words are compared by meaning, against a target column's name and against what its dictionary says of it
          (description, comments, code labels), and so is a small sample of what text columns say. A column like one this source system
          had approved before, by its name and its values, leans to the same target; such a suggestion is never approved by itself.
        </p>
        <p>
          Columns that look alike one by one are told apart by how they stand together: dates by which comes first in a row and how
          far apart they are, and groups an admin confirmed (several amounts, identifiers or flags) by how full each is and how its
          values are spread. A column that looks like one of such a group and fits none of them well is pointed out: it may have no
          place in the target.
        </p>
        <p>
          Each confidence says what it was made of. The scores have been measured on simulated sources and invented samples, not
          yet on real files: treat a suggestion as a starting point.
        </p>
      </Section>
      <Section title="Confidence and approval">
        <p>
          High is 80% and above, low is below 60%. A suggestion resting on the name alone or the values alone, a generated running
          number, and a column chosen among lookalikes are marked for checking and are never approved automatically.
        </p>
        <p>
          On save, a suggestion you left unchanged, at or above the level an admin set for its table and supported by both name and
          values, is approved straight away; everything else waits for an admin. Which tables a file feeds, and which rows feed each,
          always waits for an admin. Once approved, a mapping is reused for the same source system, and code values need no retraining.
        </p>
      </Section>
      <Section title="Review and Admin">
        <p>
          Review is the admin's queue: everything saved, grouped by source system and target table, opening on what is pending. Each
          waiting item says why it was not approved on save. Suggestions kept shows how often suggestions were left as they were, and
          Status and progress shows how far each source system has got.
        </p>
        <p>
          Admin holds the set-up, one panel at a time: the target tables (added from their metadata workbooks, with their data CSVs later), the
          names of tables and columns in business words, lookalike columns, source dictionaries, the glossary of short forms, examples
          for rules written in words, the value model, and the level for automatic approval. Each panel says when a change counts. What
          waits for a retrain is listed in one banner, and Retrain the model applies it.
        </p>
      </Section>
      <Section title="What you can download">
        <p>
          The mapped file has one column per filled target column, with code values translated: a CSV for one table, a zip of CSVs for
          several. The SQL is one INSERT … SELECT per target table, reading from a staging table that holds the file as loaded, in
          generic ANSI SQL, PostgreSQL, Oracle or DB2. It is a specification for review, with notes on what to check, and is never run here.
        </p>
        <p>
          From Saved mappings, the approved mappings of a source system come as a specification workbook, which can be edited and read
          back in on the mapping page, and as a package for the ETL team with the SQL, the specification and its notes. A reconciliation
          compares what went into a table with what came out.
        </p>
      </Section>
      <Section title="The AI behind it">
        <p>
          The value model is ordinary machine learning: counts of short runs of characters into a linear classifier, one per target
          table. An admin can choose a character-level neural network in its place where the server has it installed; on our tests it
          was not ahead. Names and text are compared by meaning with a small embedding model, and rules written in words, proposals
          for lookalike columns and the names in words of a file's columns come from a language model. For a rule in words, the
          descriptions of the target columns the instruction is most likely about are looked up and given to it.
        </p>
        <p>
          All of these run on the same server as Dovetail's own service. No outside AI service is called, so what you upload is not sent to one.
        </p>
      </Section>
    </div>
  );
}
