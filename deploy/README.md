# Deploying the LIQ automapper (OCI VM + Vercel)

**Status: live since 2026-10-02** — https://liq-automap.vercel.app, API at
https://liq.161-33-9-182.sslip.io. It serves the synthetic demo schema (no target data mounted),
with saving on and admin sign-in enabled (see *Switches*). Same shape as uc05-liquidity-demo. Every
push to `main` redeploys both: the API through `deploy-oci.yml`, the page through Vercel's GitHub
integration (connected 2026-10-02). They run side by side, so a page change must tolerate the
previous API for a few minutes.

The VM cannot be reached over SSH from the development machine, so the one-time VM steps below were
run from GitHub runners instead: a bootstrap workflow (deploy key, clone, `.env`, first build; removed
once it had run, in the git history as `bootstrap-oci.yml`) and `caddy-oci.yml` (make Caddy pick up the
site block after vam-portal's deploy has pulled it; hand-run and safe to re-run). The VM is ARM (Ampere A1), which is why `api/requirements.txt`
picks the TensorFlow package by CPU type.

```
Browser ─▶ Vercel (React, web/)   ── rewrite /api/* ─▶ https://liq.161-33-9-182.sslip.io
                                                          │
     OCI VM (shared with vam-portal, uc05) ── Caddy :80/:443 (vam-portal's) ─▶ liq-api:8070
                                                          liq-db (own volume)
```

Names used throughout — change them in one pass if they are wrong:
GitHub repo `liq-automap`, VM clone `~/liq-automap`, deploy key `~/.ssh/liq_deploy`,
host `liq.161-33-9-182.sslip.io` (the VM IP taken from uc05's files).

## GitHub
```bash
git add -A && git commit -m "Initial commit"
gh repo create liq-automap --private --source . --push
```
`.env`, `target/` and `deploy/oci/target/` are gitignored: no secrets and no target data in the repo.

## One-time on the VM
1. Clone the repo to `~/liq-automap` with a read-only deploy key `~/.ssh/liq_deploy`.
2. No new ports: 80/443 are already open for vam-portal; this stack publishes nothing.

## Deploy
```bash
cd ~/liq-automap/deploy/oci
cp .env.example .env            # fill LIQ_DB_PASSWORD and LIQ_ADMIN_PASSWORD
mkdir -p target                 # optional: the target tables, one CSV per table, plus datatypes.csv (and codes.csv)
docker builder prune -f         # before the build: a failed build must not leave the disk full
sudo docker compose up -d --build   # db -> api (creates its one table, then trains the model before answering)
docker builder prune -f
docker network inspect oci_default   # both caddy and liq-api must be listed
sudo docker compose exec -T liq-api python -c "import urllib.request as u; print(u.urlopen('http://localhost:8070/api/v1/health').read().decode())"
```
`tables` in the health reply says which schema was loaded: an empty `target/` gives the
built-in demo schema (11 tables). One model per table is trained on first start and kept in the `liq_model`
volume; after changing the target files, retrain from the Admin page (or
`sudo docker volume rm liq_liq_model` with the stack down). The image carries TensorFlow, so it is
large (well over 1 GB) — check the VM's free disk before the first build.

**Then — and only then — the Caddy block.** Append `deploy/oci/Caddyfile.liq` to
`vam-portal/deploy/oci/Caddyfile` and reload (the command is in that file). It's the one change that
reaches outside this repo: additive only, never edit the siblings' blocks.

## Auto-deploy (after the one-time steps above)
`.github/workflows/deploy-oci.yml`: every push to `main` runs the tests on GitHub (SQLite, no
Postgres), then SSHes into the VM, pulls, rebuilds, and waits for `/api/v1/health`. Web-only and
docs-only pushes don't trigger it. Secrets: `VM_HOST`, `VM_USER`, `VM_SSH_KEY` — until `VM_HOST` is
set the deploy job is skipped. It never copies target data and never touches the Caddyfile.

## Vercel
Project `liq-automap`, **Root Directory `web/`**, preset Vite (build `npm run build`, output
`dist`), no environment variables. The project is connected to this repository, so pushes deploy by themselves;
`npx vercel@latest --prod` from the repo root deploys by hand. `web/vercel.json` rewrites `/api/*` to the VM's **HTTPS** host — an `http://`
destination makes Vercel 403 every POST. The page calls the API same-origin through that rewrite, so
the API needs no CORS setting.

## Switches (compose `environment:`)
- `LIQ_API_ALLOW_WRITES=0` — users cannot save mappings (403) and the page says saving is off. With
  it on, a saved suggestion can be approved automatically (see the Admin page's levels), so on a
  public site anyone with the URL can put a mapping into effect; an admin can reverse it. As in
  the article, users save without signing in and each save stores the whole uploaded file in the
  database for retraining, so a public deployment must stay at 0. Predictions still work.
- `LIQ_ADMIN_PASSWORD=` — the Admin page's sign-in (review, approve/reject, retrain). Empty disables
  it. It is one shared password with no attempt limiting: make it long and random.

To change either on the live site without SSH: set the `LIQ_ADMIN_PASSWORD` repository secret, then
run the hand-run workflow `configure-oci.yml` (tick "allow writes" to turn saving on). It rewrites
those two lines of the VM's `.env` and restarts the API.

## Database tables
`db.py` creates any table that is missing on start-up and never alters one. Column mappings moved
from `column_mappings` to `mapping_rules` on 2026-10-02 (per source system, with room for rules);
the old table is left in the live database, unused, and can be dropped by hand. There is still no
migration tool: bring in Alembic, as uc05 does, before changing a table that holds real data.

## What is public once deployed
Anyone with the URL can upload a CSV (5 MB cap, processed in memory) and see the target column
names, and can look up which source systems have saved mappings and what those mappings are (read-only).
Changing them needs admin sign-in; the stored files are not served by the
API at all (they sit in the `uploads` table, with no retention limit — delete rows there to remove one). If the real
target schema must not be public, put sign-in in front before mounting real data in `target/`.

## If the VM's IP changes
Change it together in: the Caddy block, `web/vercel.json`, and the `VM_HOST` secret.
