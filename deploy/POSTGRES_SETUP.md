# PostgreSQL Setup on Intlab OpenShift (`perf-aidashboard`)

This guide documents the shared PostgreSQL 18 instance deployed in the
`perf-aidashboard` namespace on the Intlab OpenShift cluster. It hosts two
isolated databases — `perf_dashboard_prod` and `perf_dashboard_staging` — on a
single `StatefulSet` backed by a `20Gi` NVMe PVC (`lvms-vg-nvme`).

## Files

PostgreSQL:

- `deploy/openshift-postgresql-secret.yaml` — sanitized Secret template (commit-safe)
- `deploy/openshift-postgresql-configmap.yaml` — startup script (`50-init-dashboard-dbs.sh`) that idempotently creates roles and databases
- `deploy/openshift-postgresql-service.yaml` — `ClusterIP` Service (`postgresql:5432`)
- `deploy/openshift-postgresql-statefulset.yaml` — PostgreSQL 18 `StatefulSet` (`20Gi` `lvms-vg-nvme` PVC)
- `deploy/openshift-postgresql-secret.local.yaml` — gitignored local file with
  real credentials (never commit)

CloudBeaver (web DB GUI):

- `deploy/openshift-cloudbeaver-secret.yaml` — sanitized admin Secret template (commit-safe)
- `deploy/openshift-cloudbeaver-pvc.yaml` — `2Gi` `lvms-vg-nvme` PVC for workspace & saved connections
- `deploy/openshift-cloudbeaver-service.yaml` — `ClusterIP` Service (`cloudbeaver:8978`)
- `deploy/openshift-cloudbeaver-deployment.yaml` — CloudBeaver Community `Deployment`
- `deploy/openshift-cloudbeaver-route.yaml` — HTTPS Route (`edge` TLS, VPN-only)
- `deploy/openshift-cloudbeaver-secret.local.yaml` — gitignored local file with
  real credentials (never commit)

## 1. Generate Credentials (Local Only)

Copy the sanitized template and replace all `CHANGE_ME_*` placeholders with
strong random hex passwords:

```bash
cp deploy/openshift-postgresql-secret.yaml deploy/openshift-postgresql-secret.local.yaml
chmod 600 deploy/openshift-postgresql-secret.local.yaml

# Generate 4 strong hex passwords (safe for postgresql:// URLs without escaping):
for k in ADMIN_USER SUPERUSER PROD STAGING; do
  echo "${k}: $(openssl rand -hex 24)"
done
```

Edit `deploy/openshift-postgresql-secret.local.yaml` with the generated values.

## 2. Deploy Secret & PostgreSQL StatefulSet

```bash
oc apply -f deploy/openshift-postgresql-secret.local.yaml
oc apply -f deploy/openshift-postgresql-configmap.yaml
oc apply -f deploy/openshift-postgresql-service.yaml
oc apply -f deploy/openshift-postgresql-statefulset.yaml

# Wait for postgresql-0 to become Ready
oc -n perf-aidashboard rollout status statefulset/postgresql --timeout=180s
```

On startup, `ConfigMap/postgresql-init-scripts` (`50-init-dashboard-dbs.sh`)
idempotently creates:

- Role `perf_prod` owning database `perf_dashboard_prod` (`PUBLIC` revoked)
- Role `perf_staging` owning database `perf_dashboard_staging` (`PUBLIC` revoked)

## 3. Verify Databases & Roles

```bash
oc -n perf-aidashboard exec statefulset/postgresql -- psql -U postgres -c '\l'
oc -n perf-aidashboard exec statefulset/postgresql -- psql -U postgres -c '\du'
```

## 4. Connect via CloudBeaver Web GUI (VPN-only, No Port-Forward Needed)

CloudBeaver (the web edition of DBeaver) runs in `perf-aidashboard` behind an
internal-only HTTPS Route:

- **URL (Red Hat VPN required):** `https://cloudbeaver-perf-aidashboard.apps.ocp4.intlab.redhat.com`
- **Admin login:** `cbadmin` / `CB_ADMIN_PASSWORD` from your local gitignored
  `deploy/openshift-cloudbeaver-secret.local.yaml`

Deploy CloudBeaver:

```bash
cp deploy/openshift-cloudbeaver-secret.yaml deploy/openshift-cloudbeaver-secret.local.yaml
chmod 600 deploy/openshift-cloudbeaver-secret.local.yaml
# Set CB_ADMIN_PASSWORD using: openssl rand -hex 24

oc apply -f deploy/openshift-cloudbeaver-secret.local.yaml
oc apply -f deploy/openshift-cloudbeaver-pvc.yaml
oc apply -f deploy/openshift-cloudbeaver-service.yaml
oc apply -f deploy/openshift-cloudbeaver-deployment.yaml
oc apply -f deploy/openshift-cloudbeaver-route.yaml
oc -n perf-aidashboard rollout status deployment/cloudbeaver --timeout=180s
```

Inside CloudBeaver, add PostgreSQL connections using the in-cluster service host:

- **Host:** `postgresql.perf-aidashboard.svc`
- **Port:** `5432`
- **Staging:** Database `perf_dashboard_staging`, User `perf_staging`
- **Prod:** Database `perf_dashboard_prod`, User `perf_prod`

## 5. Connect Locally via `port-forward` (Desktop DBeaver / `psql`)

PostgreSQL itself stays internal (`postgresql.perf-aidashboard.svc:5432`). To
connect from a local CLI or desktop client:

```bash
oc -n perf-aidashboard port-forward svc/postgresql 5432:5432
```

Then connect to `localhost:5432` using `perf_prod` / `perf_dashboard_prod` or
`perf_staging` / `perf_dashboard_staging`.

## 6. Adding Another Project Database Later

To add a separate database for another project on the same instance:

```bash
oc -n perf-aidashboard exec -i statefulset/postgresql -- psql -U postgres <<'EOSQL'
CREATE ROLE other_project_app WITH LOGIN PASSWORD '<strong-password>';
CREATE DATABASE other_project OWNER other_project_app;
REVOKE ALL ON DATABASE other_project FROM PUBLIC;
EOSQL
```

## 7. Logical Backups

Cluster-wide daily backups run via `openshift-adp` (`schedule/sno-daily`). For
an on-demand logical backup:

```bash
oc -n perf-aidashboard exec statefulset/postgresql -- \
  pg_dump -U postgres -Fc perf_dashboard_prod > perf_dashboard_prod_$(date +%F).dump
```
