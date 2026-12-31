# AI Inference Performance Dashboard

A comprehensive performance analysis dashboard for AI inference benchmarks including RHAIIS (Red Hat AI Inference Server), LLM-D (disaggregated LLM inference), vLLM-Omni (speech-in, speech-out, and text), and MLPerf submissions. This dashboard provides interactive visualizations and analysis of AI model performance across different accelerators, versions, and configurations.

## Features

### RHAIIS Dashboard

- **Interactive Performance Plots**: Compare throughput, latency, and efficiency metrics
- **Cost Analysis**: Calculate cost per million tokens with cloud provider pricing
- **Performance Rankings**: Identify top performers by throughput and latency
- **Regression Analysis**: Track performance changes between versions
- **Pareto Tradeoff Analysis**: Visualize performance trade-offs between competing objectives
- **Runtime Configuration Tracking**: View inference server arguments used
- **Multi-Accelerator Support**: Compare H200, MI300X, and TPU performance

### LLM-D Dashboard

- **Disaggregated Architecture Analysis**: Analyze LLM-D benchmark results with separated prefill/decode pods
- **Compare with RHAIIS**: Side-by-side performance comparison of LLM-D vs traditional RHAIIS architecture
  - Throughput vs Concurrency comparison
  - Latency analysis (TTFT, TPOT)
  - Detailed metrics and summary statistics
- **Performance Plots**: Interactive visualizations with multiple Y-axis metric options
- **Runtime Configuration Tracking**: View server configurations and deployment parameters

### Omni Dashboard

- **Speech, ASR, and text views**: Filter one consolidated CSV by modality, task type, load generator, model, runtime, accelerator, and concurrency
- **Speech-out metrics**: Audio TTFP, RTF, underrun, audio throughput, and streaming continuity
- **ASR metrics**: WER, RTFx, transcription throughput, and input-audio duration
- **Text metrics**: TTFT, TPOT, ITL, E2EL, and token throughput
- **Extensible schema**: One row per benchmark point; modality-inapplicable fields may be blank, and future metrics live in `extra_json`

### MLPerf Dashboard

Red Hat's PSAP team donated the MLPerf Dashboard to MLCommons, which now updates and maintains it.
[Open the MLPerf Dashboard](https://mlperf-dashboard-final-50577619532.us-west1.run.app).

## Key Metrics Analyzed

- **Throughput**: Output tokens per second, total tokens per second
- **Latency**: Time to First Token (TTFT), Time Per Output Token (TPOT), Inter-Token Latency (ITL)
- **Efficiency**: Throughput per tensor parallelism unit
- **Cost Efficiency**: Cost per million tokens across cloud providers
- **Error Rates**: Request success/failure analysis
- **Concurrency Performance**: Performance at different load levels
- **Disaggregated Architecture** (LLM-D): Prefill/decode pod configurations, replica scaling

## Directory Structure

```
performance-dashboard/
├── dashboard.py                    # Main dashboard application
├── dashboard_styles.py             # CSS styling file
├── mlperf_datacenter.py            # MLPerf dashboard module
├── llmd_dashboard.py               # LLM-D dashboard module
├── pyproject.toml                  # Project metadata and dependencies
├── requirements.txt                # Python dependencies
├── Dockerfile.openshift            # Container build configuration
├── .pre-commit-config.yaml         # Pre-commit hooks configuration
├── Makefile                        # Development commands
├── consolidated_dashboard.csv      # RHAIIS benchmark data. Get the latest csv data from the AWS S3 bucket.
├── llmd-dashboard.csv              # LLM-D benchmark data. Get the latest csv data from the AWS S3 bucket.
├── mlperf-data/                    # MLPerf data files
│   ├── mlperf-5.1.csv              # MLPerf v5.1 submission data
│   ├── mlperf-5.0.csv              # MLPerf v5.0 submission data
│   ├── summaries/                  # Dataset summaries (version controlled)
│   │   ├── README.md               # Dataset summary documentation
│   │   ├── deepseek-r1.csv         # DeepSeek-R1 token length summary
│   │   ├── llama3-1-8b-datacenter.csv  # Llama 3.1 8B token length summary
│   │   └── llama2-70b-99.csv       # Llama 2 70B token length summary
│   └── original/                   # Original datasets (NOT version controlled)
│       ├── README.md               # Download and usage instructions
│       └── generate_dataset_summaries.py  # Script to generate CSV summaries
├── manual_runs/scripts/            # Data processing scripts
│   └── import_manual_run_jsons.py  # Import manual benchmark results
├── deploy/                         # OpenShift deployment files
│   ├── openshift-deployment-staging.yaml  # Staging deployment (with S3)
│   ├── openshift-service-staging.yaml     # Staging service
│   └── openshift-route-staging.yaml       # Staging route
├── tests/                          # Test suite
│   ├── test_data_processing.py     # Data processing unit tests
│   ├── test_import_script.py       # Import script tests
│   ├── test_integration.py         # Integration tests
│   ├── test_mlperf_datacenter.py   # MLPerf module tests
│   ├── conftest.py                 # Shared fixtures
│   └── README.md                   # Test documentation
└── docs/                           # Documentation
    └── CODE_QUALITY.md             # Code quality guidelines
```

## Quick Start

### Local Development

1. **Clone the repository**:

   ```bash
   git clone https://github.com/openshift-psap/performance-dashboard.git
   cd performance-dashboard
   ```

2. **Set up Python environment**:

   ```bash
   python -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```

   > **Note**: `boto3` is included for optional S3 integration. See [S3 Configuration](#s3-configuration-optional) for details.

3. **Add your data**:
   - **RHAIIS data**: Place your `consolidated_dashboard.csv` in the root directory
   - **LLM-D data**: Place your `llmd-dashboard.csv` in the root directory
   - **MLPerf data**: MLPerf CSV files are included in `mlperf-data/` directory
   - Use the utilities in `manual_runs/scripts/` to process new benchmark data

4. **Run the dashboard**:

   ```bash
   streamlit run dashboard.py
   ```

5. **Access**: Open http://localhost:8501 in your browser
   - Switch between local views in the sidebar. Select **MLPerf Dashboard** to open the MLCommons dashboard in a new tab.

### Development Environment Setup

For a complete development environment with linting, formatting, and code quality tools:

```bash
# Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install development dependencies from pyproject.toml
pip install -e ".[dev]"

# Install pre-commit hooks
pre-commit install
```

**Available development commands:**

- `make format` - Auto-format code (Black, Ruff)
- `make lint` - Run linting checks
- `make type-check` - Run static type checking
- `make test` - Run tests with coverage
- `make ci-local` - Run all CI checks locally
- `make clean` - Clean temporary files

**Code Quality:**

- All code is checked with ruff, black, mypy
- Pre-commit hooks enforce code standards
- Tests must pass before merging
- Documentation required for public functions

See [Code Quality Documentation](docs/CODE_QUALITY.md) for detailed information.

### Container Deployment

1. **Build the container**:

   ```bash
   podman build -f Dockerfile.openshift -t performance-dashboard .
   ```

2. **Run locally** with an env file containing your S3 settings and credentials:
   ```bash
   podman run --env-file .env -p 8501:8501 performance-dashboard
   ```

### OpenShift Deployment

#### Prerequisites

- OpenShift CLI (`oc`) installed and configured
- Access to an OpenShift cluster with permissions to create projects
- Container registry access (quay.io or internal registry)
- S3 access for the deployment to read the RHAIIS, LLM-D, and CPU benchmark CSVs

#### Step-by-Step Deployment

1. **Create the namespace/project**:

   ```bash
   oc new-project rhaiis-dashboard --display-name="RHAIIS Performance Dashboard"
   ```

2. **Configure data access**. Set `S3_BUCKET`, `S3_KEY`, `S3_KEY_LLMD`,
   `S3_KEY_CPU`, and `S3_REGION` in the deployment and supply the S3
   credentials through an OpenShift Secret.

3. **Build and push the container image**:

   ```bash
   # Build the container image
   podman build -f Dockerfile.openshift \
     -t quay.io/your-username/rhaiis-dashboard:latest .

   # Push to your container registry
   podman push quay.io/your-username/rhaiis-dashboard:latest
   ```

4. **Update the image reference in deployment**:

   # Edit deploy/openshift-deployment.yaml to use your image

5. **Deploy all components**:

   ```bash
   # Deploy the application, service, and route
   oc apply -f deploy/openshift-deployment.yaml
   oc apply -f deploy/openshift-service.yaml
   oc apply -f deploy/openshift-route.yaml
   ```

6. **Access the dashboard**:
   ```bash
   # Get the dashboard URL
   echo "Dashboard URL: http://$(oc get route rhaiis-dashboard -n rhaiis-dashboard -o jsonpath='{.spec.host}')"
   ```

#### Updating the Dashboard

**Intlab staging** publishes automatically after CI passes on an upstream push
to `staging`, including merges. The `intlab-staging` GitHub environment must
allow the `staging` branch and contain `QUAY_USERNAME` and `QUAY_TOKEN` for the
Quay robot with write access to `haumesh/rhaiis-dashboard-staging`. The workflow
publishes the Git SHA tag and updates `:intlab` for the current branch tip.

After the first successful publish, set up the image trigger once:

```bash
oc apply -f deploy/openshift-imagestream-intlab-staging.yaml
oc -n perf-aidashboard import-image rhaiis-dashboard-staging:intlab
oc -n perf-aidashboard set triggers deployment/perf-aidashboard-staging \
  --from-image=rhaiis-dashboard-staging:intlab -c dashboard
```

Confirm the deployment's `dashboard` container has the imported image digest,
then check `oc -n perf-aidashboard rollout status deployment/perf-aidashboard-staging`.
Subsequent image updates are picked up on the cluster's scheduled import interval.

For other deployments, use the following update steps.

**Option 1: Update Data via S3 (Recommended for data-only changes)**

If S3 is configured, simply upload new CSV files to your S3 bucket:

The dashboard will automatically pick up the new data within 5 minutes (cache TTL).

**Option 2: Rebuild Container (Required for code changes)**

When you have code changes:

1. **Rebuild the image** with updated code:

   ```bash
   podman build -f Dockerfile.openshift \
     -t quay.io/your-username/rhaiis-dashboard:latest .
   podman push quay.io/your-username/rhaiis-dashboard:latest
   ```

2. **Restart the deployment** to use the new image:
   ```bash
   oc rollout restart deployment/rhaiis-dashboard -n rhaiis-dashboard
   ```

## Data Processing

### Processing New Benchmark Data from manual runs

1. **From manual JSON results**:

   ```bash
   python scripts/import_manual_run_jsons.py benchmark.json \
     --model "RedHatAI/Llama-3.3-70B-Instruct-FP8-dynamic" \
     --version "vLLM-0.10.1" \
     --tp 8 \
     --accelerator "H200" \
     --runtime-args "tensor-parallel-size: 8; max-model-len: 8192"
   ```

2. **Consolidate data**: Merge new results with existing CSV file

## Omni Data Management

The Omni dashboard reads `datasets/omni/consolidated_dashboard_omni.csv` locally, or the `S3_KEY_OMNI` object when `S3_BUCKET` is set. Header-only templates are included:

- `manual_runs/scripts/vllm-omni/templates/consolidated_dashboard_omni_template.csv`
- `manual_runs/scripts/vllm-omni/templates/consolidated_dashboard_omni_tts_template.csv`

Build the staged 77-column TTS CSV:

```bash
python manual_runs/scripts/vllm-omni/build_omni_tts_csv.py \
  --recipe-root ~/omni-perf-benchmark-recipe \
  --output datasets/omni/consolidated_dashboard_omni.csv
```

The older 165-column converter
(`manual_runs/scripts/vllm-omni/build_consolidated_omni_csv.py`) remains for the
legacy schema/template.

See `docs/omni-dashboard.md` for the schema, units, dashboard sections, and
configuration.

## MLPerf Data Management

### MLPerf CSV Files

The dashboard supports multiple MLPerf Inference versions:

- **v5.1**: Latest submission results (`mlperf-data/mlperf-5.1.csv`)
- **v5.0**: Previous version results (`mlperf-data/mlperf-5.0.csv`)

These files are version controlled and included in the repository.

### MLPerf Dataset Summaries

The "Dataset Representation" section uses lightweight CSV summaries of token length distributions:

**Available summaries** (in `mlperf-data/summaries/`):

- `deepseek-r1.csv` - DeepSeek-R1 evaluation dataset
- `llama3-1-8b-datacenter.csv` - Llama 3.1 8B CNN dataset
- `llama2-70b-99.csv` - Llama 2 70B Open Orca dataset

### Managing Original Datasets

Original dataset files are stored in `mlperf-data/original/` and are **NOT version controlled** due to their size.

**To download and add a new dataset:**

1. Download the dataset to `mlperf-data/original/`
2. Update `generate_dataset_summaries.py` with a new processor function
3. Run the script to generate the summary
4. Update `mlperf_datacenter.py` to map the model name to the summary file

See `mlperf-data/original/README.md` and `mlperf-data/summaries/README.md` for detailed instructions.

## LLM-D Data Management

### LLM-D CSV Format

The `llmd-dashboard.csv` file contains benchmark results for disaggregated LLM inference with the following key columns:

- **Configuration**: `accelerator`, `model`, `version`, `TP`, `replicas`, `prefill_pod_count`, `decode_pod_count`
- **Workload**: `prompt toks` (ISL), `output toks` (OSL), `intended concurrency`
- **Performance Metrics**: `output_tok/sec`, `total_tok/sec`, `ttft_median`, `ttft_p95`, `tpot_median`, `itl_median`, `request_latency_median`
- **Success Metrics**: `successful_requests`, `errored_requests`
- **Metadata**: `uuid`, `runtime_args`, `router_config`

### Compare with RHAIIS

The LLM-D dashboard includes a comparison feature that:

- Loads RHAIIS data from `consolidated_dashboard.csv`
- Filters to matching accelerators and models
- Compares LLM-D (1 replica only) vs RHAIIS performance
- Supports ISL/OSL profile matching for fair comparisons

### Testing

The project includes a comprehensive test suite with unit and integration tests.

**Run all tests:**

```bash
pytest tests/
```

**Run with coverage:**

```bash
pytest tests/ --cov=. --cov-report=html
```

**Quick test command:**

```bash
make test
```

**Test Categories:**

- **Data Processing Tests** - Core data manipulation functions
- **Import Script Tests** - JSON import and parsing
- **Integration Tests** - End-to-end workflows

See [tests/README.md](tests/README.md) for detailed test documentation.

## 🔧 Configuration

### Environment Variables

#### Streamlit Configuration

- `STREAMLIT_SERVER_HEADLESS=true`: Headless mode for production
- `STREAMLIT_SERVER_PORT=8501`: Server port
- `STREAMLIT_SERVER_ADDRESS=0.0.0.0`: Listen address

#### S3 Configuration (Optional)

The dashboard can load CSV data directly from an AWS S3 bucket instead of local files. This is useful for production deployments where data is updated externally.

| Variable                | Description                               | Default                           |
| ----------------------- | ----------------------------------------- | --------------------------------- |
| `S3_BUCKET`             | S3 bucket name (enables S3 mode when set) | _(none)_                          |
| `S3_KEY`                | Path to RHAIIS CSV in bucket              | `consolidated_dashboard.csv`      |
| `S3_KEY_LLMD`           | Path to LLM-D CSV in bucket               | `llmd-dashboard.csv`              |
| `S3_KEY_OMNI`           | Path to Omni CSV in bucket                | `consolidated_dashboard_omni.csv` |
| `S3_REGION`             | AWS region                                | `us-east-1`                       |
| `AWS_ACCESS_KEY_ID`     | AWS access key (for private buckets)      | _(none)_                          |
| `AWS_SECRET_ACCESS_KEY` | AWS secret key (for private buckets)      | _(none)_                          |

**Behavior:**

- If `S3_BUCKET` is set, data is loaded from S3 with a 5-minute cache
- If S3 fails, falls back to local CSV files
- If `S3_BUCKET` is not set, uses local files only

#### Local Testing with S3

```bash
# Set environment variables
export AWS_ACCESS_KEY_ID='your-key'
export AWS_SECRET_ACCESS_KEY='your-secret'
export S3_BUCKET='your-s3-bucket'
export S3_KEY='location of the consolidated-dashboard.csv file in the bucket'
export S3_KEY_LLMD='location of the llmd-dashboard.csv file in the bucket'
export S3_KEY_OMNI='location of the consolidated_dashboard_omni.csv file in the bucket'
export S3_REGION='us-east-1'

# Run the dashboard
streamlit run dashboard.py
```

#### PostgreSQL Configuration (Optional)

The dashboard can load all datasets (`rhaiis`, `llmd`, `cpu`, `omni`) directly from PostgreSQL instead of CSVs, with automatic fallback to S3 and then local CSV files.

| Variable                   | Description                                                                                              | Default  |
| -------------------------- | -------------------------------------------------------------------------------------------------------- | -------- |
| `DATA_BACKEND`             | Backend selector (`postgres`, `auto`, `s3`, `local`); `s3`/`local` disables Postgres                     | `auto`   |
| `POSTGRES_URL`             | Full PostgreSQL connection URI (alternative to discrete `POSTGRES_*` vars; `DATABASE_URL` also accepted) | _(none)_ |
| `POSTGRES_HOST`            | PostgreSQL hostname (e.g., `postgresql.perf-aidashboard.svc` in-cluster or `127.0.0.1` via port-forward) | _(none)_ |
| `POSTGRES_PORT`            | PostgreSQL port                                                                                          | `5432`   |
| `POSTGRES_DB`              | Database name (`perf_dashboard_staging` or `perf_dashboard_prod`)                                        | _(none)_ |
| `POSTGRES_USER`            | Database role (`perf_staging` or `perf_prod`)                                                            | _(none)_ |
| `POSTGRES_PASSWORD`        | Database password                                                                                        | _(none)_ |
| `POSTGRES_SSLMODE`         | Optional PostgreSQL SSL mode (e.g., `prefer`, `require`)                                                 | _(none)_ |
| `POSTGRES_CONNECT_TIMEOUT` | Connection timeout in seconds before falling back to S3/local                                            | `5`      |

**Behavior:**

- When `DATA_BACKEND=postgres` (or unset/`auto` with `POSTGRES_HOST` or `POSTGRES_URL` set), `data_store.py` checks lightweight table/ingestion metadata every 180 seconds and only reloads full tables when new data arrives.
- If PostgreSQL is unreachable or a dataset table is empty, the dashboard automatically falls back to S3 (when `S3_BUCKET` is set) and then to local CSV files.
- Set `DATA_BACKEND=s3` to force S3/local mode even when PostgreSQL credentials are present.

#### Local Testing with PostgreSQL

1. **Install the PostgreSQL driver** in your virtual environment (also included in `requirements.txt`):

   ```bash
   pip install 'psycopg[binary]==3.3.11'
   ```

2. **Terminal 1 — Port-forward PostgreSQL** from OpenShift (requires Red Hat VPN):

   ```bash
   oc -n perf-aidashboard port-forward svc/postgresql 15432:5432
   ```

3. **Terminal 2 — Launch Streamlit** against `perf_dashboard_staging` (or swap to `perf_dashboard_prod` / `perf_prod` / `PROD_DB_PASSWORD` for prod):

   ```bash
   export DATA_BACKEND=postgres
   export POSTGRES_HOST=127.0.0.1
   export POSTGRES_PORT=15432
   export POSTGRES_DB=perf_dashboard_staging
   export POSTGRES_USER=perf_staging
   export POSTGRES_PASSWORD='<your-db-password>'
   unset S3_BUCKET
   streamlit run dashboard.py
   ```

   If you have the local gitignored secret file `deploy/openshift-postgresql-secret.local.yaml`, you can load `POSTGRES_PASSWORD` directly instead of pasting it:

   ```bash
   F=deploy/openshift-postgresql-secret.local.yaml
   P=$(awk '/STAGING_DB_PASSWORD/{print $2}' $F)
   export POSTGRES_PASSWORD=${P//\"/}
   ```

   Open http://localhost:8501 and verify the terminal logs show `Loaded dataset '...' from PostgreSQL`.

### Data Requirements

- **CSV Format**: Must include columns for model, version, accelerator, TP, metrics
- **Run Labels**: Labels are derived in memory from existing version values; no producer-side `label` column is required. Known values such as `vLLM-0.24.0-pcon` are displayed as release `vLLM-0.24.0` with label `pcon`, while plain releases use the `default` label and the original composite value remains available as `legacy_version`.
- **Run IDs**: UUIDs are available under Advanced Filters for execution-level inspection; labels are the normal configuration-level distinction.
- **Runtime Args**: Semicolon-separated key-value pairs
- **Environment Variables**: Optional `env_vars` JSON column, shown with runtime arguments for RHAIIS configurations
- **Benchmark Profiles**: Support for different prompt/output token configurations

## Contributing

1. **Fork the repository**
2. **Create a feature branch**: `git checkout -b feature-name`
3. **Set up development environment**: `pip install -e ".[dev]"`
4. **Install pre-commit hooks**: `pre-commit install`
5. **Make changes and test locally**: `pytest tests/`
6. **Run code quality checks**: `make ci-local`
7. **Update documentation as needed**
8. **Submit a merge request**

**Development Workflow:**

```bash
# 1. Create feature branch
git checkout -b feature/my-feature

# 2. Make changes
# ... edit code ...

# 3. Run tests
pytest tests/

# 4. Format and lint
make format
make lint

# 5. Commit (pre-commit hooks will run)
git add .
git commit -m "Add feature"

# 6. Push and create a Pull request against main
git push origin feature/my-feature
```

---

**⚠️ CONFIDENTIAL**: This dashboard displays performance data for internal use only.
