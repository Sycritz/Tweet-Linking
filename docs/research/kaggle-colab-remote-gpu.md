# Headless Remote GPU Workflows: Kaggle CLI (Primary) & Google Colab CLI (Fallback)

> **Research Ticket:** [Sycritz/Tweet-Linking#4](https://github.com/Sycritz/Tweet-Linking/issues/4)  
> **Verified Against Primary Sources:** December 24, 2026 (`Kaggle/kaggle-cli` v2.2.6, `Kaggle/docker-python` main, `googlecolab/google-colab-cli` main, Kaggle Official Docs, Google Antigravity Docs)

---

## Executive Summary & Recommended Architecture

For CPU-only Antigravity Remote Agent sessions developing `Sycritz/Tweet-Linking`, the cleanest, lowest-cost, and most reliable headless GPU architecture is:

1. **Primary Free GPU Engine — Kaggle CLI (`kaggle>=2.2.6`)**:
   - **Auth:** Store a single personal access token `KAGGLE_API_TOKEN` (`KGAT_<32-hex>`) as an Antigravity **Project Environment Variable (`raw_secret`)** — **not** an `http_secret` Network Secret (the `kaggle` Python CLI validates the token locally before making any HTTP call and exits if absent).
   - **Hardware:** `NvidiaTeslaT4` (**GPU T4 ×2**, 2 × 16 GB VRAM, 4 CPU cores, 29 GB RAM, 12 h max runtime, 20 GB saved `/kaggle/working`, ~30 h/week free quota). Note that **`NvidiaTeslaP100` was retired on September 15, 2026** and silently maps to T4 ×2; T4 (`sm_75`) is also natively compatible with Kaggle's PyTorch/CUDA 12.8+ container, whereas P100 (`sm_60`) was broken by PyTorch 2.10+cu128.
   - **Workflow:** Package repo code + data + KB inputs into private versioned **Kaggle Datasets** (up to 200 GB, avoiding the **1 MB kernel source limit**), push a thin Python driver (`kernel_type: "script"`) with explicit `"enable_gpu": true` **and** `"machine_shape": "NvidiaTeslaT4"` plus `-t <seconds>` (mandatory because **Kaggle CLI has no `cancel` command**), stream live logs via `kaggle kernels logs <owner>/<slug> -f`, pull outputs with `kaggle kernels output <owner>/<slug>/<ver> --file-pattern ...`, and chain stages via `kernel_sources`.
   - **Bonus Quota:** If the user holds an active Colab Pro/Pro+ subscription, linking Colab in Kaggle (`File -> Link to Colab`) grants **+15 h/week (Pro)** or **+30 h/week (Pro+)** of extra Kaggle GPU hours **without consuming Colab compute units**.

2. **Secondary Fallback (~180 Compute Units) — Google Colab CLI (`google-colab-cli`)**:
   - **Auth:** Do **not** rely on default `--auth oauth2` on headless remote Linux VMs — as of October 21, 2026, `google-colab-cli` migrated OAuth2 token storage from `~/.config/colab-cli/token.json` to the OS native keyring (`keyring`), which is unavailable/locked in headless Linux containers and triggers re-login on every command. Instead, use **`--auth adc`** with a 4-scope user ADC JSON minted once via `gcloud auth application-default login` and stored in an Antigravity **Environment Variable (`raw_secret`, e.g. `COLAB_ADC_JSON`)**, materialized to `/tmp/colab-adc.json` (`chmod 600`) and pointed to by `GOOGLE_APPLICATION_CREDENTIALS`. (If persisting a Google refresh token is undesirable, `--auth oauth2` falls back to a copy-paste HTTPS code URL that works from a phone browser without localhost redirects, once per VM/command without a keyring.)
   - **Workflow:** Prefer ephemeral `colab --auth adc run --gpu L4 --timeout 0 script.py [args...]` (which calls `unassign()` in `try/finally` even on failure), always pass `--timeout 0` or `>=600` (default is **30 s idle**, which kills silent downloads/epochs), and guard compute units with `colab usage` + `colab sessions` + `colab stop -s <endpoint>`.

3. **Phone-Steered Remote Dev & Verification**:
   - Commit `.agents/environment.json` (tool install, zero secrets), `AGENTS.md` (CPU `--smoke` gate, quota/timeout guardrails), and `.agents/skills/gpu-dispatch/SKILL.md` (black-box dispatch/poll/collect scripts), paired with GitHub Actions CPU CI + `gh pr comment` verification summaries (metrics, p-values, error slices, artifact links) readable directly on Antigravity Mobile.

---

## 1. Kaggle CLI (`Kaggle/kaggle-cli`) — Primary Free GPU Engine

> Note: The official repository `Kaggle/kaggle-api` was renamed to [`Kaggle/kaggle-cli`](https://github.com/Kaggle/kaggle-cli); GitHub redirects the old URL automatically. Latest verified release: **`v2.2.6`** (published 2026-12-21).

### 1.1 Installation & Minimum Version Pin (`kaggle>=2.2.6`)

Requires Python 3.11+ ([`docs/README.md`](https://github.com/Kaggle/kaggle-cli/blob/main/docs/README.md)). On Ubuntu 24.04 (including Antigravity remote VMs, where PEP 668 protects system Python), install via `uv` or `pipx`, or inside a project virtualenv:

```bash
uv tool install "kaggle>=2.2.6"
# or inside a venv:
pip install "kaggle>=2.2.6"
```

**Why pinning `>=2.2.6` is mandatory** ([`CHANGELOG.md`](https://github.com/Kaggle/kaggle-cli/blob/main/CHANGELOG.md)):
- **`v2.2.6` (2026-12-21):** Fixes `ModuleNotFoundError: No module named 'six'` caused by `python-dateutil>=4.0.0`; caches `KGAT_` token username in `~/.kaggle/access_token_cache.json` (SHA-256 keyed, 24 h TTL) instead of introspecting on every command; fixes pinned-version `kaggle kernels output <owner>/<slug>/<ver>` erroneously skipping downloads when a newer local file existed.
- **`v2.2.5`:** Fixes `<owner>/<kernel>/<version>` across `pull`, `output`, `status`, `files`, and `logs` (previously `pull` returned HTTP 403 and the other four silently dropped the version — [issue #1200](https://github.com/Kaggle/kaggle-cli/issues/1200)); streams `kernels output` files to disk with `Content-Length` checks and connection-drop resume (previously buffered entire files in RAM); adds `--no-run` to `kernels push`; requires `certifi>=2026.10.19` ([GHSA-6q48-6c7w-9gw2](https://github.com/certifi/python-certifi/security/advisories/GHSA-6q48-6c7w-9gw2)).

### 1.2 Authentication Hierarchy & Persistent Auth in Antigravity Remote Sessions

Per [`src/kaggle/api/kaggle_api_extended.py::authenticate()`](https://github.com/Kaggle/kaggle-cli/blob/main/src/kaggle/api/kaggle_api_extended.py) (lines 1522–1710) and [`skills/references/auth.md`](https://github.com/Kaggle/kaggle-cli/blob/main/skills/references/auth.md), the CLI resolves credentials in strict priority order:

| Priority | Mechanism | Env Var / File Path | Token Format | Notes |
|---|---|---|---|---|
| **1 (Recommended)** | **Personal Access Token** | `KAGGLE_API_TOKEN` (env) or `~/.kaggle/access_token` (file) | `KGAT_<32-hex-chars>` (plain text, no JSON/quotes) | Generated at `https://www.kaggle.com/settings/api` ("Generate New Token"). Single secret; username resolved automatically via token introspection and hashed in `~/.kaggle/access_token_cache.json`. |
| **2 (Legacy)** | **Legacy API Key** | `KAGGLE_USERNAME` + `KAGGLE_KEY` (env) or `~/.kaggle/kaggle.json` (`{"username":"...","key":"..."}`) | 32-char hex string (no `KGAT_` prefix) | Generated under "Legacy API Credentials". Still supported, requires two values. |
| **3 (Interactive)** | **OAuth 2.0 + PKCE** | `kaggle auth login` (or `--no-launch-browser`) | Stored OAuth creds (`KGRT_` refresh + 3 h `KGAT_` access) | Requires browser/localhost callback; `kaggle auth print-access-token --expiration 6h` can mint short-lived `KGAT_` tokens. Not ideal for stateless remote VMs. |
| **4** | Anonymous | None | N/A | Only selected public read/download commands. |

**Strict format guardrails enforced in source code (`kaggle_api_extended.py:1566–1694`):**
- Placing a `KGAT_...` token into `KAGGLE_KEY` or `~/.kaggle/kaggle.json` is **explicitly rejected** with an error.
- Placing JSON, quotes, `KEY=VALUE`, a `KGRT_...` refresh token, or a bare 32-hex legacy key into `KAGGLE_API_TOKEN` / `~/.kaggle/access_token` is **explicitly rejected**.
- `KAGGLE_CONFIG_DIR` overrides `~/.kaggle` for config/cache storage.

#### Integration with Antigravity Remote Credentials (`raw_secret` vs. `http_secret`)

Per [Google Antigravity Remote Agents docs](https://antigravity.google/docs/remote-agents/), Antigravity supports two persistent credential types (configurable globally under `Settings > Environments`, per-project under `Project Settings > Environment`, or via `/credentials` in CLI):
- **Network secrets (`http_secret`):** Never exposed inside the remote VM; an outbound HTTP proxy injects them as headers/auth onto matching `allowed_hosts`.
- **Environment variables (`raw_secret`):** Injected directly into the VM's shell environment (`KEY=VALUE`) on every fresh remote conversation in the project.

> **Critical Finding — Use `raw_secret` (Environment Variable), NOT `http_secret` for `kaggle` CLI:**  
> `KaggleApi.authenticate()` checks `KAGGLE_API_TOKEN` (matching `^KGAT_[0-9a-fA-F]{32}$`) or `KAGGLE_USERNAME`+`KAGGLE_KEY` **inside the Python process** before issuing any network request, and immediately exits with code 1 if absent (`kaggle_api_extended.py:1535–1548`). Furthermore, token introspection validates the literal token string inside the SDK. An `http_secret` Network Secret cannot populate `KAGGLE_API_TOKEN` in the shell environment and will cause `kaggle` CLI and `kagglehub` to fail locally before traffic ever reaches the proxy.  
> **Recommendation:** Store **`KAGGLE_API_TOKEN`** as a **Project Environment Variable (`raw_secret`)** in Antigravity Project Settings (or via `<credential-card kind="raw_secret" env-var="KAGGLE_API_TOKEN" ...>`). Never hardcode it in `.agents/environment.json`, `env-setup.sh`, or git.

#### In-Notebook Secrets (e.g., `HF_TOKEN`)
Inside Kaggle kernels, retrieve secrets via `kaggle_secrets.UserSecretsClient().get_secret("HF_TOKEN")` ([`docs/kernels.md`](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md#using-secrets-in-kernels)). **Gotcha:** Kaggle Secrets have **no CLI support** — they must be added once in the Kaggle web UI (`Add-ons -> Secrets`) and attached to the notebook.

---

### 1.3 Valid Accelerators, P100 Retirement, and PyTorch/CUDA Compatibility

Per [`docs/kernels.md`](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md) and [`src/kaggle/api/kaggle_api_extended.py`](https://github.com/Kaggle/kaggle-cli/blob/main/src/kaggle/api/kaggle_api_extended.py) (lines 493–515):

| `machine_shape` / `--accelerator` ID | Hardware | Status / Availability (Dec 2026) |
|---|---|---|
| **`NvidiaTeslaT4`** | **GPU T4 ×2** (2 × 16 GB VRAM, Turing `sm_75`), 4 CPU cores, 29 GB RAM | **Default free GPU** (only generally available free GPU; requires phone-verified account) |
| `NvidiaTeslaP100` | *(Retired)* 1 × P100 (`sm_60`) | **Retired Sept 15, 2026.** CLI warns on stderr; server silently runs on `NvidiaTeslaT4` (T4 ×2) instead. |
| `TpuV5E8` | TPU v5e-8 | Default free TPU (~20 h/week, 9 h max session; requires identity verification) |
| `TpuV38`, `Tpu1VmV38` | *(Retired)* TPU v3-8 | Retired; silently maps to `TpuV5E8`. |
| `TpuV232`, `TpuV2256` | *(Retired)* TPU v2 | Retired; silently falls back to **CPU with no accelerator**. |
| `NvidiaL4`, `NvidiaL4X1`, `NvidiaTeslaA100`, `NvidiaH100`, `NvidiaRtxPro6000`, `TpuV6E8` | High-tier GPUs / TPUs | Restricted to specific competition participants (e.g. AIMO) or Kaggle admins; not available for general free runs. |

> **Note on `NvidiaTeslaT4Highmem`:** This is **not** a valid Kaggle `machine_shape`. Kaggle offers a single T4 ×2 shape (`NvidiaTeslaT4`, 29 GB RAM). High-RAM toggle (`--high-mem` / `shape=hm`) is a Google Colab feature, not Kaggle.

#### PyTorch & CUDA Compatibility on Kaggle GPU Image
- Inspecting [`Kaggle/docker-python/Dockerfile.tmpl`](https://github.com/Kaggle/docker-python/blob/main/Dockerfile.tmpl) and [`kaggle_requirements.txt`](https://github.com/Kaggle/docker-python/blob/main/kaggle_requirements.txt) shows Kaggle's current Python container is built directly on Google Colab's public GPU runtime (`us-docker.pkg.dev/colab-images/public/runtime:release-colab-external-images_20261027-...`, Python 3.13, `transformers>=5.0.0`, `datasets>=2.14.6`, `torchmetrics`).
- Per [`Kaggle/docker-python#1546`](https://github.com/Kaggle/docker-python/issues/1546), PyTorch `2.10.0+cu128` dropped Pascal (`sm_60`, Tesla P100) CUDA kernels — causing `AcceleratorError: CUDA error: no kernel image is available for execution on the device` on P100s — whereas **Tesla T4 (`sm_75`) is natively supported on `cu128`** with zero PyTorch downgrade needed. Because P100 is now retired and all GPU runs land on T4 ×2, PyTorch works out of the box.
- **T4 ×2 Multi-GPU Caveat:** `NvidiaTeslaT4` provides **two separate 16 GB cards** (`cuda:0` and `cuda:1`), not a unified 32 GB VRAM pool. Single-GPU scripts only use `cuda:0` (16 GB) while still consuming normal GPU quota; use `accelerate launch --num_processes=2`, `torchrun --nproc_per_node=2`, `nn.DataParallel`, or sharded KB encoding across `cuda:0`/`cuda:1` to utilize both cards.

#### Critical `kaggle kernels push` Bug/Quirk in Source Code
In [`src/kaggle/api/kaggle_api_extended.py`](https://github.com/Kaggle/kaggle-cli/blob/main/src/kaggle/api/kaggle_api_extended.py) (lines 7617–7664):
```python
machine_shape = acc if acc else self.get_or_default(meta_data, "machine_shape", None)
...
request.enable_gpu = self.get_bool(meta_data, "enable_gpu", False)
request.enable_tpu = enable_tpu
request.enable_internet = self.get_bool(meta_data, "enable_internet", True)
request.machine_shape = machine_shape
```
Two crucial traps verified directly in source:
1. **Passing `--accelerator NvidiaTeslaT4` alone does NOT set `enable_gpu=True`!** Unlike TPU (where `acc.lower().startswith("tpu")` auto-enables `enable_tpu`), `enable_gpu` is read strictly from `kernel-metadata.json`. **Always set BOTH `"enable_gpu": true` and `"machine_shape": "NvidiaTeslaT4"` in `kernel-metadata.json`** (and optionally pass `--accelerator NvidiaTeslaT4`). Also note that the CLI does **not** preserve UI-selected accelerator settings across pushes ([issue #821](https://github.com/Kaggle/kaggle-cli/issues/821)).
2. **`enable_internet` default discrepancy:** `docs/kernels_metadata.md` claims `enable_internet` defaults to `false`, whereas `kaggle_api_extended.py:7652` and `kernels_initialize` default it to `True`. Always set `"enable_internet": true` (when fetching Hugging Face models/pip packages) or `false` explicitly.

---

### 1.4 Headless GPU Batch Workflow (`kernel-metadata.json`, Datasets, Chaining)

#### Overcoming the 1 MB Kernel Source Limit
Kaggle enforces a strict **1 MB server-side limit** on kernel source payloads (`"The kernel source must be less than 1 megabyte in size."` — [Kaggle Discussions #565447](https://www.kaggle.com/discussions/general/565447), [#178487](https://www.kaggle.com/discussions/questions-and-answers/178487)). Never bundle data, embeddings, or large multi-file codebases into a `.ipynb`/`.py` kernel file. Instead:

1. **Package code, datasets, and KB inputs as private Kaggle Datasets** ([Kaggle Datasets Docs](https://www.kaggle.com/docs/datasets)):
   - **Limits:** **200 GB** max per dataset, **200 GB** max total private datasets per account, **max 50 top-level files** (archive subdirectories via `-r zip` or a tarball!).
   - Kaggle automatically unpacks uploaded `.zip` files so directory structures appear directly under `/kaggle/input/<dataset-slug>/`.
   - Use **two separate datasets** so code updates are fast (seconds) without re-uploading large static data/KB files:
     - `<user>/tweet-linking-code` (repo snapshot, ~1–5 MB, re-versioned per experiment commit)
     - `<user>/tweet-linking-data` (splits + KB dump, versioned only when data changes)

```bash
# Stage code dataset with dataset-metadata.json
mkdir -p /tmp/ds_code
git archive --format=zip -o /tmp/ds_code/repo.zip HEAD
cat > /tmp/ds_code/dataset-metadata.json <<'EOF'
{
  "title": "Tweet Linking Code Snapshot",
  "id": "sycritz/tweet-linking-code",
  "licenses": [{"name": "other"}]
}
EOF

# First time (private by default — omit --public):
kaggle datasets create -p /tmp/ds_code -r zip -t
# Subsequent updates (-d deletes old versions to stay under 200 GB private cap):
kaggle datasets version -p /tmp/ds_code -m "git $(git rev-parse --short HEAD)" -r zip -t -d
# Wait until ready before pushing kernel:
kaggle datasets status sycritz/tweet-linking-code
```

2. **Author a thin Python driver (`kernel_type: "script"`, < 10 KB) + `kernel-metadata.json`** ([`docs/kernels_metadata.md`](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels_metadata.md)):

```json
{
  "id": "sycritz/tweet-linking-train",
  "title": "Tweet Linking Train",
  "code_file": "driver.py",
  "language": "python",
  "kernel_type": "script",
  "is_private": true,
  "enable_gpu": true,
  "enable_tpu": false,
  "enable_internet": true,
  "machine_shape": "NvidiaTeslaT4",
  "dataset_sources": [
    "sycritz/tweet-linking-code",
    "sycritz/tweet-linking-data"
  ],
  "competition_sources": [],
  "kernel_sources": [
    "sycritz/tweet-linking-kb-index"
  ],
  "model_sources": []
}
```

- **Title/Slug Rule (`kaggle_api_extended.py:7572`):** `title` must be `>=5` chars and its slugified form (`lowercase-with-dashes`) should match the slug in `id`.
- **Chaining Outputs via `kernel_sources` ([Kaggle Notebooks Docs](https://www.kaggle.com/docs/notebooks)):** Everything written to `/kaggle/working/` (up to **20 GB**) is auto-saved with the kernel version. Listing `"sycritz/tweet-linking-kb-index"` in a downstream kernel's `kernel_sources` mounts that upstream kernel's latest `/kaggle/working/` output read-only at `/kaggle/input/tweet-linking-kb-index/`. This enables clean multi-stage pipelines (Stage 1: KB FAISS/dense indexing → Stage 2: bi-encoder training → Stage 3: cross-encoder/reranker eval) without downloading/re-uploading multi-GB checkpoints through the CPU VM!
- **Scratch Space:** Write intermediate caches (Hugging Face downloads, temp shards) to `/tmp` (session scratchpad, wiped on exit) so only final checkpoints, metrics JSON, predictions, and plots occupy the 20 GB `/kaggle/working/` output budget.

3. **Full Headless Dispatch, Monitor & Collect Loop:**

```bash
# 0. Check remaining weekly GPU quota (machine-readable JSON)
kaggle quota --format json

# 1. Pre-flight CPU smoke check (enable_gpu=false, timeout=600) — catches import/path/data bugs at 0 GPU cost
kaggle kernels push -p jobs/smoke -t 600

# 2. Push GPU run with an explicit server-side timeout cap (e.g., 3h = 10800s; hard max 43200s)
kaggle kernels push -p jobs/train --accelerator NvidiaTeslaT4 -t 10800
# Capture the pushed version number printed by CLI (e.g. "Kernel version 4 successfully pushed")

# 3. Poll status (returns QUEUED / RUNNING / COMPLETE / ERROR / CANCEL_ACKNOWLEDGED)
kaggle kernels status sycritz/tweet-linking-train/4

# 4. Stream live stdout/stderr over SSE while running (auto-reconnects & deduplicates!)
kaggle kernels logs sycritz/tweet-linking-train/4 --follow

# 5. Inspect output files before downloading large checkpoints
kaggle kernels files sycritz/tweet-linking-train/4 -v --page-size 50

# 6. Pull only small verification artifacts first (metrics, predictions, plots, log)
kaggle kernels output sycritz/tweet-linking-train/4 -p artifacts/run-4 \
  --file-pattern '(\.json|\.csv|\.md|\.png|\.log)$' --force
```

---

### 1.5 Kaggle Quotas, Specs & Critical Operational Gotchas

| Resource | Verified Limit | Primary Source |
|---|---|---|
| **Weekly GPU Quota** | **~30 hours/week** (resets weekly; check exact `refreshAt` UTC offset via `kaggle quota`) | [Efficient GPU Usage](https://www.kaggle.com/docs/efficient-gpu-usage), [`skills/references/quota.md`](https://github.com/Kaggle/kaggle-cli/blob/main/skills/references/quota.md) |
| **Colab Pro/Pro+ Linked Bonus** | **+15 h/week** (Pro) or **+30 h/week** (Pro+) extra Kaggle GPU hours without consuming Colab CUs (`File -> Link to Colab`, experimental) | [Kaggle Notebooks Docs](https://www.kaggle.com/docs/notebooks) |
| **Max Session Runtime** | **12 hours** (CPU & GPU), **9 hours** (TPU) | [Kaggle Notebooks Docs](https://www.kaggle.com/docs/notebooks) |
| **GPU Hardware (`NvidiaTeslaT4`)** | **2 × NVIDIA Tesla T4** (16 GB VRAM each), **4 CPU cores**, **29 GB RAM** | [Kaggle Notebooks Docs](https://www.kaggle.com/docs/notebooks) |
| **CPU Hardware** | **4 CPU cores**, **30 GB RAM** | [Kaggle Notebooks Docs](https://www.kaggle.com/docs/notebooks) |
| **Saved Output Disk (`/kaggle/working`)** | **20 GB** auto-saved per version; additional `/tmp` scratch wiped at session end | [Kaggle Notebooks Docs](https://www.kaggle.com/docs/notebooks) |
| **Kernel Source Limit** | **< 1 MB** per pushed `.py` / `.ipynb` | [Kaggle Discussions #565447](https://www.kaggle.com/discussions/general/565447) |
| **Dataset Limits** | **200 GB** per dataset, **200 GB** total private datasets, **50 top-level files** | [Kaggle Datasets Docs](https://www.kaggle.com/docs/datasets) |

#### Operational Gotchas & Mitigations
1. **No CLI Cancel Command ([`Kaggle/kaggle-cli#1169`](https://github.com/Kaggle/kaggle-cli/issues/1169)):** Verified in `src/kaggle/cli.py` (v2.2.6) — there is **no `kaggle kernels cancel` subcommand** (the underlying session ID is not exposed by `kernels push` or `kernels status`). A hung or misconfigured GPU run can only be cancelled from the Kaggle web UI (`Active Events`) or destructively via `kaggle kernels delete` (which wipes all versions and outputs). **Mitigation:** Always pass `-t <seconds>` (e.g., `-t 3600` for short runs, `-t 14400` for long training), always pass a CPU `--smoke` gate first, and write a heartbeat/time-budget self-stop inside the training loop (`max_wall_minutes`) that checkpoints and exits cleanly before `-t`.
2. **Concurrent Duplicate Pushes Burn Double Quota:** Pushing a new version of the same kernel while the previous version is still `RUNNING` does **not** cancel the old run — both run concurrently and both bill your 30 h/week quota ([Efficient GPU Usage](https://www.kaggle.com/docs/efficient-gpu-usage)). Always gate pushes on checking `kaggle kernels status <owner>/<slug>` is not `QUEUED`/`RUNNING`.
3. **Interactive vs. Batch Billing:** Interactive editor sessions keep billing GPU quota for 20–60 minutes of idle time if you close the tab without powering off ([Kaggle Notebooks](https://www.kaggle.com/docs/notebooks), [Efficient GPU Usage](https://www.kaggle.com/docs/efficient-gpu-usage)). Headless CLI `kaggle kernels push` runs strictly as batch commits and stops billing immediately on script exit — Kaggle officially recommends the CLI to avoid interactive idle waste.
4. **Dynamic Rate Limits (HTTP 429) & Stuck Queues:** Avoid tight polling loops on `kaggle kernels status` ([Kaggle Public API](https://www.kaggle.com/docs/api)). Use `kaggle kernels logs <owner>/<slug> -f` (push-based SSE streaming, `kaggle_api_extended.py:8116`) or poll status with >= 60 s intervals and exponential backoff on HTTP 429.
5. **Phone Verification Prerequisite:** GPU access and internet access in Kaggle notebooks require a phone-verified Kaggle account.

---

## 2. Google Colab CLI (`googlecolab/google-colab-cli`) — Secondary Fallback (~180 Compute Units)

> Primary source: [`googlecolab/google-colab-cli`](https://github.com/googlecolab/google-colab-cli) (actively developed; inspected `main` as of 2026-12-23). Supports **Linux and macOS only** (Python `>=3.12`).

### 2.1 Installation

```bash
# Recommended:
uv tool install google-colab-cli
# Or via pip:
pip install google-colab-cli
```

Note: The repository also ships an official Antigravity plugin (`.antigravity-plugin/plugin.json` + `skills/colab-operator/SKILL.md`), installable locally via `agy plugin install https://github.com/googlecolab/google-colab-cli`.

### 2.2 Authentication Architecture & Persistence Realities on Headless Remote VMs

Inspected directly in [`src/colab_cli/auth.py`](https://github.com/googlecolab/google-colab-cli/blob/main/src/colab_cli/auth.py) and [`docs/01_session_management.md`](https://github.com/googlecolab/google-colab-cli/blob/main/docs/01_session_management.md):

`colab` exposes a global flag `--auth {oauth2,adc}` (placed **before** the subcommand; default is `oauth2`):

#### Strategy A — `--auth oauth2` (Default, **Not Persistent in Headless Linux Containers**)
- **What changed on 2026-10-21:** `google-colab-cli` **stopped writing plaintext `~/.config/colab-cli/token.json`** and migrated OAuth2 token persistence to the OS native keyring via `keyring` (`service_name="google-colab-cli"`, `username="oauth_token"`).
- **What happens on a headless Antigravity Linux VM:** There is no unlocked GNOME Keyring (`SecretService`) or KWallet daemon. `_get_token_from_keyring()` / `_save_token_to_keyring()` fails (`NoKeyringError` or 30 s lock timeout via `_check_linux_keyring_locked`), prints a warning to stderr (`"Could not save the OAuth token to the OS keyring... You will be asked to sign in again on the next command. Unlock or configure your keyring, or use --auth=adc."`), and launches `_run_remote_flow()`.
- **How `_run_remote_flow()` works (`auth.py:247–291`):** Deliberately avoids localhost redirects and blocked OOB; instead prints an HTTPS Google consent URL using Google Cloud SDK's public OAuth client (`REMOTE_REDIRECT_URI = "https://sdk.cloud.google.com/applicationdefaultauthcode.html"`, `token_usage="remote"`) and prompts `Enter the authorization code:` on stdin. This **does** work from a phone browser without a local browser on the VM, **but** without a working keyring it cannot persist across separate `colab` CLI invocations!
- *(Note on legacy migration path, `auth.py:333–367`:)* If `~/.config/colab-cli/token.json` exists on disk, `_get_google_auth_credentials()` still reads it and only deletes it if `_save_token_to_keyring()` *succeeds*. However, relying on this undocumented fallback prints keyring warnings on every command and risks breakage when legacy migration is removed. **Prefer `--auth adc` instead.**

#### Strategy B — `--auth adc` with `GOOGLE_APPLICATION_CREDENTIALS` (**Recommended for Persistent Headless Auth**)
Verified directly in [`src/colab_cli/auth.py::_get_adc_credentials()`](https://github.com/googlecolab/google-colab-cli/blob/main/src/colab_cli/auth.py) (lines 388–474) and [`skills/colab-operator/SKILL.md`](https://github.com/googlecolab/google-colab-cli/blob/main/skills/colab-operator/SKILL.md):
- `--auth adc` calls `google.auth.default(scopes=PUBLIC_SCOPES)`, which honors **`GOOGLE_APPLICATION_CREDENTIALS`** pointing to a JSON file on disk — **completely bypassing the OS keyring and browser**.
- Colab's session backend requires **4 exact scopes** (omitting `colaboratory` or `userinfo.email` causes HTTP 401; omitting `cloud-platform` is rejected by `gcloud`):

```bash
# Run ONCE on any machine (or once in a terminal with --no-launch-browser + phone copy-paste):
gcloud auth application-default login --no-launch-browser \
  --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory
```

- This writes `~/.config/gcloud/application_default_credentials.json` (an `authorized_user` JSON containing `client_id`, `client_secret`, `refresh_token`, `type: "authorized_user"`).
- **Persisting across fresh Antigravity remote VMs:**
  1. Store the JSON string (or base64-encoded JSON) as an Antigravity **Project Environment Variable (`raw_secret`, e.g., `COLAB_ADC_JSON`)** — only if you are comfortable storing a scoped personal Google OAuth refresh token in Antigravity's project environment store.
  2. At command time (or via a thin wrapper script), materialize it with `0600` permissions and invoke `colab --auth adc`:
     ```bash
     printf '%s' "$COLAB_ADC_JSON" > /tmp/colab-adc.json && chmod 600 /tmp/colab-adc.json
     GOOGLE_APPLICATION_CREDENTIALS=/tmp/colab-adc.json colab --auth adc usage
     ```
  3. **Security & longevity trade-off:** Because `gcloud` uses Google's verified Cloud SDK OAuth client (`764086051850-...`), personal Google account refresh tokens do not suffer the 7-day testing-app expiry and remain valid until revoked or unused for 6 months. However, `cloud-platform` is a broad GCP scope — if you prefer **not** to persist that refresh token as a project env var, treat Colab as a rare manual-trigger fallback and run `gcloud auth application-default login --no-launch-browser --scopes=...` once inside the specific remote session (pasting the code from your phone browser; persists for that VM's lifetime at `~/.config/gcloud/application_default_credentials.json`).
- **Verification & Disambiguation:**
  - Verify auth with read-only `colab --auth adc sessions` or hidden diagnostic `colab --auth adc whoami` (prints email, scopes, expiry — `docs/04_automation_and_utility.md`).
  - **Never confuse `colab auth` with CLI auth:** `colab auth -s <name>` injects *VM-side* GCP credentials into a running Colab kernel interactively (hangs headless agents); it does not authenticate the CLI.

---

### 2.3 Headless Execution Commands & Compute-Unit Guardrails

Supported accelerators (validated before allocation in `resolve_runtime_options()` — unknown values exit with error instead of silently allocating A100, fixed 2026-11-04):
- `--gpu`: `T4`, `L4`, `G4`, `A100`, `H100`
- `--tpu`: `v5e1`, `v6e1`
- `--high-mem`: Supported only for `CPU`, `T4`, `A100` (`HIGH_MEM_MACHINES` allowlist in `src/colab_cli/client.py:97`; ignored with notice on `L4`, `G4`, `H100`, `v5e1`, `v6e1`).

#### Mode 1: Ephemeral One-Shot Jobs (`colab run`) — **Safest for Compute Units**
[`src/colab_cli/commands/run.py`](https://github.com/googlecolab/google-colab-cli/blob/main/src/colab_cli/commands/run.py) & [`docs/05_run_command.md`](https://github.com/googlecolab/google-colab-cli/blob/main/docs/05_run_command.md):
- Combines `new` + `exec` + `stop` in one command.
- Validates local script path **before** allocating a VM (typos cost 0 CUs).
- Executes with native `sys.argv` and `__name__ == "__main__"`, propagates CPython `sys.exit(N)` exit codes, sends `[colab]` diagnostics to `stderr` and script output to `stdout`.
- **Automatic teardown in `try/finally`:** Always calls `runtime.stop(shutdown_kernel=True)` and `client.unassign(endpoint)` unless `--keep` is passed, even if the script raises an exception. If `unassign` itself fails, it preserves the local session record and prints `colab stop -s <name>` to stderr.

```bash
# Check compute-unit balance & active burn rate FIRST:
colab --auth adc usage

# Run a self-contained script on L4 GPU (note --timeout 0!) and auto-release VM:
COLAB_CLI_REQUEST_TIMEOUT=300 colab --auth adc run \
  --gpu L4 --timeout 0 \
  scripts/colab_driver.py --config configs/reranker.yaml > run.log

# Verify zero active assignments afterward:
colab --auth adc sessions
```

*(Note: Because `colab run` tears down the VM immediately on exit, have the script push artifacts out before exiting — e.g. to a private GitHub Release/branch or Kaggle Dataset — OR use `--keep` + `colab download` + explicit `colab stop` inside a shell `trap`.)*

#### Mode 2: Multi-Step Session (`new` → `upload`/`install`/`exec` → `download` → `stop`)
Use when you need to `colab upload` local files and `colab download` checkpoints/metrics before teardown. **Always wrap in a `trap` so failures cannot leak an idle GPU VM:**

```bash
SESSION="tl-$(date +%s)"
CFG="/tmp/colab-${SESSION}.json"   # Isolate state for parallel agent safety
cleanup() {
  colab --auth adc --config "$CFG" stop -s "$SESSION" || \
    colab --auth adc --config "$CFG" stop --all || true
}
trap cleanup EXIT

colab --auth adc --config "$CFG" new -s "$SESSION" --gpu L4
colab --auth adc --config "$CFG" upload -s "$SESSION" dist/bundle.tar.gz /content/bundle.tar.gz
colab --auth adc --config "$CFG" install -s "$SESSION" -r requirements.txt
colab --auth adc --config "$CFG" exec -s "$SESSION" -f scripts/train.py --timeout 0
colab --auth adc --config "$CFG" download -s "$SESSION" /content/outputs/metrics.json ./results/metrics.json
```

#### Critical Colab CLI Gotchas & Compute-Unit Guardrails
1. **`--timeout` Defaults to 30.0 Seconds Idle (`docs/02_execution_and_interactive.md`, `docs/05_run_command.md`):** Since 2026-10-24, `--timeout` on `colab exec` and `colab run` is an **idle-output timeout** (default `30.0` s). Any silent Hugging Face model download, tokenization step, or training epoch that prints nothing for 30 s will **fail the run and tear down the VM**! Always pass `--timeout 0` (no idle limit) or `--timeout 1800` **and** print flushed progress (`print(..., flush=True)`).
2. **Compute-Unit Burn & Expiration ([Colab Paid Services](https://colab.research.google.com/signup), `colab_cli/consumption.py`):**
   - Check live balance, hourly burn rate, and active VM count via `colab --auth adc usage` (`GET /tun/m/ccu-info`).
   - Approximate rates (dynamic per Colab FAQ): T4 ~1.1–1.2 CU/hr, L4 ~1.7 CU/hr, A100 ~5–13 CU/hr (High-RAM). With ~180 CUs, prefer **L4** (24 GB VRAM, modern Ada architecture, ~100 h budget) or **T4** (~150 h) over A100 unless 40–80 GB VRAM is strictly required. Note: Paid compute units **expire after 90 days** (`colab.research.google.com/signup`).
   - Installing packages and idle VMs burn compute units. Always `colab stop -s <name>` immediately after `colab download`, and audit with `colab sessions` — any orphaned backend VM (`[?]`) can now be terminated directly by its server endpoint ID via `colab stop -s <endpoint>` (added 2026-12-02, `docs/01_session_management.md`).
3. **Allocation Retries & Timeouts (`docs/01_session_management.md`):** Set `COLAB_CLI_REQUEST_TIMEOUT=300` (default 120 s) and `COLAB_CLI_ASSIGN_RETRIES=3` / `COLAB_CLI_RETRY_BACKOFF=10` to recover cleanly from transient HTTP `502/503/504` and `ReadTimeout` allocation hiccups. First-time accounts must have accepted Colab Terms of Service once at `https://colab.research.google.com/`.
4. **Never Run Interactive TTY Commands from Agents (`skills/colab-operator/SKILL.md`):** Do not call `colab repl` (without piped stdin), bare `colab ssh` (without `-- CMD`), `colab auth`, or `colab drivemount` — they expect a human TTY and will hang. For one-shot shell commands, use `colab ssh -s <name> -- CMD </dev/null` or `echo '!nvidia-smi' | colab exec -s <name>`.
5. **Parallel Run Isolation:** Local state defaults to `~/.config/colab-cli/sessions.json` (mode `0600`, cross-process locked via `filelock`). Pass `--config /tmp/<unique>.json` when running concurrent agent tasks.

---

## 3. Phone-Steered Remote Dev & Verification Mechanics

Verified against [Google Antigravity Remote Agents](https://antigravity.google/docs/remote-agents/) and [Agent Skills](https://antigravity.google/docs/skills/) docs:

### 3.1 Zero-Friction Fresh VM Bootstrapping
Every new Antigravity Remote Agent conversation starts on a fresh Ubuntu 24.04 cloud VM. Combine four repo-tracked primitives so phone-initiated sessions need zero manual setup:

1. **`.agents/environment.json`** (repo-tracked, auto-executed before any user prompt on fresh remote VMs):
   ```json
   {
     "install": "uv tool install 'kaggle>=2.2.6' && uv tool install google-colab-cli && pip install -r requirements.txt"
   }
   ```
   *(Never place secrets here; store `KAGGLE_API_TOKEN` — and optionally `COLAB_ADC_JSON` — once in Antigravity `Project Settings > Environment` as Environment Variables.)*
2. **`AGENTS.md`** (auto-loaded into every remote session): Encode non-negotiable compute guardrails:
   - Never dispatch a GPU job until local CPU `pytest` + `--smoke` dry run passes.
   - Always check `kaggle quota --format json` before `kaggle kernels push`, verify no active run on the same slug, and always pass `-t <timeout>`.
   - Default to Kaggle `NvidiaTeslaT4`; only escalate to Colab (`--auth adc`) when Kaggle quota is exhausted or a model requires >16 GB single-GPU VRAM (e.g. L4 24 GB / A100 40 GB), and always verify `colab sessions` reports 0 active assignments before finishing.
3. **`.agents/skills/gpu-dispatch/SKILL.md`** (auto-discovered in remote sessions; keep body `<500` lines and `description` concise to respect Antigravity's 20,000-token shared customization budget):
   - Offload repeatable shell/Python orchestration to black-box scripts under `.agents/skills/gpu-dispatch/scripts/` (e.g. `push_kaggle.py`, `poll_and_collect.py`, `run_colab_fallback.sh`) so agents execute tested helpers with `--help` rather than regenerating ad-hoc CLI flags.
4. **Antigravity Mobile Steering:** Antigravity Mobile (Android/iOS) sends push notifications (`Needs you` / `Finished runs`), displays inline HTML artifacts & visual screenshots, and provides a native unified diff reviewer (`Review Changes`), allowing the user to approve a GPU dispatch, review results, and merge PRs entirely from a phone.

### 3.2 GitHub Actions + `gh` CLI Verification Loop
Since the `github` plugin (`gh` CLI + scoped `git`) is pre-authenticated in remote sessions:
- **CPU CI (`.github/workflows/ci.yml`):** Automatically runs `pytest`, linting, schema checks, and a fast CPU `--smoke` end-to-end pipeline check on every PR — guaranteeing no broken code reaches Kaggle GPU quota.
- **Structured PR Verification Comments via `gh pr comment`:** After `kaggle kernels output` (or `colab download`) pulls `metrics.json`, `bootstrap_tests.json`, and diagnostic plots back into the session, the agent posts a single mobile-scannable PR comment via `gh pr comment <PR> --body-file report.md` containing:
  - Run provenance (Kaggle kernel handle + version / Colab GPU type, git SHA, wall time, quota/CU delta).
  - Metric comparison table vs. baseline (P@1, MRR, macro-F1, recall@k) with paired bootstrap / McNemar p-values.
  - Error-slice summary and links to uploaded GitHub Actions artifacts or committed diagnostic figures (`results/`).
- **Optional CI-Triggered Kaggle Dispatch (`workflow_dispatch`):** If unattended overnight runs are desired outside an active Antigravity session, a GitHub Actions workflow using a GitHub Actions repository secret `KAGGLE_API_TOKEN` can run `kaggle datasets version` + `kaggle kernels push` + `actions/upload-artifact`, triggered directly from the phone via `gh workflow run` or the GitHub mobile app.

---

## 4. Decision Matrix: Kaggle CLI vs. Colab CLI

| Dimension | Kaggle CLI (`kaggle>=2.2.6`) — **Primary** | Colab CLI (`google-colab-cli`) — **Fallback** |
|---|---|---|
| **Cost / Quota** | Free ~30 h/wk (+15/+30 h/wk if linked to Colab Pro/Pro+) | ~180 CUs pool (L4 ~1.7 CU/hr, T4 ~1.2 CU/hr, A100 ~5–13 CU/hr; CUs expire in 90 days) |
| **GPU Options** | `NvidiaTeslaT4` (T4 ×2, 2×16 GB VRAM) | `T4` (16 GB), `L4` (24 GB), `G4`, `A100` (40/80 GB), `H100` |
| **Execution Model** | Asynchronous fire-and-forget batch (`push` → `status`/`logs -f` → `output`) | Synchronous rented live VM (`run` or `new`/`exec`/`stop`) |
| **Headless Persistent Auth** | **Trivial:** single `KAGGLE_API_TOKEN` (`raw_secret` env var) | **Requires `--auth adc`:** `GOOGLE_APPLICATION_CREDENTIALS` from 4-scope user ADC JSON (`raw_secret` env var); default `oauth2` breaks on headless Linux without keyring |
| **Input / Artifact Chaining** | Native via private Datasets (200 GB) + `kernel_sources` (20 GB `/kaggle/working`) | Manual `colab upload` / `colab download` (Contents API) or external push |
| **Runaway-Cost Safety** | **No CLI cancel** — enforce `-t <seconds>` + CPU `--smoke` gate | `colab run` auto-unassigns in `try/finally`; `colab stop -s <endpoint>` kills orphans; must set `--timeout 0` |
| **Best Use for `Tweet-Linking`** | All routine bi-encoder/cross-encoder training, KB FAISS indexing, hyperparameter sweeps, multi-seed runs | Escalation when weekly Kaggle quota hits 0 or when a model needs >16 GB single-GPU VRAM (L4 24 GB / A100) |

---

## 5. Primary Sources

1. **Kaggle CLI Source & Releases (`Kaggle/kaggle-cli` v2.2.6, Dec 21, 2026):**
   - `src/kaggle/api/kaggle_api_extended.py` (`authenticate`, `_RETIRED_ACCELERATORS`, `kernels_push`, `kernels_status`, `kernels_logs_stream`, `kernels_output`): https://github.com/Kaggle/kaggle-cli/blob/main/src/kaggle/api/kaggle_api_extended.py
   - `src/kaggle/cli.py` (CLI parser confirming available `kernels` subcommands): https://github.com/Kaggle/kaggle-cli/blob/main/src/kaggle/cli.py
   - `docs/README.md`, `docs/kernels.md`, `docs/kernels_metadata.md`, `docs/datasets.md`, `docs/datasets_metadata.md`: https://github.com/Kaggle/kaggle-cli/tree/main/docs
   - `skills/references/auth.md`, `skills/references/kernels.md`, `skills/references/quota.md`: https://github.com/Kaggle/kaggle-cli/tree/main/skills/references
   - `CHANGELOG.md` (v2.2.5 & v2.2.6 fixes): https://github.com/Kaggle/kaggle-cli/blob/main/CHANGELOG.md
   - Issues [#821](https://github.com/Kaggle/kaggle-cli/issues/821) (`machine_shape` persistence), [#1169](https://github.com/Kaggle/kaggle-cli/issues/1169) (missing `kernels cancel`), [#1200](https://github.com/Kaggle/kaggle-cli/issues/1200) (versioned kernel handles).
2. **Kaggle Platform & Container Documentation:**
   - Notebooks Technical Specifications & Colab Pro Link Promotion: https://www.kaggle.com/docs/notebooks
   - Efficient GPU Usage Tips: https://www.kaggle.com/docs/efficient-gpu-usage
   - Public API & Rate Limits: https://www.kaggle.com/docs/api
   - Datasets Technical Specifications: https://www.kaggle.com/docs/datasets
   - Kaggle Python Docker Runtime (`Kaggle/docker-python`): https://github.com/Kaggle/docker-python/blob/main/Dockerfile.tmpl & [Issue #1546](https://github.com/Kaggle/docker-python/issues/1546) (PyTorch 2.10+cu128 P100 `sm_60` incompatibility vs. T4 `sm_75`).
   - 1 MB Kernel Source Limit: https://www.kaggle.com/discussions/general/565447
3. **Google Colab CLI Source & Documentation (`googlecolab/google-colab-cli`, main as of Dec 23, 2026):**
   - `README.md`, `pyproject.toml`, `.antigravity-plugin/plugin.json`: https://github.com/googlecolab/google-colab-cli
   - `src/colab_cli/auth.py` (keyring migration, `_run_remote_flow`, `_get_adc_credentials`): https://github.com/googlecolab/google-colab-cli/blob/main/src/colab_cli/auth.py
   - `src/colab_cli/commands/run.py`, `src/colab_cli/commands/usage.py`, `src/colab_cli/consumption.py`, `src/colab_cli/client.py`: https://github.com/googlecolab/google-colab-cli/tree/main/src/colab_cli
   - `docs/01_session_management.md`, `docs/02_execution_and_interactive.md`, `docs/03_file_management.md`, `docs/04_automation_and_utility.md`, `docs/05_run_command.md`: https://github.com/googlecolab/google-colab-cli/tree/main/docs
   - `skills/colab-operator/SKILL.md`: https://github.com/googlecolab/google-colab-cli/blob/main/skills/colab-operator/SKILL.md
   - Colab Paid Services Pricing & 90-day CU Expiry: https://colab.research.google.com/signup
4. **Google Antigravity Documentation:**
   - Remote Agents (Projects, `.agents/environment.json`, Network secrets vs. Environment variables, Mobile): https://antigravity.google/docs/remote-agents/
   - Agent Skills (`.agents/skills/`, 20,000-token customization budget, progressive disclosure): https://antigravity.google/docs/skills/
