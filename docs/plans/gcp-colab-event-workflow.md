# Event-Driven Google Drive → GCP → Google Colab T4 Pipeline (Reference Architecture)

**Status:** Reference Design (serverless ingestion & Colab launcher blueprint; not yet deployed in this repository)  
**Architecture Diagrams:**
- Embedded PNG: [gcp_colab_event_workflow.drawio.png](../architecture/gcp_colab_event_workflow.drawio.png)
- Embedded SVG: [gcp_colab_event_workflow.svg](../architecture/gcp_colab_event_workflow.svg)
- Editable Source: [gcp_colab_event_workflow.drawio](../architecture/gcp_colab_event_workflow.drawio)

---

## 1. Feature Design & Requirements

### Goal
Build a **zero-click, event-driven pipeline** for automated match batch processing:
1. Upload raw badminton match videos (`.MP4` / `.MOV`) anywhere inside a watched Google Drive source folder (root or nested subfolders).
2. GCP serverless triggers detect new raw videos, deduplicate them, and launch an ephemeral **NVIDIA T4** VM on consumer Google Colab using your Colab Compute Units via `google-colab-cli`.
3. The T4 worker automatically runs `calibrate-auto` (16:9 landscape & 9:16 portrait), player/pose/shuttle tracking, annotated video rendering, and player-thumbnail KDE heatmaps (omitting player names unless explicitly configured).
4. Results are uploaded into a **separate private, date-organized folder** in Google Drive, and the T4 VM shuts down automatically.

### Folder Architecture & Security Boundary

| Role | Location / Identifier | Permissions & Policy | Contents |
|---|---|---|---|
| **Source Input Folder** | `<SOURCE_DRIVE_FOLDER_ID>` (`https://drive.google.com/drive/folders/<SOURCE_DRIVE_FOLDER_ID>`) | **Strictly Read-Only**. Untrusted boundary — **never** write secrets, caches, logs, tokens, or outputs here. | Raw `.MP4`/`.MOV` match videos in root or nested subfolders. |
| **Private Output** | `Goodminton Outputs/<YYYY-MM-DD>/<match_stem>/` *(in personal My Drive)* | **Private** (uploaded via User OAuth `goodminton-drive-oauth`). | `<stem>_annotated.mp4`, `<stem>_heatmap.png`, `match_analysis.json`, `calibration.json`, `<stem>_calibration_debug.jpg`. |
| **Private GCP Assets** | `gs://<YOUR_GCS_BUCKET>/` | Private IAM-restricted GCS bucket in `<YOUR_GCP_PROJECT_ID>`. | Model weights cache (`yolo11m.pt`, `yolo11s-pose.pt`, `tracknet3_fp32.onnx`), execution logs. |

> **Date Folder Naming (`<YYYY-MM-DD>`):** Extract match date in priority order: (1) parent subfolder date if present (e.g., `2026-12-05`), (2) filename timestamp (e.g., `DJI_20261205082046_0065_D.MP4` → `2026-12-05`), or (3) Drive file `createdTime` / processing date.

### End-to-End 7-Step Data Flow
1. **Upload:** User drops raw `.MP4` / `.MOV` match videos into `<SOURCE_DRIVE_FOLDER_ID>` or any subfolder inside it.
2. **Detect:** Google Drive API `changes.watch` push webhook + a **5-minute Cloud Scheduler recursive sweep** (plus daily `/renew-watch` channel renewal) invoke **Cloud Run `drive-watcher`**.
3. **Filter & Queue:** `drive-watcher` walks the folder ancestor chain to verify `<SOURCE_DRIVE_FOLDER_ID>` is an ancestor, applies the 4-layer loop guard, atomically creates `jobs/{fileId}_{md5Checksum}` in Firestore, and publishes `{fileId, fileName, md5Checksum, dateFolder}` to **Cloud Pub/Sub** (`goodminton-video-jobs`).
4. **Launch:** Pub/Sub triggers a CPU-only **Cloud Run Job (`colab-launcher`)** (`1 vCPU`, `512 MiB`, Service Account `goodminton-runner@<YOUR_GCP_PROJECT_ID>.iam.gserviceaccount.com`) mounting Secret `goodminton-colab-adc`.
5. **Provision GPU:** `colab-launcher` executes `colab --auth=adc run --gpu T4 --timeout 0 run_match.py`, spinning up an ephemeral **Tesla T4 (`15 GB VRAM`)** VM.
6. **Analyze & Render:** Inside the T4 VM, `run_match.py`:
   - Stages the raw video read-only from `<SOURCE_DRIVE_FOLDER_ID>` to `/content/work/`.
   - Syncs cached weights from private `gs://<YOUR_GCS_BUCKET>/`.
   - Runs `goodminton calibrate-auto` (supports both 16:9 landscape and 9:16 portrait courts).
   - Runs `goodminton analyze --device cuda --pose --batch-size 16 --render-video` (player thumbnails enabled, names omitted by default, `h264_nvenc` or `libx264` MP4 output).
7. **Upload & Auto-Stop:** `run_match.py` creates `Goodminton Outputs/<YYYY-MM-DD>/<match_stem>/` via User OAuth (`goodminton-drive-oauth`), uploads all artifacts tagged with `appProperties.goodminton_generated="true"`, updates Firestore job status to `completed`, and exits — causing `colab run` to automatically stop and release the T4 VM.

### 4-Layer Infinite-Loop Prevention
1. **Separate Output Folder + Ancestor Check:** Outputs go to private `Goodminton Outputs/` (`OUTPUT_FOLDER_ID`), and `drive-watcher` only accepts files whose ancestor tree includes `<SOURCE_DRIVE_FOLDER_ID>`.
2. **Drive Metadata Tagging:** Uploaded outputs include `appProperties: {"goodminton_generated": "true", "source_file_id": ...}`; `drive-watcher` skips any file with `goodminton_generated == "true"`.
3. **Media, Size & Filename Filtering:** Accepts only non-trashed `video/*` files `>= 10 MB`, skipping `*_annotated.mp4`, `.LRF` proxy files, `._*` AppleDouble files, and tiny stray test clips.
4. **Atomic Firestore Lock:** `drive-watcher` performs an atomic document `create()` at `jobs/{fileId}_{md5Checksum}` before publishing to Pub/Sub so webhook retries or 5-minute sweeps never re-trigger the same video.

### Key Architectural Decisions & Constraints

| Topic | Decision | Reason |
|---|---|---|
| **GPU Type** | **NVIDIA T4** (`--batch-size 16`) | Reliable Colab availability with 15,360 MiB VRAM (vs. sporadic L4 capacity limits). |
| **Colab Runtime** | **`google-colab-cli`** on Consumer Colab (`--auth=adc`), not Vertex AI Colab Enterprise | Colab Enterprise bills GCP hourly and cannot spend consumer Colab Compute Units. `google-colab-cli` provisions & tears down T4 VMs headlessly using those CUs. |
| **Colab Auth Secret** | Dedicated ADC secret (`goodminton-colab-adc`, `cloud-platform` scope) | Supports `colab --auth=adc run --gpu T4` headlessly from Cloud Run Jobs. |
| **Drive Upload Auth** | Dedicated **User OAuth Desktop Client** (`goodminton-drive-oauth`) | (1) GCP Service Accounts have **0-byte storage quota** on personal `@gmail.com` My Drive (`HTTP 403 storageQuotaExceeded`). (2) `gcloud`'s built-in shared OAuth client is blocked for sensitive `drive` scopes on personal Gmail. |
| **Token Longevity** | Publish personal OAuth Consent Screen to **In Production** | OAuth apps left in `Testing` mode automatically expire refresh tokens after **7 days**. Personal-only tools can be set to `In Production` without submitting for external verification. |

---

## 2. Reference GCP Infrastructure Blueprint

Idle provisioned resources incur **$0.00/month** while paused (no running VMs, Cloud Run instances, or stored GCS objects).

### Prerequisites
- `gcloud` CLI authenticated against `<YOUR_GCP_PROJECT_ID>` (`<YOUR_GCP_PROJECT_NUMBER>`).
- `google-colab-cli` (`colab`, typically at `~/.local/bin/colab`), verified via a headless T4 test (`colab --auth=adc run --gpu T4`) and `colab --auth=adc usage`.

### Core GCP Resources (`<YOUR_GCP_PROJECT_ID>`)
- **Enabled APIs (9):**
  - `artifactregistry.googleapis.com`
  - `cloudbuild.googleapis.com`
  - `cloudscheduler.googleapis.com`
  - `drive.googleapis.com`
  - `firestore.googleapis.com`
  - `monitoring.googleapis.com`
  - `pubsub.googleapis.com`
  - `run.googleapis.com`
  - `secretmanager.googleapis.com`
- **Service Account:**
  - `goodminton-runner@<YOUR_GCP_PROJECT_ID>.iam.gserviceaccount.com`
  - Project IAM roles: `roles/datastore.user`, `roles/logging.logWriter`, `roles/pubsub.publisher`, `roles/pubsub.subscriber`, `roles/run.invoker`.
- **Secret Manager:**
  - `goodminton-colab-adc` — contains user ADC (`cloud-platform` scope) for `colab --auth=adc`, with `roles/secretmanager.secretAccessor` granted to `goodminton-runner@<YOUR_GCP_PROJECT_ID>.iam.gserviceaccount.com`.
- **Pub/Sub:**
  - Topic: `projects/<YOUR_GCP_PROJECT_ID>/topics/goodminton-video-jobs`
  - Dead-letter topic: `projects/<YOUR_GCP_PROJECT_ID>/topics/goodminton-video-jobs-dlq` (with `roles/pubsub.publisher` granted to `service-<YOUR_GCP_PROJECT_NUMBER>@gcp-sa-pubsub.iam.gserviceaccount.com`)
  - DLQ inspection subscription: `projects/<YOUR_GCP_PROJECT_ID>/subscriptions/goodminton-video-jobs-dlq-sub` (`7d` retention)
- **Cloud Monitoring:**
  - Email Notification Channel: `projects/<YOUR_GCP_PROJECT_ID>/notificationChannels/<NOTIFICATION_CHANNEL_ID>` (`type: email`, `<YOUR_EMAIL>`)
  - Alert Policy: `projects/<YOUR_GCP_PROJECT_ID>/alertPolicies/<ALERT_POLICY_ID>` (triggers whenever `pubsub.googleapis.com/topic/send_message_operation_count > 0` on `goodminton-video-jobs-dlq`).

---

## 3. Cost & Compute Unit Estimates

| Component | Tier / Spec | Estimated Cost When Active | Example Capacity (per 1,000 CUs) |
|---|---|---|---|
| **Colab T4 GPU** *(Google AI Pro/Ultra)* | `~1.32 CUs/hr`, `--batch-size 16` | Full FP32 + Pose + `libx264` render: **~1.5–2.2 CUs / match** *(7.5–10 min 1080p)*<br>Fast mode (`--sample-fps 25` or render locally): **~0.9–1.2 CUs / match** | **~450–650 full matches** or **~800–1,100 fast matches** |
| **GCP Serverless Ingestion & Launcher** | Cloud Run (`drive-watcher` + CPU `colab-launcher`), Pub/Sub, Firestore, Cloud Scheduler, Monitoring | Fits within GCP monthly Free Tiers | **~$0.00 / mo** |
| **Private GCS Cache & Secret Manager** | `gs://<YOUR_GCS_BUCKET>/` (<1 GB weights/logs) + secrets | GCS `~$0.02/mo` + Secrets `~$0.00–$0.18/mo` (first 6 active secret versions free) | **~$0.00 – $0.05 / mo** |

---

## 4. Deployment Steps

1. **Create Dedicated Drive OAuth Desktop Client**
   - In Google Cloud Console Auth Overview (`project=<YOUR_GCP_PROJECT_ID>`), set **App name:** `Goodminton Pipeline`, **Support/Developer email:** `<YOUR_EMAIL>`, **Audience:** `External`.
   - Under Audience, click **Publish App** (**Testing** → **In Production**) so refresh tokens do not expire every 7 days.
   - Under Clients, create a **Desktop app** client (`goodminton-drive-cli`) and download the client JSON (`~/Downloads/client_secret_*.json`).
2. **Mint & Store Drive OAuth Secret (`goodminton-drive-oauth`)**
   - Run a one-time local `InstalledAppFlow` (scope `https://www.googleapis.com/auth/drive`) using the downloaded Desktop client JSON.
   - Store the resulting token JSON in Secret Manager as `goodminton-drive-oauth` and grant `roles/secretmanager.secretAccessor` to `goodminton-runner@<YOUR_GCP_PROJECT_ID>.iam.gserviceaccount.com`.
3. **Create Private Output Folder & Verify Source Access**
   - Use `goodminton-drive-oauth` credentials to create private root folder **`Goodminton Outputs`** in My Drive and record its `OUTPUT_FOLDER_ID`.
   - Verify recursive read-only listing of `<SOURCE_DRIVE_FOLDER_ID>` and its nested subfolders.
4. **Create Private GCS Asset Bucket**
   - Create `gs://<YOUR_GCS_BUCKET>/` and grant `roles/storage.objectAdmin` to `goodminton-runner@<YOUR_GCP_PROJECT_ID>.iam.gserviceaccount.com` (and upload initial `yolo11m.pt`, `yolo11s-pose.pt`, `tracknet3_fp32.onnx` or cache on first run).
   - *(Only if deploying from a private fork)*: create Secret `goodminton-github-token` with a read-only fine-grained PAT (`Contents: Read-only`), or archive source tarball into `gs://<YOUR_GCS_BUCKET>/`.
5. **Initialize Firestore & Deploy Serverless Services**
   - Create Firestore Native database (`gcloud firestore databases create --location=us-central1 --project=<YOUR_GCP_PROJECT_ID>`).
   - Implement and deploy:
     - `drive_watcher` → Cloud Run service (handles Drive `changes.watch` webhooks, 5-min recursive ancestor sweeps, daily `/renew-watch`, 4-layer loop guard, Firestore `jobs/{fileId_md5}` lock, Pub/Sub publish).
     - `colab_launcher` + `run_match.py` → CPU Cloud Run Job (`1 vCPU`, `512 MiB`) triggered by Pub/Sub `goodminton-video-jobs` subscription (configured with `--dead-letter-topic=goodminton-video-jobs-dlq`, `max-delivery-attempts=5`), mounting `goodminton-colab-adc` and running `colab --auth=adc run --gpu T4 --timeout 0 run_match.py`.
     - Cloud Scheduler jobs: `*/5 * * * *` sweep + daily `/renew-watch`.
     - Cloud Monitoring alert policies wired to `projects/<YOUR_GCP_PROJECT_ID>/notificationChannels/<NOTIFICATION_CHANNEL_ID>`.
6. **End-to-End Verification**
   - Drop a short test match clip into a dated subfolder of `<SOURCE_DRIVE_FOLDER_ID>`, confirm `colab-launcher` → T4 execution → outputs appear inside `Goodminton Outputs/<YYYY-MM-DD>/<stem>/` tagged `goodminton_generated=true`, confirm zero re-triggers, and test DLQ email alert delivery.

---

## 5. Cleanup Commands

```bash
gcloud monitoring policies delete <ALERT_POLICY_ID> --project=<YOUR_GCP_PROJECT_ID> --quiet
curl -X DELETE -H "Authorization: Bearer $(gcloud auth print-access-token)" \
  "https://monitoring.googleapis.com/v3/projects/<YOUR_GCP_PROJECT_ID>/notificationChannels/<NOTIFICATION_CHANNEL_ID>"
gcloud pubsub subscriptions delete goodminton-video-jobs-dlq-sub --project=<YOUR_GCP_PROJECT_ID>
gcloud pubsub topics delete goodminton-video-jobs goodminton-video-jobs-dlq --project=<YOUR_GCP_PROJECT_ID>
gcloud secrets delete goodminton-colab-adc --project=<YOUR_GCP_PROJECT_ID>
gcloud iam service-accounts delete goodminton-runner@<YOUR_GCP_PROJECT_ID>.iam.gserviceaccount.com --project=<YOUR_GCP_PROJECT_ID>
```
