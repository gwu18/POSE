#!/usr/bin/env bash
# Prepare a new private dataset; upload and start tuning only with --submit.
set +x
set -euo pipefail

usage() {
  cat <<'HELP'
Usage: ./launch_gemini_sft.sh [--submit]

Without --submit: prepare local data and a request preview; no cloud calls.
With --submit: also upload training/validation data and create a billable job.

Required environment variables:
  GOOGLE_CLOUD_PROJECT  Your project ID or number
  GCS_BUCKET            Your private bucket name (without gs://)
  GEMINI_BASE_MODEL     A base model currently supported for tuning
  REFERENCE_DIR         Absolute path to your approved reference data
  SPLITS_FILE           Absolute path to your private participant split JSON

Optional: VERTEX_LOCATION (default: us).
Every run gets new local/cloud paths. No existing objects are deleted.
HELP
}

submit=false
case "${1:-}" in
  --help|-h) usage; exit 0 ;;
  --submit) submit=true ;;
  "") ;;
  *) usage >&2; exit 2 ;;
esac
if (( $# > 1 )); then usage >&2; exit 2; fi

: "${GOOGLE_CLOUD_PROJECT:?Set GOOGLE_CLOUD_PROJECT to your project}"
: "${GCS_BUCKET:?Set GCS_BUCKET to your private bucket}"
: "${GEMINI_BASE_MODEL:?Set GEMINI_BASE_MODEL to a supported base model}"
: "${REFERENCE_DIR:?Set REFERENCE_DIR to your approved reference data}"
: "${SPLITS_FILE:?Set SPLITS_FILE to your participant split JSON}"
export GOOGLE_CLOUD_PROJECT GCS_BUCKET GEMINI_BASE_MODEL REFERENCE_DIR SPLITS_FILE
export VERTEX_LOCATION="${VERTEX_LOCATION:-us}"

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
command -v python3 >/dev/null || { echo "Python 3.10+ is required" >&2; exit 1; }
python3 - <<'PY'
import os
import re
from pathlib import Path

project = os.environ["GOOGLE_CLOUD_PROJECT"]
if not re.fullmatch(r"(?:[a-z][a-z0-9-]{4,28}[a-z0-9]|[0-9]+)", project):
    raise SystemExit("Invalid project ID or number")
if not re.fullmatch(r"[a-z0-9-]+", os.environ["VERTEX_LOCATION"]):
    raise SystemExit("Invalid Vertex location")
if not re.fullmatch(r"[A-Za-z0-9._-]+", os.environ["GEMINI_BASE_MODEL"]):
    raise SystemExit("Supply a base model name, not a URL or resource path")
for name in ("REFERENCE_DIR", "SPLITS_FILE"):
    if not Path(os.environ[name]).is_absolute():
        raise SystemExit(f"{name} must be an absolute path")
PY

run_id="$(python3 -c 'from datetime import datetime, timezone; from uuid import uuid4; print(datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex)')"
run_dir="${script_dir}/generated/${run_id}"
export GCS_PREFIX="runs/${run_id}"
export RUN_DIR="${run_dir}"

python3 "${script_dir}/build_jsonl.py" \
  --bucket "${GCS_BUCKET}" --gcs-prefix "${GCS_PREFIX}" \
  --reference-dir "${REFERENCE_DIR}" --splits "${SPLITS_FILE}" \
  --output-dir "${run_dir}"

# Construct JSON with a serializer, so configuration cannot inject JSON fields.
api_url="$(python3 - <<'PY'
import json
import os
from pathlib import Path

project, location = os.environ["GOOGLE_CLOUD_PROJECT"], os.environ["VERTEX_LOCATION"]
if location in ("us", "eu"):
    host = f"aiplatform.{location}.rep.googleapis.com"
elif location == "global":
    host = "aiplatform.googleapis.com"
else:
    host = f"{location}-aiplatform.googleapis.com"
base = f"gs://{os.environ['GCS_BUCKET']}/{os.environ['GCS_PREFIX']}"
request = {
    "baseModel": os.environ["GEMINI_BASE_MODEL"],
    "tunedModelDisplayName": "posture-feedback",
    "supervisedTuningSpec": {
        "trainingDatasetUri": base + "/sft_train.jsonl",
        "validationDatasetUri": base + "/sft_val.jsonl",
        "hyperParameters": {
            "epochCount": 19,
            "adapterSize": "ADAPTER_SIZE_TWO",
            "learningRateMultiplier": 1.0,
        },
    },
}
path = Path(os.environ["RUN_DIR"]) / "tuning_request.json"
path.write_text(json.dumps(request, indent=2) + "\n", encoding="utf-8")
print(f"https://{host}/v1/projects/{project}/locations/{location}/tuningJobs")
PY
)"

printf '\nProject: %s\nDestination: gs://%s/%s\nRequest: %s/tuning_request.json\n' \
  "${GOOGLE_CLOUD_PROJECT}" "${GCS_BUCKET}" "${GCS_PREFIX}" "${run_dir}"

if [[ "${submit}" != true ]]; then
  echo "Preview complete. No cloud calls were made."
  echo "Review the generated data/request. Add --submit to prepare a fresh run, upload, and start tuning."
  exit 0
fi

for tool in gcloud curl; do
  command -v "${tool}" >/dev/null || { echo "Missing required tool: ${tool}" >&2; exit 1; }
done

# Held-out data and its local index are intentionally excluded from upload.
# Tokens stay in memory and are passed to curl through stdin, not command arguments.
access_token="$(gcloud auth print-access-token --project="${GOOGLE_CLOUD_PROJECT}")"
[[ -n "${access_token}" ]] || { echo "No access token returned" >&2; exit 1; }
destination="gs://${GCS_BUCKET}/${GCS_PREFIX}"
gcloud storage cp --project="${GOOGLE_CLOUD_PROJECT}" --no-clobber \
  "${run_dir}/sft_train.jsonl" "${run_dir}/sft_val.jsonl" "${destination}/"
gcloud storage cp --project="${GOOGLE_CLOUD_PROJECT}" --no-clobber --recursive \
  "${run_dir}/images" "${destination}/"

echo "Uploading complete. Submitting a billable tuning job..."
printf 'header = "Authorization: Bearer %s"\n' "${access_token}" | \
  curl --config - --silent --show-error --fail-with-body \
    --connect-timeout 30 --max-time 300 --request POST \
    --header 'Content-Type: application/json; charset=utf-8' \
    --data-binary "@${run_dir}/tuning_request.json" \
    --output "${run_dir}/tuning_job.json" "${api_url}"
unset access_token

python3 - "${run_dir}/tuning_job.json" <<'PY'
import json
import sys
from pathlib import Path

job = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
if not job.get("name") or job.get("error"):
    raise SystemExit("Unexpected job response; inspect the private tuning_job.json file")
print("Created:", job["name"])
print("State:", job.get("state", "not reported"))
print("Set TUNING_JOB_ID to the final segment of this resource to check progress.")
PY
