#!/usr/bin/env bash
# Read a tuning job using the current user's gcloud credentials.
set +x
set -euo pipefail

if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
  echo "Usage: GOOGLE_CLOUD_PROJECT=... TUNING_JOB_ID=... [VERTEX_LOCATION=us] ./check_gemini_sft.sh"
  exit 0
fi
if (( $# )); then echo "Unexpected argument; use --help" >&2; exit 2; fi
: "${GOOGLE_CLOUD_PROJECT:?Set GOOGLE_CLOUD_PROJECT to your project}"
: "${TUNING_JOB_ID:?Set TUNING_JOB_ID to your numeric job ID}"
export GOOGLE_CLOUD_PROJECT TUNING_JOB_ID
export VERTEX_LOCATION="${VERTEX_LOCATION:-us}"

for tool in python3 gcloud curl; do
  command -v "${tool}" >/dev/null || { echo "Missing required tool: ${tool}" >&2; exit 1; }
done
url="$(python3 - <<'PY'
import os
import re

project = os.environ["GOOGLE_CLOUD_PROJECT"]
job = os.environ["TUNING_JOB_ID"]
location = os.environ["VERTEX_LOCATION"]
if not re.fullmatch(r"(?:[a-z][a-z0-9-]{4,28}[a-z0-9]|[0-9]+)", project):
    raise SystemExit("Invalid project ID or number")
if not re.fullmatch(r"[0-9]+", job):
    raise SystemExit("TUNING_JOB_ID must be a numeric ID, not a full resource path")
if not re.fullmatch(r"[a-z0-9-]+", location):
    raise SystemExit("Invalid Vertex location")
if location in ("us", "eu"):
    host = f"aiplatform.{location}.rep.googleapis.com"
elif location == "global":
    host = "aiplatform.googleapis.com"
else:
    host = f"{location}-aiplatform.googleapis.com"
print(f"https://{host}/v1/projects/{project}/locations/{location}/tuningJobs/{job}")
PY
)"
access_token="$(gcloud auth print-access-token --project="${GOOGLE_CLOUD_PROJECT}")"
[[ -n "${access_token}" ]] || { echo "No access token returned" >&2; exit 1; }
printf 'header = "Authorization: Bearer %s"\n' "${access_token}" | \
  curl --config - --silent --show-error --fail-with-body \
    --connect-timeout 30 --max-time 120 "${url}" | python3 -c '
import json
import sys

job = json.load(sys.stdin)
if job.get("error"):
    print("Job error:", job["error"])
    raise SystemExit(1)
print("state:", job.get("state", "not reported"))
print("display:", job.get("tunedModelDisplayName", "not reported"))
print("base:", job.get("baseModel", "not reported"))
tuned = job.get("tunedModel") or {}
if tuned.get("endpoint"):
    print("endpoint:", tuned["endpoint"])
if tuned.get("model"):
    print("model:", tuned["model"])
'
unset access_token
