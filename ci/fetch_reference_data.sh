#!/usr/bin/env bash
# Fetch the private reference data from EOS into $REBCO_REFERENCE_DATA.
#
# Needs these masked, protected CI/CD variables in the GitLab project:
#   KRB_USERNAME   service account (or user) name, without @CERN.CH
#   KRB_PASSWORD   its password
#   REF_EOS_PATH   e.g. /eos/user/a/auchmann/rebco_ai_reference/v1
# Not tested end to end until the service account exists (docs/dev/DECISIONS.md, D4).
set -euo pipefail

: "${REBCO_REFERENCE_DATA:?set REBCO_REFERENCE_DATA}"
if [[ -z "${KRB_USERNAME:-}" || -z "${KRB_PASSWORD:-}" || -z "${REF_EOS_PATH:-}" ]]; then
    echo "reference data credentials not configured; reference tests will be skipped" >&2
    exit 0
fi

echo "${KRB_PASSWORD}" | kinit "${KRB_USERNAME}@CERN.CH" >/dev/null
mkdir -p "${REBCO_REFERENCE_DATA}"
xrdcp --recursive --force --silent "root://eosuser.cern.ch/${REF_EOS_PATH}/" "${REBCO_REFERENCE_DATA}/"
kdestroy
ls -la "${REBCO_REFERENCE_DATA}"
