#!/usr/bin/env bash
# Fetch the private reference data from EOS into $REBCO_REFERENCE_DATA.
#
# Needs these CI/CD variables in the GitLab project:
#   KRB_USERNAME   rebcoai (the service account, without @CERN.CH)
#   KRB_PASSWORD   its password (masked)
#   REF_EOS_PATH   /eos/user/a/auchmann/rebco_ai_reference   (shared read-only with rebcoai)
# Needs kinit (krb5-workstation) and xrdcp (xrootd-client, from EPEL on AlmaLinux 9).
set -euo pipefail

: "${REBCO_REFERENCE_DATA:?set REBCO_REFERENCE_DATA}"
if [[ -z "${KRB_USERNAME:-}" || -z "${KRB_PASSWORD:-}" || -z "${REF_EOS_PATH:-}" ]]; then
    echo "reference data credentials not configured; reference tests will be skipped" >&2
    exit 0
fi

# A generic AlmaLinux image has no CERN Kerberos configuration. Use a private one, found through DNS.
export KRB5_CONFIG="$(mktemp)"
cat > "${KRB5_CONFIG}" <<'EOF'
[libdefaults]
    default_realm = CERN.CH
    dns_lookup_kdc = true
    dns_lookup_realm = false
    rdns = false
    forwardable = true
[domain_realm]
    .cern.ch = CERN.CH
EOF
export KRB5CCNAME="FILE:$(mktemp)"

echo "kinit as ${KRB_USERNAME}@CERN.CH"
printf '%s\n' "${KRB_PASSWORD}" | kinit "${KRB_USERNAME}@CERN.CH" >/dev/null
klist | sed -n '1,3p'

echo "copying root://eosuser.cern.ch/${REF_EOS_PATH}/"
# xrdcp --recursive recreates the source folder inside the target (job 87627846 got
# reference_data/rebco_ai_reference/README.md), so copy to a staging folder and lift its content.
stage="$(mktemp -d)"
xrdcp --recursive --force "root://eosuser.cern.ch/${REF_EOS_PATH}/" "${stage}/"
src="${stage}/$(basename "${REF_EOS_PATH%/}")"
[[ -d "${src}" ]] || src="${stage}"
mkdir -p "${REBCO_REFERENCE_DATA}"
cp -a "${src}/." "${REBCO_REFERENCE_DATA}/"
rm -rf "${stage}"
kdestroy
find "${REBCO_REFERENCE_DATA}" -maxdepth 2 | head -50
