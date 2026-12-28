#!/bin/sh
set -eu
predictor_url=$1
academic_url=$2

# No API credential is sent in this connectivity test.
curl -fsS --connect-timeout 12 --max-time 30 -L -o /dev/null "$academic_url"
predictor_status=$(curl -sS --connect-timeout 12 --max-time 25   -o /dev/null -w '%{http_code}' "$predictor_url")
case "$predictor_status" in
    200|401|403) ;;
    *) printf 'Unexpected Predictor connectivity status %s\n' "$predictor_status" >&2; exit 1 ;;
esac
blocked_status=$(curl -sS --connect-timeout 5 --max-time 8   -o /dev/null -w '%{http_connect}' https://huggingface.co/ 2>/dev/null || true)
test "$blocked_status" = 403
if curl --noproxy '*' --connect-timeout 3 --max-time 5 -sS -o /dev/null "$academic_url" 2>/dev/null; then
    printf 'Direct container egress was unexpectedly available.\n' >&2
    exit 1
fi
printf 'Approved academic access passed, Predictor responded (%s), and blocked/direct access was denied.\n' "$predictor_status"
