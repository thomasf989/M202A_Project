#!/bin/zsh
cd -- "${0:A:h}" || exit 1
console="$PWD"
url=http://127.0.0.1:8766/
target=khang@172.17.29.72
socket="/tmp/go2-survey-${UID}/pi.sock"
mkdir -m 700 -p "${socket:h}" || exit 1
survey_ready() {
    curl --noproxy '*' -fsS --max-time 2 "${url}session" 2>/dev/null |
        python3 -c 'import json,sys; s=json.load(sys.stdin); sys.exit(not (isinstance(s,dict) and s.get("edition")=="go2-english-submit" and s.get("backpack_url","")==__import__("os").getenv("GO2_BACKPACK_URL","") and {"running","count","name"} <= s.keys()))' 2>/dev/null
}
child=''
cleanup() { [[ -z "$child" ]] || kill "$child" 2>/dev/null; }
trap cleanup EXIT
# Try the standard port, then alternate local ports when another app owns it.
for port in {8766..8775}; do
    url="http://127.0.0.1:$port/"
    [[ -z "$GO2_BACKPACK_URL" ]] && survey_ready && break
    nc -z -w 1 127.0.0.1 "$port" 2>/dev/null && continue
    python3 "$console/serve.py" "$port" &
    child=$!
    for attempt in {1..30}; do
        survey_ready && break
        kill -0 "$child" 2>/dev/null || break
        sleep .2
    done
    survey_ready && break
    cleanup
    wait "$child" 2>/dev/null
    child=''
done
survey_ready || { print 'No local port is available for the survey page.'; exit 1; }
open "$url"
if ssh -S "$socket" -O check "$target" >/dev/null 2>&1; then
    print 'The Raspberry Pi Wi-Fi probe is already running.'
    [[ -z "$child" ]] || wait "$child"
    exit 0
fi
print 'Connecting to the Raspberry Pi. If prompted, enter the password for the khang account.'
ssh -M -S "$socket" -o ExitOnForwardFailure=yes -o ConnectTimeout=8 -o ServerAliveInterval=10 -o ServerAliveCountMax=3 \
    -R 127.0.0.1:18080:192.168.64.2:8080 "$target" \
    'python3 -u - wlan0 http://127.0.0.1:18080' < "$PWD/wifi_probe.py"
result=$?
if (( result != 0 )); then
    print 'Could not connect to the Raspberry Pi. See the SSH error above. If remote port forwarding failed, check whether another survey session is still running.'
fi
[[ -z "$child" ]] || wait "$child"
exit "$result"
