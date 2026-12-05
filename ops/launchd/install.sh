#!/bin/bash
# Install (or --uninstall) the collector as macOS launchd user agents.
#   snapshot: fires every 5 min; the job itself decides whether it's due (10/30/60 min cadence).
#   daily:    06:00 local time. launchd runs a missed calendar job once when the Mac wakes.
set -euo pipefail

PROJECT="$(cd "$(dirname "$0")/../.." && pwd)"
AGENTS="$HOME/Library/LaunchAgents"
LOGS="$PROJECT/data/logs"
UV="$(command -v uv)"
DOMAIN="gui/$(id -u)"

write_plist() {  # label, args, schedule-xml
  cat > "$AGENTS/$1.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>$1</string>
  <key>ProgramArguments</key>
  <array>
    <string>$UV</string><string>run</string><string>--project</string><string>$PROJECT</string>
    <string>sb</string>$2
  </array>
  <key>WorkingDirectory</key><string>$PROJECT</string>
  <key>EnvironmentVariables</key>
  <dict><key>PATH</key><string>/usr/local/bin:/opt/homebrew/bin:/usr/bin:/bin</string></dict>
  $3
  <key>StandardOutPath</key><string>$LOGS/$1.out.log</string>
  <key>StandardErrorPath</key><string>$LOGS/$1.err.log</string>
</dict>
</plist>
EOF
}

LABELS=(com.sportsbetting.nba.snapshot com.sportsbetting.nba.daily)

for label in "${LABELS[@]}"; do
  launchctl bootout "$DOMAIN/$label" 2>/dev/null || true
  rm -f "$AGENTS/$label.plist"
done
if [[ "${1:-}" == "--uninstall" ]]; then
  echo "uninstalled ${LABELS[*]}"
  exit 0
fi

mkdir -p "$AGENTS" "$LOGS"
write_plist com.sportsbetting.nba.snapshot "<string>snapshot</string>" \
  "<key>StartInterval</key><integer>300</integer><key>RunAtLoad</key><true/>"
write_plist com.sportsbetting.nba.daily "<string>daily</string>" \
  "<key>StartCalendarInterval</key><dict><key>Hour</key><integer>6</integer><key>Minute</key><integer>0</integer></dict>"

for label in "${LABELS[@]}"; do
  plutil -lint "$AGENTS/$label.plist" >/dev/null
  launchctl bootstrap "$DOMAIN" "$AGENTS/$label.plist"
done
echo "installed ${LABELS[*]} (logs in $LOGS)"
