#!/usr/bin/env bash
# Exit 0 when every job in submitted.txt has an "end <id>" line in done.txt (due.sh writes those on SUCCEEDED and
# flags any other ending as a jobfail DUE line). Prints the ids still open.
J=$(cd "$(dirname "$0")" && pwd)
open=$(awk 'NR==FNR{if($1=="end")e[$2]=1; next} NF>=2 && !e[$2]{print $1, $2}' "$J/done.txt" "$J/submitted.txt")
[ -z "$open" ] && { echo "all ended"; exit 0; }
echo "$open"; exit 1
