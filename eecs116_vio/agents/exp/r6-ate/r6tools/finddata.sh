#!/bin/bash
cd ~/data
for d in */ */*/; do n=$(ls "$d" 2>/dev/null | grep -c '\.zip$'); if [ "$n" -gt 0 ]; then echo "$d $n $(ls "$d" | grep '\.zip$' | head -2 | tr '\n' ' ')"; fi; done
