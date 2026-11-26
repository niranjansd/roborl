#!/bin/bash
# System GL libraries MuJoCo needs (the slim Ray image ships none), then the smoke test.
sudo apt-get update -qq && sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq libegl1 libgl1 libosmesa6 > /dev/null
python anyscale/jobs/smoke.py
