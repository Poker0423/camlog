#!/bin/sh
# push this folder to the 5090 (code only)
cd "$(dirname "$0")" && tar cf - --exclude=.git --exclude=__pycache__ . | ~/.ssh5090.sh 'mkdir -p /mnt/qiankun/camlog/repo && cd /mnt/qiankun/camlog/repo && tar xf - && find . -name "*.sh" -o -name "*.py" -o -name "*.toml" | xargs sed -i "s/\r$//"'
