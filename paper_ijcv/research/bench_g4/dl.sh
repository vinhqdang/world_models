#!/bin/bash
# Download a subset of Physics-IQ real test videos (30FPS, take-1) and two generators' outputs for the same ids.
cd "$(dirname "$0")"
python3 - > ${TMPDIR:-/tmp}/dl_list.txt <<'PY'
import json
it=json.load(open('${TMPDIR:-/tmp}/piq_list.json'))['items']
ids=set(range(1,199,3))
for i in it:
    n=i['name'].split('/')[-1]
    if n and 'take-1' in n and int(n[:4]) in ids: print('R', i['name'])
PY
while read t name; do
  f=$(basename "$name"); [ -f ext/piq_real/$f ] || curl -s --max-time 120 -o ext/piq_real/$f "https://storage.googleapis.com/physics-iq-benchmark/$name"
done < ${TMPDIR:-/tmp}/dl_list.txt
curl -s "https://huggingface.co/api/datasets/deepkyu/cosmos3-physicsiq-verified-i2v-prompt-upsampling" | python3 -c "
import sys,json
for s in json.load(sys.stdin)['siblings']:
    n=s['rfilename']
    if n.startswith('cosmos3-super-i2v/run_0/') and n.endswith('.mp4') and int(n.split('/')[-1][:4]) in set(range(1,199,3)): print(n)" > ${TMPDIR:-/tmp}/dl_c.txt
while read n; do f=$(basename "$n"); [ -f ext/gen_cosmos3/$f ] || curl -sL --max-time 120 -o ext/gen_cosmos3/$f "https://huggingface.co/datasets/deepkyu/cosmos3-physicsiq-verified-i2v-prompt-upsampling/resolve/main/$n"; done < ${TMPDIR:-/tmp}/dl_c.txt
curl -s "https://huggingface.co/api/datasets/Messimm/Kandinsky-WM-1.0-Physics-IQ-Verified" | python3 -c "
import sys,json
for s in json.load(sys.stdin)['siblings']:
    n=s['rfilename']
    if n.startswith('videos/seed_32768/') and n.endswith('.mp4') and int(n.split('/')[-1][:4]) in set(range(1,199,3)): print(n)" > ${TMPDIR:-/tmp}/dl_k.txt
while read n; do f=$(basename "$n"); [ -f ext/gen_kandinsky/$f ] || curl -sL --max-time 120 -o ext/gen_kandinsky/$f "https://huggingface.co/datasets/Messimm/Kandinsky-WM-1.0-Physics-IQ-Verified/resolve/main/$n"; done < ${TMPDIR:-/tmp}/dl_k.txt
echo done
