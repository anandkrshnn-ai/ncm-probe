# Reproducibility
Before any full sweep:
- [ ] Pin NCM fork + commit; record in manifest; fail fast on mismatch
- [ ] Pin Python deps with versions used
- [ ] Pin OpenAI model snapshots
- [ ] Run manifest next to logs.jsonl (src/manifest.py)
- [ ] Mock CI green (workflow file to add manually; see PR)
Kill criteria: skeleton beats shuffled control by >=10 points; level curve not flat.
