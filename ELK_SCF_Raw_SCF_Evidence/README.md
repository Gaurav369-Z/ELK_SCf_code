# Raw ELK SCF evidence

- `canonical_elk_evidence.tar.gz`: 1,260 configurations, each with elk.in, INFO.OUT, TOTENERGY.OUT, DTOTENERGY.OUT, RMSDVS.OUT, stdout.log and stderr.log.
- `historical_reference_evidence.tar.gz`: 12 separate historical reference probes, nine files per probe.
- `RAW_FILE_REGISTER.csv`: file names, original hashes and released hashes.

Outputs retain their original bytes. Only the species path in elk.in has been replaced with `./species/`. Original run metadata and interrupted runs are archived separately. To verify both sets of evidence, run from the companion code/data directory:

```bash
python3 verify.py --raw-dir ../ELK_SCF_Raw_SCF_Evidence
```
