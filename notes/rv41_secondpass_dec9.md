# Round rv41: dated note on the held-out second pass

Written Wed Dec 9, 2026, from 10:17 pm ET. This note answers major item M2 of the post-stamp review of round rv41
(notes/review_rv41_dec9.md, md5 16e53674d656a0984510346c191d77d4). It is not an edit of the stamped registration
(notes/predictions_rv41_screen.md, md5 739e83d1d3b2b279d61cf9871e505cc5, unchanged). It changes no measure, flag, margin,
forecaster, match, reading or verdict. It fixes only when the held-out second pass runs and what is checked before it runs. It is
time-stamped like the registration; its stamp time and md5 are in notes/stamps_dec7.md.

**What had been seen when this note was written.** Everything in analysis/rv41_s.json, the registered first pass (written Tue Dec 8,
11:28:07 pm ET; notes/results_rv41_dec8.md). The writer of this note opened no rv38 file and no rv38 output. What rv38's own pilot and
batch readers print about form SR is listed in the registration (seen item 7): on 2025-26 only, never a 2019-20 accuracy.

## 1. When the second pass runs
The registration says the second pass runs "after rv38's batch 3 is read and backed up". This note makes that trigger exact:

- The second pass runs after rv38's **last** batch is read and its Drive backup is verified, whichever batch that is. If rv38 stops
  early under its own rules (for example after batch 2), the second pass still runs, provided each of the four form-SR forecasters
  (Llama-3-8B l3i, Mistral-Nemo mn, Qwen2.5-7B q7i, OLMo-2-7B o7i) has at least two seeds with both answer files. That is the
  registration's own seed rule ("a forecaster uses the seeds whose two answer files exist and needs at least two").
- If any of the four has fewer than two such seeds, the held-out part reads "not completed" and the second pass is not run.
- The second pass starts only after `ots upgrade` shows a Bitcoin attestation on this note's proof. So the order "this note, then the
  second pass" is proven by the stamp, not only by file times (review M1, point 4).
- The second pass may run after rv38's own registered analysis. The registration requires only that its own stamp came before that
  analysis, and it did (seen item 7; notes/stamps_dec7.md: at the stamp, analysis/rv38_s.json and notes/results_rv38_dec8.md did not
  exist).

## 2. What must not change until the second pass has run
The code refuses to run if any pinned file changes, and the known-answer checks K1-K4 depend on the loader modules. So every file below
must stay byte-identical until the second pass has run. This includes paper_v2/macros.tex: no macros rebuild
(paper_v2/tools/rebuild.sh) before the second pass. If any of these files must change earlier, the second pass first needs a dated,
time-stamped amendment. All md5 values below were checked Wed Dec 9, 10:12 pm ET, and equal the registration's.

Pinned by the code (it refuses otherwise):

| File | md5 |
|---|---|
| analysis/rv41_s.py (the stamped code) | 1d0a2da4a5e4af37a980588335c735cf |
| analysis/rv37_s.json | 4c141b3ad3bbe965b69021f54e2279cd |
| analysis/r18_s.py | ecada3de70f59962c526e043b8f8d57a |
| analysis/rv30_s.json | 84363507b8473e6057ad0c9d79267622 |
| paper_v2/macros.tex | cee3c6d2d8e23b4fed1a1d9b6c4e5ab6 |
| rerun/restore_dec7/RESTORE_MANIFEST.tsv | 78030625c3a9d257083429c55720cb28 |
| rerun/restore_dec7/RESTORE_MANIFEST_rv37.tsv | f4c8f94833e0a0dbbaef5dd9199c6cee |
| rerun/restore_dec7/RESTORE_MANIFEST_rv41.tsv | 756421bd81490a103ad7188e462ec426 |
| analysis/rv41_audit_md5.txt | 417b69e9bf554bd5c1ca71b92156489c |
| ~/IdeaProject/clean-repos/football-llm-scaling/src/parsing.py | 8e533a2571cc731a1cfcf87ad8232be8 |
| rerun/r7f2/prompts/test_known19.jsonl | fd98aaef49405567d72b100cc66b5850 |
| rerun/r7f2/prompts/test_known25.jsonl | 9ead1546b3b24df86bcde74bfef5d47e |
| rerun/restore_dec7/rerun/rv30/prompts/test_rest19.jsonl | 78c57799baadb5593b4deed64ed3e60d |
| rerun/restore_dec7/rerun/rv30/prompts/test_rest25.jsonl | c8f4c50717e6ee35ad8508eeacbcc140 |
| rerun/rv38/rv38_forms.py (rv38's parser; also pinned by rv38's own stamp) | dd1d0a815e2a4426ad02d4803380c1e9 |
| rv38's prompt file test_all19.jsonl (the copy passed with --rv38-prompts; reference copy in rerun/restore_dec7/rv38_inputs/data/prompts_rv32/) | f09079d5793a7f5f2773f8cfb1bf6655 |
| rv38's prompt file test_all25.jsonl (same) | 3c95856d02526400cedc0cd0711eac96 |

Not pinned by the code, but K1-K4 rely on them (the modules analysis/rv41_s.py imports):

| File | md5 |
|---|---|
| analysis/r10_s.py | c2a9e36dbc89fcfa11acb5724578625a |
| analysis/r11_s.py | e7c3042962b8f8226050e234c02e47e6 |
| analysis/r12_s.py | f7e89da4c7b666252904390b6cec2711 |
| analysis/r13_s.py | 48c8bd1122b1c23db2aba4b1ff915ca9 |
| analysis/r14_s.py | e1363e7b4a44da4e8c808f41578d3ee9 |
| analysis/r22_s.py | 214636512e7e380f884927a539a5b404 |
| analysis/rerun_numbers.py | 562626dd6709ee5e5fb5554f6089b5ca |
| analysis/rv11_s.py | 521f965cf709420084fe84bb2d5e271e |
| analysis/rv12_s.py | edadc3a33e0f3d388d4c76bfb74071f7 |
| analysis/rv30_s.py | d5527af18b6eeaf003e9195863bfe3c2 |
| analysis/permatch_dec7.py | ee344ca83bfc8ac249d12187b80448a9 |

**Libraries.** The second pass refuses unless its main-design values equal the first pass's bit for bit, so a library update could stop
it. The first pass ran with Python 3.12.11 (conda-forge, ~/miniforge3/bin/python3), numpy 2.4.4 and scipy 1.17.1 (both installed Apr 13,
2026, before the first pass). On Wed Dec 9 at 10:14 pm ET, the registered first-pass command, writing to a scratch file, gave a JSON
byte-identical to analysis/rv41_s.json (md5 2671fbde5a16cf953ca580e2ec601695 for both). Before the second pass, check these three
versions. If any has changed, repeat that reproduction first. If it is not byte-identical, stop and write a dated, time-stamped
amendment.

## 3. Checks before the second pass (no code change)
1. **Copy rv38's files from rv38's own verified Drive backup**, not from the cluster: the form-SR answer files (four forecasters, seeds
   42-44, both seasons: at most 24 files, named SR_s<seed>__test_all<yy>.json), rv38's three batch-read JSONs and its two prompt files,
   into rerun/restore_dec7/rv38_for_rv41/ (results_rv38/<tag>/ and prompts_rv32/). Run `rclone check --one-way` against that backup's
   MD5SUMS: 0 differences, or stop. Record every md5 in the run log. This also covers the 2019-20 answer files, which the code records
   but compares with nothing.
2. **Check that K6's key exists.** For each form-SR run the second pass will use (each forecaster's seeds with both files), check that
   rv38's batch reads hold the key tests.test_all25.accuracy_2025_score_200. Check presence only; do not print the value. rv38's
   reader skips this key when a run's 2025-26 probability check faults, and analysis/rv41_s.py then crashes (a KeyError, not a
   refusal) instead of writing "not completed". If the key is missing for any such run, record the held-out part as "not completed"
   under the registered K6 rule, do not run the second pass, and do not edit the code.
3. **Check the parser behind the batch reads.** The batch reads' pin list must give rerun/rv38/rv38_forms.py md5
   dd1d0a815e2a4426ad02d4803380c1e9, the parser rv41 pins, so both read the score lines with the same code.
4. **Check section 2**: every md5 in both tables and the three library versions.
5. **Run the registered second-pass command unchanged** (registration, "How to run"), with --compare-with analysis/rv41_s.json, writing
   analysis/rv41_s_heldout.json. Then back up the outputs to Drive, verify the copy, and write the results.
6. **When the held-out result is reported**, state next to its expectation that the planted widths were 1.3 to 1.9 times too narrow on
   the main design (notes/results_rv41_dec8.md, failure 2), so the held-out chances in the registration are optimistic (review MINOR 3).
   No rule changes.

## 4. Why (post-stamp review, M2)
(a) Nine pinned inputs and the loader modules must stay byte-identical, and paper_v2/macros.tex is rebuilt by the camera-ready work.
(b) The second pass needs bit-for-bit equality with the first, which recorded no library versions. (c) A missing K6 key crashes the
script instead of giving "not completed". (d) The copied rv38 files were recorded but never checked against a source. (e) The
registration gave no trigger if rv38 ends before batch 3.
