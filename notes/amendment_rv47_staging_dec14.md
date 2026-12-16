# Amendment to round rv47: the staging size check (Mon Dec 14, 2026)

Written before any model output of rv47 exists, and before the pilot's registered retry. It changes no value, no test, no reading rule
and no data; it is stamped before the retry (notes/stamps_dec7.md).

**What happened.** The pilot (jobs 14236542-14236548, submitted 12:43 pm ET) failed in every job 18-67 s after start with "RV47
FAILED: staged sizes differ", at step 6 of rerun/rv47/code/rv47/rv47_job.sbatch, before any model load, training or answer. 206
seconds of card time in all (0.057 GPU-hours). Cause: the check compares the copied files' sizes with the source's, but listed the
copy with the shell's `*`, which skips names starting with a dot; every snapshot holds `.gitattributes`, so the two lists never
matched. The free dry run used stand-in models and the CPU checks load from the cache, so neither reached this line.

**The change.** One line: the copy side is listed with the same file list as the source side
(`(cd $LM && echo "$files" | xargs stat -c '%n %s' | sort)`). The files copied and loaded are unchanged. rv47_job.sbatch md5
372e387a065f3c75e0c2e7e8abad7057 -> e9665d488530e4e80140331d6abd1b60 (the registration's "Code and data" line for this file is
replaced by this one); no pinned program changes (PINNED_MD5_rv47.txt f6f87864 unchanged).

**The retry.** The registered one retry per technical failure: the pilot is resubmitted unchanged with RETRY=1
(`RETRY=1 bash code/rv47/submit_rv47.sh pilot l3b l31b mi q7b mn ms f24`), decided without any output (none exists).
