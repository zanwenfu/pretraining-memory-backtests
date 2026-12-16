Round rv47: what the coordinator places here, after the owner's OK only (nothing is downloaded before it). Read by
code/rv47/sample_train_rv47.py draw --extra rerun/rv47/data/bls_raw_extra --base rerun/rv45/data/bls_raw.

The same source, client and form as rv45's one download (rerun/rv45/data/bls_raw/README.txt): BLS Public Data API version 1,
https://api.bls.gov/publicAPI/v1/timeseries/data/ , HTTP POST, JSON body {"seriesid":["CUUR0000SA0"],"startyear":"<s>","endyear":"<e>"},
at most 10 years per request, no key, no login, a generic User-Agent ("research-client/1.0"), nothing personal sent.

Years needed: 1947 to 1988 (the registered training window starts in January 1949, and a month's prompt needs the index from 24 months
before it: January 1949 needs January 1947). Five requests: 1947-1956, 1957-1966, 1967-1976, 1977-1986, 1987-1988.
A download that starts in 1948 makes every 1949 month ineligible, and the sampler refuses (exit 3) rather than move the window.

Files: cpi_<s>_<e>.json, the reply bodies exactly as received (one per request; quote the years in the body so no shell splits them:
rv45's first four requests failed that way). README.txt: the URL, each request's time (clock, ET and UTC), and one line per file
"<md5>  <file name>" (32 hex characters, two spaces). The sampler refuses a file whose md5 is not recorded there, a recorded file that
is missing, a month the window needs that is missing or published as "-", and an overlap with rv45's 1989 values that disagrees.
