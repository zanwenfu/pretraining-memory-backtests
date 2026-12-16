Round rv45: the one BLS download approved by the coordinator (Dec 11, 2026). Public-domain US government data, no key, no login.
Series CUUR0000SA0 (CPI-U, U.S. city average, all items, not seasonally adjusted, 1982-84=100), monthly index values.
URL: https://api.bls.gov/publicAPI/v1/timeseries/data/  (BLS Public Data API version 1; HTTP POST, JSON body
  {"seriesid":["CUUR0000SA0"],"startyear":"<s>","endyear":"<e>"}; version 1 allows at most 10 years per request)
User-Agent: "research-client/1.0" (generic; nothing personal sent). Client: curl on the laptop.
Requests: 4 that returned data (1989-1998, 1999-2008, 2009-2018, 2019-2026), made Fri Dec 11, 2026, 1:09:28-1:09:29 am ET
  (06:09:28-06:09:29 UTC); each file's time is in time_<s>_<e>.txt. Before them, 4 requests failed with "REQUEST_FAILED_INVALID_PARAMETERS"
  (a shell word-splitting slip sent empty years; no data returned); their replies are kept in failed_param_requests/.
md5 (cpi_<s>_<e>.json):
  95c91507100e2a8b4321ad7387e7ac2e  cpi_1989_1998.json
  21370535f468b71b981db7dda25e94e3  cpi_1999_2008.json
  e132ab8fafae3c0b3a477db9215244eb  cpi_2009_2018.json
  145d2c2a2bad9acf752b966ddd1dbdaf  cpi_2019_2026.json
Content: 455 months, January 1989 to November 2026. October 2025 has no value ("-", footnote X: "Data unavailable due to the 2025
lapse in appropriations"). Index values before 2007 have one decimal, from 2007 three, as BLS publishes them.
