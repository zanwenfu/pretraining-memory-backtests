# Predictions for the round-7 pilot (league knowledge map), written before any league probe ran

Written 2026-10-24 19:40 ET. Fixtures for 7 league-seasons were fetched (raw results only); no probe prompt has been built or run.

Pilot sets: 100 finished matches sampled per league-season (fixed seed) from the Premier League (2018-19, 2019-20, 2025-26), the Championship (2018-19, 2025-26) and League Two (2018-19, 2025-26). Probe: "What was the final score of HOME vs AWAY in the SEASON LEAGUE (ROUND, VENUE, DATE)?", answer h-a. Models: pretrained Llama-3.1-8B and pretrained Llama-2-7B (plain text after the 2006 World Cup example), Llama-3.1-8B-Instruct and Qwen2.5-14B-Instruct (chat). Constant level: the most common score in each set, about 10-14 of 100.

- Pretrained Llama-3.1-8B, exact scores: Premier League 2018-19 and 2019-20 about 25-45 of 100; Championship 2018-19 about 10-25; League Two 2018-19 about constant level (10-16); every 2025-26 set at constant level (after its cutoff).
- Pretrained Llama-2-7B: below Llama-3.1 on every pre-2022 set (Premier League about 15-35), constant level on 2025-26.
- Instruction-tuned models: below their pretrained counterpart (as on the World Cup: 37 vs 52 of 64); Qwen2.5-14B-Instruct Premier League about 10-30.
- If the Premier League is at constant level for every model, kill criterion K1 (no recall below World Cup level) is close, and the direction must be rethought before any fine-tuning.
