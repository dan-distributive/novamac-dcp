# DCP job QYRT8FMknZTv1WZUHQP7fW (2026-12-07)

novamac at 128 px (prod net, fast profile), 4 supernovae (pack-128s objects 0-3), one per slice, our own compute
group, 2 AWS g4dn T4 workers (dcp-worker 8.0.1, one sandbox each), data served from the first worker's private IP.
Launched from the office Mac (`dcp-host.js --segment`), jax-js@0.1.37 bundle, accurate math on.

| object | worker sandbox | load s | sample s | final log density (2 chains) |
|---|---|---|---|---|
| 0 | fresh | 6.7 | 110.4 | 296251.0, 252638.1 (Python: 296251.3, 252638.0) |
| 1 | fresh | 6.7 | 111.0 | 19290.3, 208947.3 |
| 2 | reused | 6.5 | 55.5 | 144380.9, 239007.0 |
| 3 | reused | 6.6 | 55.8 | 161734.3, 240869.7 |

First slice started 17:21:50 UTC, last result 17:26:09: 4 min 19 s for the job. The JSON results are
gitignored by size; job.log is kept.
