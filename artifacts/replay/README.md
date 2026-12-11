# Evidence for the reported results

Run `python3 tools/reproduce_report.py` from the repository root. The script prints a JSON summary in under a second on the tested Mac. It reads the files below without network access or hardware.

| File | Source and format |
| --- | --- |
| [desktop-polycam-batch.json](desktop-polycam-batch.json) | Saved results from the 22-query desktop.11.5.7 vs desktop.11.6.1 comparison. Query IDs are numbered. Wall-clock seconds include decoding and solving after the reference map is loaded. Passes use the 10 cm and 5° scan-pose thresholds. The file records CPU, thread counts, and reference/model fingerprints. |
| [go2-later-route-trace.csv](go2-later-route-trace.csv) | Sanitized physical recorder trace for the later Nov 30 route. Each row is a recorder frame. The two time columns are seconds relative to the first scheduled frame. Deduplicating by Wi-Fi observation time yields 327 readings from 343 frames on 2417 MHz. |
| [go2-pose-replay.json](go2-pose-replay.json) | Saved paired outcomes for 16 held-out robot photos. Translation discrepancy `m` is in meters and `deg` is in degrees relative to robot pose metadata. Failed queries have only an acceptance flag. The two accepted subsets differ. |
| [go2-wifi-samples.csv](go2-wifi-samples.csv) | Registered 3D positions in room-frame meters, RSSI in dBm, and elapsed seconds. The first-route pool has 276 unique radio timestamps from 290 logged frames. The combined pool has 603 unique readings and supplies the queries for both comparisons. Rows are deduplicated by radio timestamp within each pool. |
| [fire-smoke-result.json](fire-smoke-result.json) | Saved output from one held-out Fire query on the public desktop version. The JSON records the prepared split, settings, and estimated pose. |
| [go2-wifi-reported.json](go2-wifi-reported.json) | Original blocked-replay aggregate used in the final presentation. |

The recomputed desktop timing and pose replay sections summarize saved inference outcomes. The Wi-Fi section reruns interpolation against the published inputs. For each route, 30-second blocks start at that route's first reading. Both training pools exclude the query block and a five-second buffer on either side. Interpolation uses up to eight readings within 1.5 m, weighted by inverse squared distance. MAE is evaluated on the same 567 query readings for both maps.

The runnable Wi-Fi replay matches the reported counts and the rounded MAEs (3.81 and 3.80 dB). The raw run and replay values differ by less than 0.001 dB at full precision. See [dataset sources and access](../../rooms/README.md) and [reproduction instructions](../../REPRODUCING.md).
