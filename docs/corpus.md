# Corpus

The 20 lecture videos the demo and the eval run on (chosen 2026-10-26, SRS §2.4).
Three sources explain the same four topics — loss/cost functions, gradient
descent, linear regression, overfitting and regularization — so multi-video
and cross-language questions have real answers.

| Source | Videos | Language | Captions |
|---|---|---|---|
| Andrew Ng, *Machine Learning Specialization*, Course 1 (DeepLearning.AI) | 10 | English | YouTube auto |
| Thân Quang Khoát, *Tự học Machine Learning* (SoICT, HUST; re-uploaded by "Hưng Ma Việt") | 5 | Vietnamese | YouTube auto, punctuated |
| Gà AI, *Tự học Machine Learning cơ bản* | 5 | Vietnamese | YouTube auto |

About 3.8 hours in total. No video needs Whisper. None of the sources carries an
open licence. The demo is non-commercial, shows only short excerpts and links
every citation back to the original video. The README credits each source.

## Videos

The Andrew Ng videos have numbered titles only ("#9 Machine Learning
Specialization [Course 1, Week 1, Lesson 3]"). Their topics below were inferred
from the course outline and confirmed against each transcript's opening on ingest.

All 20 were ingested on 2026-10-28: 155 chunks.

| # | Video ID | Source | Topic | Min |
|---|---|---|---|---|
| 1 | `dLc-lfEEYss` | Andrew Ng #9 | Linear regression model | 10.4 |
| 2 | `CFN5zHzEuGY` | Andrew Ng #11 | Cost function formula | 9.1 |
| 3 | `WtlvKq_zxPI` | Andrew Ng #15 | Gradient descent | 8.1 |
| 4 | `PKm61nrqpCA` | Andrew Ng #17 | Gradient descent intuition | 7.0 |
| 5 | `k0h8emRAAHE` | Andrew Ng #18 | Learning rate | 9.1 |
| 6 | `RGL_XUjPkGo` | Andrew Ng #19 | Gradient descent for linear regression | 6.6 |
| 7 | `8upNQi-40Q8` | Andrew Ng #37 | The problem of overfitting | 11.9 |
| 8 | `1kgcON0Eauc` | Andrew Ng #38 | Addressing overfitting | 8.3 |
| 9 | `NIiZZY7nlfU` | Andrew Ng #39 | Cost function with regularization | 9.1 |
| 10 | `jhrrw8Iuus0` | Andrew Ng #40 | Regularized linear regression | 8.9 |
| 11 | `mzBR0hbN2Uk` | Khoát 1.3 | Overfitting và khả năng tổng quát hoá | 18.6 |
| 12 | `3dC-_GAs2zI` | Khoát 3.1 | Hồi quy tuyến tính | 20.4 |
| 13 | `fEYG6n26KjU` | Khoát 3.2 | Bình phương tối thiểu | 13.0 |
| 14 | `-ya_CVVr59w` | Khoát 3.3 | Hồi quy Ridge | 17.6 |
| 15 | `6WpU1hsCknk` | Khoát 3.4 | Hồi quy LASSO | 13.3 |
| 16 | `YHqFRk38iGs` | Gà AI #6 | Loss function: MSE, MAE, BCE | 15.4 |
| 17 | `f3h5CU1808g` | Gà AI #15 | Gradient descent | 10.8 |
| 18 | `av8UxLsJ0KQ` | Gà AI #16 | Toán học trong hồi quy tuyến tính | 10.2 |
| 19 | `ZG9ageA0gxg` | Gà AI #34 | Hồi quy logistic | 8.4 |
| 20 | `h2J6KvKxNF4` | Gà AI #72 | Loss vs. degree, regularization | 11.8 |

Source playlists:
- Andrew Ng: https://www.youtube.com/playlist?list=PLkDaE6sCZn6FNC6YRfRQc_FbeQrF8BwGI
- Thân Quang Khoát: https://www.youtube.com/playlist?list=PLgaUq0lEBS4asEXPmOFObr6tmBs__sR-j
- Gà AI: https://www.youtube.com/playlist?list=PLFOcj4yNRTxNSatgt1QavH-AnSTgRTsA_

## Known quirks

- **Translated titles — not an issue in the end.** Some Gà AI videos carry an
  auto-dubbed English audio track (`en-US` captions) and the playlist page lists
  English titles, but ingestion stored the original Vietnamese titles. Captions are
  taken in Vietnamese (`vi` comes first in the language priority).
- **Rate limiting.** Fetching captions for many videos in a row got the dev
  machine's IP blocked by YouTube for about two days (2026-10-26). On 2026-10-28,
  with 10 s between videos, the block came back after 10 videos; the last 10
  went through on a re-run later that day. Batch ingest now pauses between videos,
  stops at the first block, and skips videos that are already indexed, so
  re-running the same command only fetches what is missing.

## Rejected candidates

- **Sheryians AI School, *Complete ML Course*:** Hindi captions only, and each
  video runs 2–4 hours.
- **freeCodeCamp, *Machine Learning*:** whole courses of 1.5–25 hours per video,
  English only, mostly library walkthroughs.
- **Thân Quang Khoát's full classroom lectures:** 75–95 minutes each. Videos
  #50–#71 of that playlist look like re-uploads of #1–#21 (identical durations).
