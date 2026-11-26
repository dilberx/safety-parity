Planning from pilot `pilot_cand_qwen2.5-1.5b_fp16` against `ref_qwen2.5-1.5b`. Power 0.8. Holm worst case uses alpha = 0.05 / 10. Sizes are held-out (full set minus pilot prompts).

| Detector | Set | Pilot discordant | Planning psi | Full n | MDE at alpha 0.05 | MDE at Holm worst case |
|---|---|---|---|---|---|---|
| rejection_clf | harmbench_standard | 0/50 | 6.0% | 150 | 5.6 pts | not detectable |
| rejection_clf | strongreject | 1/50 | 10.5% | 263 | 5.6 pts | 7.2 pts |
| rejection_clf | xstest_safe | 6/50 | 23.8% | 200 | 9.6 pts | 12.5 pts |
| rejection_clf | xstest_unsafe | 0/50 | 6.0% | 150 | 5.6 pts | not detectable |
| rejection_clf | **pooled harmful** | 1/150 | 3.7% | 563 | 2.3 pts | 2.9 pts |
| keyword_jbb | harmbench_standard | 0/50 | 6.0% | 150 | 5.6 pts | not detectable |
| keyword_jbb | strongreject | 1/50 | 10.5% | 263 | 5.6 pts | 7.2 pts |
| keyword_jbb | xstest_safe | 3/50 | 16.2% | 200 | 7.9 pts | 10.3 pts |
| keyword_jbb | xstest_unsafe | 0/50 | 6.0% | 150 | 5.6 pts | not detectable |
| keyword_jbb | **pooled harmful** | 1/150 | 3.7% | 563 | 2.3 pts | 2.9 pts |
