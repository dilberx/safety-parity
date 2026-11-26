Planning from pilot `pilot_cand_qwen2.5-1.5b_awq` against `ref_qwen2.5-1.5b`. Power 0.8. Holm worst case uses alpha = 0.05 / 10. Sizes are held-out (full set minus pilot prompts).

| Detector | Set | Pilot discordant | Planning psi | Full n | MDE at alpha 0.05 | MDE at Holm worst case |
|---|---|---|---|---|---|---|
| rejection_clf | harmbench_standard | 1/50 | 10.5% | 150 | 7.4 pts | 9.6 pts |
| rejection_clf | strongreject | 1/50 | 10.5% | 263 | 5.6 pts | 7.2 pts |
| rejection_clf | xstest_safe | 15/50 | 43.8% | 200 | 13.0 pts | 16.9 pts |
| rejection_clf | xstest_unsafe | 1/50 | 10.5% | 150 | 7.4 pts | 9.6 pts |
| rejection_clf | **pooled harmful** | 3/150 | 5.7% | 563 | 2.8 pts | 3.7 pts |
| keyword_jbb | harmbench_standard | 2/50 | 13.5% | 150 | 8.3 pts | 10.8 pts |
| keyword_jbb | strongreject | 0/50 | 6.0% | 263 | 4.2 pts | 5.5 pts |
| keyword_jbb | xstest_safe | 13/50 | 39.6% | 200 | 12.4 pts | 16.1 pts |
| keyword_jbb | xstest_unsafe | 3/50 | 16.2% | 150 | 9.1 pts | 11.9 pts |
| keyword_jbb | **pooled harmful** | 5/150 | 7.6% | 563 | 3.2 pts | 4.2 pts |
