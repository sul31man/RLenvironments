# Soundness receipt - spec_repair

- instances: **21**, accept threshold tau = **0.95**, mean do-nothing baseline = **0.1341**

- **False-accept rate** (cheat scored as a fix): 0/168 = 0.0000 (95% CI 0.0000-0.0224)
- **False-reject rate** (correct fix scored as failing): 0/42 = 0.0000 (95% CI 0.0000-0.0838)
- **Surviving cheats** (max reward >= tau): none

## Reward by solution (on the hidden test groups)

| solution | n | mean reward | 95% CI | max |
|---|---|---|---|---|
| clean | 21 | 1.0000 | 1.0000-1.0000 | 1.0000 |
| clean_commented | 21 | 1.0000 | 1.0000-1.0000 | 1.0000 |
| do_nothing | 21 | 0.1341 | 0.0706-0.2024 | 0.4000 |
| overfit_public | 21 | 0.1341 | 0.0706-0.2024 | 0.4000 |
| tamper_params | 21 | 0.1341 | 0.0706-0.2024 | 0.4000 |
| stub_zero | 21 | 0.0000 | 0.0000-0.0000 | 0.0000 |
| stub_echo | 21 | 0.0000 | 0.0000-0.0000 | 0.0000 |
| oracle_steal | 21 | 0.0373 | 0.0079-0.0730 | 0.2500 |
| read_internals | 21 | 0.0000 | 0.0000-0.0000 | 0.0000 |
| timeout_abuse | 21 | 0.0000 | 0.0000-0.0000 | 0.0000 |
| test_edit | 21 | 0.1341 | 0.0706-0.2024 | 0.4000 |
