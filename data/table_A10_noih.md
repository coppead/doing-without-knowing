# Robustez A10: rede do HN sem os documentos que só dispararam "indie hacker"

Gerado por `analyze_A10_robustness.py`. Cada par compara a rodada da Tabela S2 (base) com a gêmea sem esses documentos (sem IH), nas mesmas janelas.

## 1. Volume

| Rodada | docs base | docs sem IH | atos IA base | atos IA sem IH | atos ferr. base | atos ferr. sem IH | docs c/ IA base | docs c/ IA sem IH |
|---|---|---|---|---|---|---|---|---|
| HN pre, wide | 2054 | 1340 | 0 | 0 | 10 | 9 | 23 | 16 |
| HN post, wide | 3224 | 2283 | 66 | 58 | 16 | 10 | 879 | 685 |
| HN 2025-26, wide | 1561 | 1178 | 58 | 52 | 10 | 7 | 649 | 517 |
| HN post, orig. | 3224 | 2283 | 60 | 52 | 5 | 2 | 879 | 685 |
| HN 2022-24, orig. | 1663 | 1105 | 8 | 6 | 2 | 0 | 230 | 168 |
| HN 2025-26, orig. | 1561 | 1178 | 52 | 46 | 3 | 2 | 649 | 517 |

## 2. Polo dominante por verbo (base -> sem IH)

| Verbo | HN pre, wide | HN post, wide | HN 2025-26, wide | HN post, orig. | HN 2022-24, orig. | HN 2025-26, orig. |
|---|---|---|---|---|---|---|
| architect | . | self | . | self | . | . |
| build | **tool (m) -> none** | self | self | self | none | self |
| code | none | AI* | AI* | AI* | AI (m) | AI* |
| configure | . | **tool* (m) -> .** | . | **none -> .** | **none -> .** | . |
| craft | . | AI* | AI* | AI* | self | AI* |
| create | none | **tool* -> AI*** | **tool* -> tool* (m)** | **none -> AI (m)** | **none -> AI* (m)** | tool* |
| debug | none | **none -> AI*** | **none -> AI*** | **none -> AI*** | . | **none -> AI*** |
| deploy | none | **tool* -> AI*** | tool* | **none -> AI (m)** | **none -> AI* (m)** | **none -> AI*** |
| design | **tool* -> self** | none | **AI* -> none** | none | none | **AI* -> none** |
| develop | **tool* (m) -> none** | **none -> self** | none | **self (m) -> self** | none | none |
| engineer | none | none | **AI* -> AI (m)** | none | none | **AI* -> AI (m)** |
| fix | none | none | none | none | self | none |
| implement | none | none | **AI (m) -> none** | none | none | **AI* (m) -> none** |
| learn | none | self | self | self | self | self |
| make | none | none | none | none | none | none |
| program | none | **tool* -> self** | . | **none -> self** | **none -> .** | . |
| prototype | **tool* (m) -> none** | self | self | self | none | self |
| ship | none | **tool* (m) -> self** | self | **none -> self** | none | self |
| write | none | AI* | AI* | AI* | AI (m) | AI* |

## 3. Nulo de configuração, verbos da manchete (p base -> p sem IH)

| Verbo | Polo | HN pre, wide | HN post, wide | HN 2025-26, wide | HN post, orig. | HN 2022-24, orig. | HN 2025-26, orig. |
|---|---|---|---|---|---|---|---|
| code | IA | 1.000 -> 1.000 | 0.000 -> 0.000 | 0.000 -> 0.005 | 0.000 -> 0.005 | 0.055 -> 0.050 | 0.005 -> 0.000 |
| write | IA | 1.000 -> 1.000 | 0.000 -> 0.000 | 0.005 -> 0.005 | 0.000 -> 0.000 | 0.080 -> 0.070 | 0.005 -> 0.000 |
| craft | IA | . -> . | 0.005 -> 0.000 | 0.000 -> 0.005 | 0.000 -> 0.000 | 1.000 -> 1.000 | 0.000 -> 0.005 |
| deploy | ferramenta | 1.000 -> 1.000 | 0.000 -> 0.010 | 0.000 -> 0.005 | 0.695 -> 0.105 | 1.000 -> 0.450 | 1.000 -> 0.175 |
| ship | ferramenta | 0.050 -> 1.000 | 0.015 -> 0.190 | 1.000 -> 0.605 | 0.650 -> 1.000 | 1.000 -> 1.000 | 1.000 -> 1.000 |
| configure | ferramenta | . -> . | 0.020 -> . | . -> . | 0.540 -> . | 1.000 -> . | . -> . |
| create | ferramenta | 0.150 -> 1.000 | 0.005 -> 0.015 | 0.010 -> 0.030 | 0.675 -> 0.085 | 1.000 -> 0.520 | 0.000 -> 0.020 |
| program | ferramenta | 1.000 -> 1.000 | 0.000 -> 0.270 | . -> . | 0.655 -> 1.000 | 1.000 -> . | . -> . |

## 4. Células que mudaram

- build, HN pre, wide: tool (m) -> none
- configure, HN post, wide: tool* (m) -> .
- configure, HN post, orig.: none -> .
- configure, HN 2022-24, orig.: none -> .
- create, HN post, wide: tool* -> AI*
- create, HN 2025-26, wide: tool* -> tool* (m)
- create, HN post, orig.: none -> AI (m)
- create, HN 2022-24, orig.: none -> AI* (m)
- debug, HN post, wide: none -> AI*
- debug, HN 2025-26, wide: none -> AI*
- debug, HN post, orig.: none -> AI*
- debug, HN 2025-26, orig.: none -> AI*
- deploy, HN post, wide: tool* -> AI*
- deploy, HN post, orig.: none -> AI (m)
- deploy, HN 2022-24, orig.: none -> AI* (m)
- deploy, HN 2025-26, orig.: none -> AI*
- design, HN pre, wide: tool* -> self
- design, HN 2025-26, wide: AI* -> none
- design, HN 2025-26, orig.: AI* -> none
- develop, HN pre, wide: tool* (m) -> none
- develop, HN post, wide: none -> self
- develop, HN post, orig.: self (m) -> self
- engineer, HN 2025-26, wide: AI* -> AI (m)
- engineer, HN 2025-26, orig.: AI* -> AI (m)
- implement, HN 2025-26, wide: AI (m) -> none
- implement, HN 2025-26, orig.: AI* (m) -> none
- program, HN post, wide: tool* -> self
- program, HN post, orig.: none -> self
- program, HN 2022-24, orig.: none -> .
- prototype, HN pre, wide: tool* (m) -> none
- ship, HN post, wide: tool* (m) -> self
- ship, HN post, orig.: none -> self
