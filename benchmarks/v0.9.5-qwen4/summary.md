| Workload | Cold load (ms) | TTFT (ms) | Prefill tok/s | Decode tok/s | mean_k | Output hash |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| Code Generation | — | 80.75726599999999 | — | 111.61218323559103 | 3.4133333333333336 | f333d6fae07ba00b |
| JSON Schema / Tool Calling | — | 60.845591999999996 | — | 107.57891099169476 | 3.324675324675325 | dadf4f8c27ad1984 |
| Math & Reasoning [high] | — | 65.235651 | — | 164.79387890856984 | 5.019607843137255 | b4fe0965d8f38692 |
| Long-Form Prose [off] | — | 61.992049 | — | 73.00599016067466 | 1.7902097902097902 | 125692661f63e587 |
| Multi-Turn .bssd Prefix-Cache Hit | — | 60.028940000000006 | — | 126.88729696934148 | 3.9411764705882355 | 6419f41604ab3628 |
| Multi-Turn .bssd Prefix-Cache Hit (warm) | — | 78.615477 | — | 128.31887808423696 | — | 7459e24ab089cf1e |

- `bssd_warm_equals_cold`: **PASS**
