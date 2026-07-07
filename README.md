# Curated evaluation subset

The public subset contains 20 annotated social-engineering cases selected from
the project dataset. It is balanced across four attack-chain outcomes:

| Attack-chain class | Cases |
| --- | ---: |
| Intelligence reconnaissance | 5 |
| Credential takeover | 5 |
| Transaction fraud | 5 |
| Penetration/execution | 5 |

The subset contains 123 attack-chain steps in total (3–11 per case, mean
6.15), spans email, onsite, phone, and web channels, and covers seven modeled
techniques. `case_index.csv` maps case IDs to labels and summary attributes;
`selection_coverage.json` records the selection coverage.

Each `cases/case*/` directory includes:

- `case_analysis.json`: normalized case-level entities and attributes.
- `case_analysis_attack_chain.csv`: ordered social-engineering attack steps.
- `case_analysis_business_chain.csv`: corresponding organizational workflow.

Intermediate parser/rewriter artifacts, duplicate representations, embeddings,
and database metadata are excluded because they are not required at runtime.

The cases describe security incidents and may contain references to malicious
behavior. Use them only for defensive research and controlled evaluation.
