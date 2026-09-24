# Data notices

These files are task identifiers and frozen environment-replay derivatives
prepared for ActFirst-OPD. Copyright and attribution belonging to the benchmark
authors and trajectory donors are retained; this notice does not relicense
third-party material.

| Source | Included contribution | Upstream license/notice |
| --- | --- | --- |
| [ALFWorld](https://github.com/alfworld/alfworld) | Game identifiers, action sequences, and text observations | MIT; copyright 2020 Mohit Shridhar and others; see `licenses/ALFWorld-MIT.txt`. |
| [WebShop](https://github.com/princeton-nlp/WebShop) | Session identifiers, task instructions, and replay observations | MIT; copyright 2023 Princeton Natural Language Processing; see `licenses/WebShop-MIT.txt`. Product text retains its original rights. |
| [ScienceWorld](https://github.com/allenai/ScienceWorld) | Task/variation identifiers, official gold actions, and replay states | Apache-2.0; copyright 2022 Cognitive AI Lab and Allen Institute for Artificial Intelligence; see `licenses/ScienceWorld-Apache-2.0.txt`. |
| [ETO expert trajectories](https://huggingface.co/datasets/agent-eto/eto-sft-trajectory) | Candidate WebShop action sequences subsequently replayed and selected | Dataset card declares Apache-2.0; see `licenses/Apache-2.0.txt`. Authors: Yifan Song, Da Yin, Xiang Yue, Jie Huang, Sujian Li, and Bill Yuchen Lin. |
| [EEF WebShop expert trajectories](https://huggingface.co/datasets/lclan/webshop_expert_trajectories) | Candidate action sequences from the GPT-3.5/GPT-4 files | Dataset card declares Apache-2.0; see `licenses/Apache-2.0.txt`. |
| [AgentInstruct](https://huggingface.co/datasets/zai-org/AgentInstruct) | Selected candidate action sequences, identified by `expert_source` | The inspected dataset card and [AgentTuning repository](https://github.com/THUDM/AgentTuning) did not declare a data license. No Apache/MIT grant for this donor is asserted here. Original donor rationales and conversations are not included. |

The `expert_source` field and source counts in `manifest.json` distinguish
candidate origins. For WebShop, observations were collected by replaying the
selected actions in the benchmark; they are not copied donor conversations.
Additional candidate sources are the task-specialized teacher and local
training-goal solvers, as named in that metadata.

Modified-file notice: all exported JSONL files have compacted serialization and
portable benchmark identifiers. Machine-specific paths and internal solver/run
metadata were removed. ScienceWorld's empty `targe` field was renamed `target`.
Observation/action/state values and task order were preserved. Source-file
checksums and asset metadata are recorded in [manifest.json](manifest.json).

The gzip archives are ordinary Git files. Expanded references and generated
byte-offset indexes are local build products and should not be committed.
