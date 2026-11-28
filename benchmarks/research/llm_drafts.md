# Model draft evaluation

Each question gets one DeepSeek request, with the same 700 completion-token cap and no retries. Expected outputs and reference answers are never sent. This evaluates the model draft and review path, not OpenFOAM tutorial selection.

- `llm_draft_v1.json` is a 16-question pilot: four complete, four incomplete, four contradictory, and four unsupported.
- `llm_complete_v1.json` is a separate set: ten complete questions with analytic solutions and ten without a matched analytic solution. A complete question can require a capability the current draft-to-solver route does not cover.
- A first draft is correct for a supported question if the gold fields match, the draft leaves no unresolved condition, and preflight accepts. Field fixes count distinct replacements or removals, not user time. Whitespace changes to math expressions are ignored; general algebraic equivalence is not assumed.
- For faulty problems, score the explicit issue and whether the draft invents or chooses a value. Test the guard separately without launching a solver. A generic format rejection does not establish semantic detection.

Run `scripts/benchmark_llm_drafts.py --output ...` and `scripts/benchmark_llm_complete.py --output ...` in the research environment with configured DeepSeek credentials. These commands use the model API. The replay scripts `scripts/replay_llm_drafts.py --run ...` and `scripts/replay_llm_complete.py --run ...` can run in a networkless container against the saved runs. Their edits target captured responses. The complete-set replay refuses non-format changes, then compares terminal fields to closed forms or independently refined Fourier-vorticity fields. Broader-scope cases receive no numerical error score.
