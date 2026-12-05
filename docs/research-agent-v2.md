# V2: bounded experiment decisions, hybrid retrieval and verified case synthesis

The opt-in paths below preserve the original research CLI and don't require the upstream Foam-Agent runtime. Build the standalone image as in [the setup guide](research-standalone.md). Use the full image and locally available Qwen weights for retrieval; iteration itself can run on the core image.

- **Iterate:** python src/research_agent_cli.py iterate --config examples/research/taylor_green.json --output /research/followup --strategy rules --cell-updates 100000 --rounds 2
- **Model planning:** the default model strategy requests one DeepSeek design in each requested round with at least one feasible action. The model can stop when evidence is insufficient. Failed or rejected model decisions halt the run. The rules and fixed strategies are explicit baselines; fixed only reduces the time step. The original adaptive gate remains internal for replaying historical experiments.
- **Retrieve:** python src/research_agent_cli.py retrieve --query "封闭溃坝、两相自由液面" --profile closed_dam --mode hybrid-gated
- **Use hybrid retrieval from the tutorial CLI:** add --retrieval hybrid when drafting. The approved draft records this selection for confirmed execution. The old retrieval route remains the default. Ordinary template execution still requires review.
- **Design a complete declarative case:** python src/research_agent_cli.py design-case --question /research/heat.txt --plan /research/heat-plan.json
- **Verify and run the case:** python src/research_agent_cli.py execute-case --question /research/heat.txt --plan /research/heat-plan.json --output /research/heat-run --case-library /research/case-library
- **Recall published cases:** pass --case-library /research/case-library to retrieve. The first lookup writes an incremental heat or periodic-scalar vector cache derived from integrity-checked manifests; subsequent lookups refresh it when their membership changes. Similar results are suggestions, never permission to apply a different setup.

## Interpretation and limits

Iteration currently supports the 2D periodic icoFoam workflow. The model chooses a typed action; the tool registry validates arguments and executes OpenFOAM, comparison and report steps. Cell updates (number of cells times time steps) are an explicit compute proxy; each attempted distinct run, including probes, consumes budget. Model calls are capped separately. iteration.json records each decision, probe, model usage, tool timing, selected output and evidence. Its reported differences are measured sensitivities, not errors against an oracle. Benchmark scoring against an analytic solution or independent reference should be done outside the decision loop.

The synthesis branch currently accepts only independently parsed heat and periodic scalar families. The model produces an entire declarative problem configuration with its discretization choices; the Harness builds the filesystem layout and runs only known native OpenFOAM tools and checked solver templates. It cannot run model-provided shell scripts or freely change physics. Planning and execution are distinct commands: run the second in a network-disabled, resource-limited Docker container without API keys. Entry promotion uses the existing analytic admission check. Neither a failed run nor a changed physical configuration can become a verified case via this branch.

Hybrid retrieval fuses BM25 and Qwen/FAISS ranks using reciprocal rank fusion. It distinguishes a reviewed adapter (for the supported closed-dam variant), numerical settings that can be borrowed, and unavailable or incompatible tutorials. Neither ranking nor a model-generated solver name overrides original-question checks. A learned cross-encoder and support for arbitrary new PDEs are outside this increment.

## Native tutorial studies without a candidate menu

Use the full or core standalone image, with DeepSeek configured. Example inside the OpenFOAM container:

    python src/research_agent_cli.py native-study --tutorial R01 --output /research/cavity-study --rounds 5 --cell-updates 500000 --planning evidence

R01–R05 are the source-locked cavity, flange, pitzDaily scalar transport, shock tube, and dam break tutorial cases. This command does not load the benchmark scripts or prepare scoring references. The first solve uses the known initial settings; for later experiments the default evidence planner states what is known, what is missing, a hypothesis, and how to interpret the result. It chooses an earlier completed run to compare against and proposes numerical settings directly. The runner checks that an isolated study changes only one setting relative to that run; if two or more settings change, the result must be marked joint. The model may finish early. A separate delivery decision selects an accepted run using verified pair IDs, or explicitly reports insufficient evidence. The --planning config-only option keeps the direct setting-only policy as a comparison. The executor checks the grid/time-scheme capabilities of the tutorial, the user budget, and distinct configurations. A rejected plan can be retried once; all attempts and prior results are saved. The optional final-time-factor controls the target time-step reduction in the last round without changing the physical end time. It can be omitted for a study with no prescribed final step size. OpenFOAM calculates all reported fields; the model only proposes settings.

For the evidence-led policy, the runner compares all pairs of accepted rounds on common control volumes and labels single-factor versus joint changes. This includes earlier results even when they were not the planning comparison target. DeepSeek decides whether to request more experiments separately from which existing result to deliver. Python checks the selected round and measured pair IDs; it does not choose the latest or finest round by default. The delivery report retains every accepted round.

To review an existing completed native study without running OpenFOAM again, mount the archive read-only and choose a separate writable output directory:

    python src/research_agent_cli.py review-delivery --archive /archive --output /research/review

The replay checks case inputs, terminal fields and solver completion against the saved records. Neither the live selector nor this read-only review receives a high-resolution scoring reference.

For retrospective benchmarks, add --allow-earlier-steps to consider all accepted rounds, even when the archived study required a particular final time step. This only changes review eligibility, never the archived settings or results.

Previously attempted configurations are excluded from the diagnostic proposal schema as well as checked by Python. If the bounded retry is exhausted but earlier runs passed, the evidence-led study remains incomplete and starts a separate delivery review. No additional solve is performed by that review. Archived incomplete studies can also be reviewed read-only after their finished rounds are reverified. Any explicit final-step constraint still applies unless waived for a retrospective review.
