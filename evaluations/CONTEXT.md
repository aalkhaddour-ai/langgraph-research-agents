# Measuring what fits in a model request

[Context pressure](context_pressure.py) runs both agents' request builders offline. It captures the serialized evidence just before dispatch. It uses no API key, search, generated answer or answer key. The [independent workflow protocol](PROTOCOL.md) runs separately.

## Reproduce the comparison

Start at the repository root with the review dependencies installed. Run the offline suite first. Choose a new output directory for each experiment.

```sh
set -eu
python -m unittest discover -s tests
mkdir -p results
study=$(mktemp -d results/context.XXXXXXXX)
profiles="default adaptive-60k 16k 50k 60k 96k"
for profile in $profiles
do
    python -m evaluations.context_pressure record "$study/$profile" --profile "$profile"
done
for profile in $profiles
do
    python -m evaluations.context_pressure score "$study/$profile" > "$study/$profile/metrics.json"
done
printf '%s\n' "$study"
```

Each process starts fresh. The index records the resolved configuration, runtime and study digests, and a digest of every input and output. Scoring checks the seal and reconstructs the inputs. Compare the input digests before comparing profiles. The optional `preloaded` profile diagnoses older code that depended on a process having already loaded a vocabulary.

## Interpret the results

The original ten designs cover small and large inputs, unequal sources, multiple readings, disagreement, duplicates and a later correction. Three additional designs beginning with `overflow_` deliberately exceed the default ceiling. Report the two groups separately. Each design has four seeded histories with varied language and order, two agents, and two views per agent. That gives 160 original views and 48 overflow views. The two views are the evidence passed to the LLM director or Code researcher and the evidence passed to final selection.

- `complete` means every distinct active source's interior reference is visible. `all_text` requires each distinct text in full.
- Sum `lines_visible` and divide by the sum of `lines` for line coverage. This weights longer readings more heavily. Repeated identical lines within a source count once.
- `attributed` counts active observation IDs paired with their own file reference, even if another observation supplies the identical text. `stale` detects unexpected IDs or a superseded reference.
- `tokens` measures the evidence field alone. A higher ceiling can admit more content and cost more. Neither a fixed ceiling nor an adaptive allowance pads a short request.

The study disables model-based passage selection to isolate allocation. An interior reference can survive even if important surrounding text is absent. Conversely, an omitted reference may still be retrievable on a subsequent turn. These measurements establish evidence visibility. Live answer quality, total billed tokens and response latency require a separate study.

See [Evidence context](../docs/experiments.md#evidence-context) for configuration and usage records.
