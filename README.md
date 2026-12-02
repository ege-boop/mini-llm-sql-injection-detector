# Mini-LLM SQL Injection Detector

[![tests](https://github.com/ege-boop/mini-llm-sql-injection-detector/actions/workflows/tests.yml/badge.svg)](https://github.com/ege-boop/mini-llm-sql-injection-detector/actions)

A small GPT **written from scratch in PyTorch** (attention head, transformer block, training loop, sampling) and trained character by character on SQL injection payloads. Its next-character predictions are then reused as an **anomaly detector**: a model that only ever saw attacks finds attacks unsurprising and ordinary input surprising.

**Stack:** Python, PyTorch, pandas, matplotlib, pytest

## Key results

| | |
|---|---|
| Model | 3 layers, 4 heads, 64-dim embeddings, **163.5K parameters**, context of 32 characters |
| Language modelling (validation) | uniform guess 4.533 nats/char, bigram 2.007, **mini-GPT 0.620** (perplexity 1.86 vs. 93 for uniform) |
| Detector AUC vs. legitimate SQL (hard negatives) | **0.964**, against **0.701** for string length alone |
| Detector AUC vs. form input (easy negatives) | 0.992 |
| Unseen attack family (`boolean`, never trained on) | AUC 0.9965 vs. benign SQL; **96.8% recall at 1% false positives** |
| Two-model detector (attack LM vs. benign LM) | check AUC 0.998 on 500 held-back rows per pool |

## What's in the notebook

1. **Tokenization and a baseline.** A 93-character vocabulary (vs. 9,115 whitespace-separated words, 3.4 characters per word, so 32 characters of context is only about 9 words), and a bigram model to beat.
2. **Attention and the Mini-GPT.** Causal masked attention, scaled by `1/sqrt(head_size)`. Unscaled scores have variance ~254 at `head_size=256` and saturate the softmax at 1.000, so gradients vanish; scaling brings the variance back to ~1. The full parameter count is derived by hand (token embeddings 5,952, position embeddings 2,048, 3 blocks of 49,792, layer norm 128, output head 6,045 = **163,549**) and asserted against the model.
3. **The model as a detector.** Score a string by its mean negative log-likelihood per character. Scored separately against legitimate SQL (hard) and form input (easy), because a detector that only learned "this is SQL" has not solved anything.
4. **Look inside.** Attention weights for one head, with a focus measure (entropy).
5. **A stronger detector.** One model on payloads, one on benign input, score = difference of their NLLs.

<p align="center">
  <img src="assets/training_curve.png" width="38%" alt="Training curve">
  <img src="assets/nll_distributions.png" width="58%" alt="NLL distributions for payloads, held-out family and benign input">
</p>

## Findings

- **It beats the dumb baseline by a lot.** Length alone separates payloads from legitimate SQL with AUC 0.701; the language model gets 0.964 (+0.264). Mean NLL: payloads 1.131, held-out family 0.934, legitimate SQL 4.079, form input 5.855 nats/char.
- **It is reading, not just confused.** Only 0.15% of characters in the benign input were out of vocabulary, so the score isn't an artifact of unreadable input.
- **It generalized to an unseen family here, but that is a single data point.** `boolean` payloads scored *better* than the trained families (AUC 0.9965 vs. 0.9641). They are long and repetitive, so a character model finds them very predictable; this should not be read as "works on any new technique". (In the companion project [DGA detection](https://github.com/ege-boop/dga-domain-detection), the same kind of held-out test failed badly for a family that looks like normal text.)
- **Deployable threshold (illustrative).** Choosing the NLL threshold at 1% false positives on legitimate SQL (2.333 nats/char) gives recall 89.2% on trained families and 96.8% on the held-out family. 1% would still block about 100,000 legitimate queries per day at 10 million queries/day, which a real security team would not accept.
- **Attention head (layer 1, head 3).** On the probe `1 or exp  (  ~  (  selec`, the last character attends mostly to earlier letters of the same word (`s` 0.44, `l` 0.29). Attention entropy is 1.57 of a possible 3.18 nats, so the head is fairly focused. This is consistent with a copy-the-start-of-the-word pattern, but one probe on a tiny model proves nothing.

<p align="center"><img src="assets/attention_head.png" width="45%" alt="Attention matrix for one head"></p>

## Limitations

- The threshold is chosen and evaluated on the same 400 legitimate queries, so the 1% false-positive rate is in-sample.
- Part E's check AUC (0.998) uses rows from the same pools the models trained on, so it is optimistic compared with real traffic.
- One held-out family, one training run, no confidence intervals.
- Character-level, 32-character context: long injections are scored in separate windows, and long-range syntax (a bracket opened early and closed late) cannot be learned.
- Trained on public payload data; it is a learning project, not a production WAF.

## Responsible use

A model that imitates attack payloads is dual-use, but it is trained on a public dataset, is tiny, and its outputs are strings that already exist in public payload lists. The detection side is the point of this project; no exploit capability beyond what the source data already contains is added.

## Project structure

```
minigpt_sqli_detector.ipynb   the full project, with outputs saved (readable on GitHub)
sqli_utils.py                 corpus builder, train/val split, ROC-AUC
tests/test_utils.py           unit tests (AUC checked against scikit-learn; no data or GPU needed)
data/                         put the data files here (not tracked, see below)
```

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest                        # unit tests
jupyter notebook minigpt_sqli_detector.ipynb
```

Training takes about 100 seconds on a GPU for the main model and a few minutes on a CPU.

## Data

The data files are course material built from a public dataset of real-world attack strings, so they are **not** included here. Place these in `data/`:

- `payload_pool.csv`: columns `query`, `family`
- `benign_pool.csv`: columns `query`, `is_sql`

The saved outputs in the notebook come from the original run on the course's corpus sample (6,000 payloads, 701,630 characters). Re-running on your own data gives similar but not identical numbers, because the sampling differs.

## References

- Karpathy, *Let's build GPT: from scratch, in code, spelled out* (the architecture this follows).
- Vaswani et al., 2017. *Attention Is All You Need*.

## License

MIT, see [LICENSE](LICENSE).
