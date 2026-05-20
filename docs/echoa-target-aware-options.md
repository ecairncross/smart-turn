# Echoa Target-Aware Smart Turn Options

This fork was created to investigate whether Echoa should modify Smart Turn
itself, rather than only adding target-aware logic around Pipecat turn
management.

## Current Upstream Shape

Smart Turn v3.2 is a small audio-native endpoint classifier:

- Training entry point: `train.py`
- Inference entry point: `inference.py`
- Model backbone: `openai/whisper-tiny` encoder only
- Audio input: 16 kHz mono PCM, truncated/padded to 8 seconds
- Feature input to ONNX: `input_features` shaped `(batch, 80, 800)`
- Output: one sigmoid probability, thresholded at `0.5`
- Dataset labels: `endpoint_bool`, plus metadata such as `language`,
  `midfiller`, `endfiller`, and `dataset`

The current public dataset schema does not carry a reference phrase or target
text. Some Hugging Face dataset pages expose `spoken_text`, but it is often
null, and the training code ignores it.

Pipecat bundles the exported ONNX model and calls it through
`LocalSmartTurnAnalyzerV3`. Echoa can pass a replacement ONNX path only if the
model keeps the same single-input/single-output ONNX contract.

## Echoa Problem

Echoa has a stronger prior than generic conversational turn detection:

- The current lesson item has an expected answer.
- A learner may pause mid-recitation.
- Generic Smart Turn may hear a prosodically complete fragment.
- Echoa still needs to know whether enough of the target phrase has arrived.

Example: a learner says "Einen Tisch" while the expected answer is
"Einen Tisch drinnen, bitte". Generic endpointing can reasonably call the
audio complete; Echoa should usually wait.

## Option 0: Threshold and Policy Calibration

Keep the model untouched and change how Echoa interprets it:

```text
probability_complete, silence_duration, expected_coverage -> close_or_wait
```

This can include:

- raising the completion threshold in lesson-drill mode
- using different thresholds for short vs long expected answers
- requiring stronger probability before closing when expected coverage is low
- treating learner help/meta requests as immediate close cases

Benefits:

- Fastest experiment.
- No model export or training pipeline changes.
- Uses the probability Smart Turn already emits.

Limits:

- A threshold cannot make Smart Turn truly target-aware.
- It can reduce obvious premature closes, but it will also create false waits.
- It still needs an Echoa-side policy layer.

Best use:

- First baseline in an evaluation harness.

## Option 1: Same Model Contract, Echoa-Specific Fine Tune

Keep the ONNX signature unchanged:

```text
input_features -> probability_complete
```

Add Echoa-specific training samples where learner recitations are labelled
against the product behavior we want:

- full expected phrase: complete
- phrase prefix followed by continuation prosody: incomplete
- phrase prefix with final prosody and no continuation: still usually
  incomplete for lesson-drill mode
- learner asks a question or gives up: complete, so the tutor can respond

Benefits:

- Easiest Pipecat integration. Echoa can pass the new ONNX file as
  `smart_turn_model_path`.
- No custom ONNX runtime path.
- Lowest engineering blast radius.

Limits:

- The model still cannot know the actual expected phrase at inference time.
- It can only learn a general "language-drill recitation" distribution.
- It will not distinguish 2/3 words from 2/7 words unless that is audible.

Best use:

- Baseline experiment before adding context inputs.

## Option 2: Numeric Context Conditioning

Add a second model input with compact target metadata:

```text
input_features, context_features -> probability_complete
```

Candidate context features:

- expected word count
- transcript word count when available
- approximate expected coverage when available
- expected segment count
- current drill mode, e.g. free conversation vs lesson recitation
- expected phrase duration from teacher/demo TTS
- language id

Training change:

- Extend `OnDemandSmartTurnDataset` to return `context_features`.
- Extend `SmartTurnDataCollator`.
- Concatenate a projected context vector with the pooled audio embedding before
  the classifier.
- Export ONNX with both inputs.

Integration change:

- Pipecat's bundled `LocalSmartTurnAnalyzerV3` will not work unchanged.
- Echoa needs a custom analyzer/turn strategy that feeds context into ONNX.

Benefits:

- Much simpler than full text conditioning.
- Directly captures "expected is 7 words and only 2 arrived".
- Can start with synthetic/context labels without building a text encoder.

Limits:

- Requires custom integration code.
- Needs transcript-derived features for strongest behavior, which arrive after
  STT finalization, not at the first VAD stop.

Best use:

- First serious fork if wrapper-level gating is not enough.

## Option 3: Text-Conditioned Model

Add target text as an explicit model input:

```text
input_features, target_input_ids, target_attention_mask -> probability_complete
```

Architecture options:

- encode target phrase with a small text encoder and concatenate pooled text
  embedding with pooled audio embedding
- use a frozen multilingual text encoder at first
- later add cross-attention between audio hidden states and target tokens

Training data required:

- audio of the learner turn
- expected phrase text
- label for whether the turn should close in this target context

Benefits:

- Most semantically direct.
- Lets the model learn that "Einen Tisch" can be complete for one item and
  incomplete for another.

Limits:

- Highest model and export complexity.
- ONNX signature changes substantially.
- Existing Smart Turn datasets are not enough.
- Needs careful multilingual tokenization and data balancing.

Best use:

- Research path after numeric conditioning proves the value of target context.

## Option 4: Reference-Audio Conditioning

Condition on the expected phrase audio instead of text:

```text
learner_input_features, reference_input_features -> probability_complete
```

Echoa already has teacher/demo audio for expected answers. This would compare
learner turn audio with the expected phrase audio representation.

Benefits:

- Avoids text tokenizer complexity.
- Aligns with Smart Turn's audio-native philosophy.
- Could use the same Whisper encoder for both branches.

Limits:

- More expensive inference unless reference embeddings are cached.
- Learner pronunciation and TTS reference audio differ substantially.
- This starts looking like pronunciation/alignment, not just endpointing.

Best use:

- Longer-term experiment if we want target completion without relying on STT.

## Option 5: Smart Turn Plus Target-Aware Stop Strategy

Do not change the ONNX model first. Fork or wrap the Pipecat stop strategy:

1. Smart Turn runs at VAD pause.
2. The strategy waits for/folds in STT final text.
3. If Smart Turn says complete but expected coverage is clearly partial, keep
   the turn open up to a bounded cap.
4. If the learner asks a meta-question or gives up, close immediately.

Benefits:

- Fastest path to product control.
- Uses Echoa's existing expected-answer coverage code.
- Easy to evaluate with real Echoa traces.

Limits:

- This is not "Smart Turn the model"; it is a target-aware policy layer.
- Still relies on STT quality and timing.

Best use:

- Production bridge and benchmark generator for a future model fork.

## Recommended Sequence

1. Build an Echoa trace dataset and evaluator:
   - expected answer
   - raw audio clip
   - STT transcript/finals
   - Smart Turn probability
   - expected coverage
   - desired close/wait label

2. Run Option 0 threshold/policy calibration against that evaluator.

3. Implement Option 5 as the benchmarkable control policy.

4. Fine-tune same-contract Smart Turn with Echoa recitation examples
   (Option 1). This can drop into Pipecat with `smart_turn_model_path`.

5. If Option 1 cannot distinguish target length/coverage well enough, build
   numeric context conditioning (Option 2).

6. Keep full text or reference-audio conditioning as later research.

## Immediate Code Touchpoints

Same-contract fine tune:

- `train.py::SmartTurnV3Model`
- `train.py::OnDemandSmartTurnDataset`
- `train.py::CONFIG`
- `inference.py::predict_endpoint`

Numeric conditioning:

- `SmartTurnV3Model.forward(input_features, context_features, labels=None)`
- `OnDemandSmartTurnDataset.__getitem__`
- `SmartTurnDataCollator.__call__`
- `export_to_onnx_fp32`
- `benchmark.run_accuracy`
- Echoa custom analyzer to feed the extra ONNX input

Text conditioning:

- all numeric conditioning touchpoints
- tokenizer/model dependency
- ONNX export of text inputs
- dataset schema with `expected_text`

Evaluation harness:

- script to score WAV clips with a selected ONNX model
- parser for Echoa review/raw logs to attach expected text and STT finals
- CSV output with probability, threshold decision, coverage, and candidate policy
  decision
- optional LLM review labels for close/wait ground truth
- confusion matrix by lesson item, phrase length, language, and help/meta turns

Current script:

```powershell
C:\Users\ecair\SlipperSolutions\echoa\voice\.venv\Scripts\python.exe `
  experiments\evaluate_echoa_traces.py `
  --events-jsonl C:\Users\ecair\SlipperSolutions\echoa\voice\logs\user_38Vuw6z1vXQ7asXEImyUHscWfKw\L1_20260507-072303_events.jsonl `
  --audio-dir C:\Users\ecair\SlipperSolutions\echoa\voice\logs\user_38Vuw6z1vXQ7asXEImyUHscWfKw\audio\L1_20260507-072305 `
  --out outputs\echoa_l1_20260507_eval.csv
```

Heuristic-only L1 2026-05-07 probe:

- 25 turns scored
- 0 missing audio files
- 0 audio errors
- logged Smart Turn vs heuristic target label:
  `{'tp_close': 21, 'tn_wait': 1, 'fp_close': 1, 'fn_wait': 2, 'unknown': 0}`
- re-scored ONNX vs heuristic target label:
  `{'tp_close': 21, 'tn_wait': 0, 'fp_close': 2, 'fn_wait': 2, 'unknown': 0}`
- target gate vs heuristic target label:
  `{'tp_close': 21, 'tn_wait': 2, 'fp_close': 0, 'fn_wait': 2, 'unknown': 0}`

The first obvious close-vs-wait candidates are:

- `turn_012`: "Einen Tisch für zwei," vs
  "Einen Tisch für zwei, bitte"
- `turn_020`: "Gut, danke. Die Karte," vs
  "Gut, danke. Ich möchte die Karte, bitte"

This heuristic result is useful for candidate generation, but it is not a
clean accuracy claim because the target gate and heuristic label use similar
features.

LLM-reviewed A/B flow:

```powershell
C:\Users\ecair\SlipperSolutions\echoa\voice\.venv\Scripts\python.exe `
  experiments\ab_test_echoa_traces.py `
  --logs-root C:\Users\ecair\SlipperSolutions\echoa\voice\logs\user_38Vuw6z1vXQ7asXEImyUHscWfKw `
  --pattern L1_20260507-072303_events.jsonl `
  --out-dir outputs\ab_l1_20260507_prep `
  --max-traces 1 `
  --write-turns

C:\Users\ecair\SlipperSolutions\echoa\voice\.venv\Scripts\python.exe `
  experiments\llm_review_turns.py `
  --turns-csv outputs\ab_l1_20260507_prep\turns.csv `
  --out outputs\ab_l1_20260507_llm_labels.jsonl `
  --provider anthropic `
  --dotenv C:\Users\ecair\SlipperSolutions\echoa\voice\.env `
  --batch-size 25

C:\Users\ecair\SlipperSolutions\echoa\voice\.venv\Scripts\python.exe `
  experiments\ab_test_echoa_traces.py `
  --logs-root C:\Users\ecair\SlipperSolutions\echoa\voice\logs\user_38Vuw6z1vXQ7asXEImyUHscWfKw `
  --pattern L1_20260507-072303_events.jsonl `
  --out-dir outputs\ab_l1_20260507_llm_v2 `
  --max-traces 1 `
  --write-turns `
  --labels outputs\ab_l1_20260507_llm_labels.jsonl
```

LLM-reviewed L1 2026-05-07 result:

- labels: 25/25 turns reviewed by `claude-sonnet-4-5-20250929`
- baseline Smart Turn vs LLM labels:
  `{'tp_close': 22, 'tn_wait': 0, 'fp_close': 1, 'fn_wait': 2, 'unknown': 0}`
- target-aware policy v2 vs LLM labels:
  `{'tp_close': 24, 'tn_wait': 1, 'fp_close': 0, 'fn_wait': 0, 'unknown': 0}`
- baseline accuracy: `0.88`
- target-aware policy v2 accuracy: `1.00`

Helpful target-aware flips:

- `turn_004`: Smart Turn waited on "Einen Tisch," but the transcript fully
  covered "einen Tisch", so policy v2 closes.
- `turn_009`: Smart Turn waited on "Die Karte" but the transcript fully
  covered "die Karte", so policy v2 closes.
- `turn_012`: Smart Turn closed on "Einen Tisch für zwei," but the expected
  phrase still needed "bitte", so policy v2 waits.

The LLM marked `turn_020` ("Gut, danke. Die Karte,") as close, not wait:
it is a complete alternate attempt that the tutor should assess. That changed
the candidate policy from "low coverage means wait" to the stricter rule:
wait only for clear prefix continuations, and otherwise let complete attempts
close.

Recent-batch LLM-reviewed result:

Command shape:

```powershell
C:\Users\ecair\SlipperSolutions\echoa\voice\.venv\Scripts\python.exe `
  experiments\ab_test_echoa_traces.py `
  --logs-root C:\Users\ecair\SlipperSolutions\echoa\voice\logs\user_38Vuw6z1vXQ7asXEImyUHscWfKw `
  --pattern L1_*_events.jsonl `
  --out-dir outputs\ab_recent3_llm `
  --max-traces 3 `
  --write-turns `
  --labels outputs\ab_recent3_llm_labels.jsonl
```

Only two of the latest three matching traces had usable `turn_latency` rows,
for 28 reviewed turns total:

- labels: 28/28 turns reviewed by `claude-sonnet-4-5-20250929`
- baseline Smart Turn vs LLM labels:
  `{'tp_close': 23, 'tn_wait': 1, 'fp_close': 1, 'fn_wait': 3, 'unknown': 0}`
- target-aware policy v2 vs LLM labels:
  `{'tp_close': 25, 'tn_wait': 2, 'fp_close': 0, 'fn_wait': 1, 'unknown': 0}`
- baseline accuracy: `0.8571`
- target-aware policy v2 accuracy: `0.9643`

Helpful flips in that batch:

- `L1_20260508-114638 turn_010`: Smart Turn waited on "Die Karte,"
  but the transcript fully covered "die Karte", so policy v2 closes.
- `L1_20260508-114638 turn_013`: Smart Turn waited on
  "Einen Tisch für zwei, bitte." despite full coverage, so policy v2 closes.
- `L1_20260508-114638 turn_015`: Smart Turn closed on "Einen Tisch,"
  while the expected phrase was "Einen Tisch drinnen, bitte", so policy v2
  waits.

Scaled L1/L2 LLM-reviewed result:

```powershell
C:\Users\ecair\SlipperSolutions\echoa\voice\.venv\Scripts\python.exe `
  experiments\ab_test_echoa_traces.py `
  --logs-root C:\Users\ecair\SlipperSolutions\echoa\voice\logs\user_38Vuw6z1vXQ7asXEImyUHscWfKw `
  --pattern "L[12]_*_events.jsonl" `
  --out-dir outputs\ab_recent12_l1_l2_llm `
  --max-traces 12 `
  --write-turns `
  --labels outputs\ab_recent12_l1_l2_llm_labels.jsonl
```

Nine usable recent traces had `turn_latency` rows, for 103 reviewed turns:

- labels: 103/103 turns reviewed by `claude-sonnet-4-5-20250929`
- baseline Smart Turn vs LLM labels:
  `{'tp_close': 89, 'tn_wait': 1, 'fp_close': 5, 'fn_wait': 7, 'unknown': 0}`
- target-aware policy v2 vs LLM labels:
  `{'tp_close': 93, 'tn_wait': 4, 'fp_close': 2, 'fn_wait': 3, 'unknown': 0}`
- baseline accuracy: `0.8824`
- target-aware policy v2 accuracy: `0.9510`
- helpful flips: `7`
- harmful flips: `0`

One caution: single-pass LLM labels are not perfectly stable. In a one-trace
review, `turn_020` ("Gut, danke. Die Karte,") was labelled close; in the
larger batch, the same shape was labelled wait. Runtime policy should therefore
stay conservative: wait only on strict target prefixes, and close non-prefix
alternate attempts so the tutor can assess them.
