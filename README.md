# Hugging Face Transformers API Lab

Version-pinned **5.27.1** API study, interactive map, and a practical reproducible project.

[Original Kaggle notebook](https://www.kaggle.com/code/syedasimalishah/transformers-a-practical-api-deep-dive) · [Repository notebook](./transformers-a-practical-api-deep-dive.ipynb) · [Series hub](https://github.com/asimali004/ai-engineering-api-notebooks)

[![Hugging Face Transformers API tree — click to explore](api-tree-preview.svg)](https://asimali004.github.io/ai-engineering-api-notebooks/transformers.html)

**[Launch the interactive API map](https://asimali004.github.io/ai-engineering-api-notebooks/transformers.html)** — expand branches, search sections and inspect the learning tree.

Real CPU model/configuration tests use random weights or synthetic data. Architecture-, tokenizer-, processor-, distributed- and hardware-specific residuals remain in the inventory. 851 configuration round-trips and 133 tiny native model/head forwards; architecture-specific residual 5,792 not demonstrated.

The educational notebook is not a claim that every public, inherited, provider-specific, or architecture-specific API has been run. Follow demonstrated, fixture, reference and gated evidence separately.

## Project · Incident-priority classification with a tiny native BERT

Build a real CPU text classifier for three educational incident priorities: routine, degraded and critical. The project generates balanced synthetic ticket templates, trains a local WordLevel tokenizer and a small random-weight BERT classification head, then evaluates disjoint template groups. It saves and reloads a local checkpoint and offers a text prediction CLI.

This is **not** a production incident-management system. No pretrained weights, remote inference, API keys, accounts, or external ticket datasets are needed. The generated labels deliberately correspond to lexical cues, so a keyword comparator is an oracle-like teaching baseline. Never route a real incident autonomously using this model. Confidence is not calibrated.

**Flow:** synthetic tickets → group-disjoint split → native tokenizer → BERT logits/loss → CPU optimizer → confusion matrix → local checkpoint → inference.

### Setup and use

Use Python 3.12 in a fresh environment; the reference run used the CPU-only PyTorch 2.10.0+cpu wheel, Transformers 5.27.1 and Tokenizers 0.23.3. Install compatible free packages; no model weights are pulled. For Linux x86-64 (use a platform-appropriate CPU PyTorch installation on other systems):

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python project.py demo
python -m unittest -v
python project.py demo --save-dir incident-model
python project.py predict --model-dir incident-model "database unavailable" "planned inspection"
```

The save directory must not exist: the command refuses to overwrite an existing bundle. Offline flags and local-file-only model loading are enabled. Generated local checkpoints are not checked into the repository.

### Verified local results

Seed 23; 16 epochs; 45,651 trainable parameters; 144 training rows from three templates and 96 test rows from two disjoint templates. Training loss 1.108438 → 0.026595; training accuracy 100%; held-out accuracy 64/96 (66.67%); majority baseline 33.33%; generator cue comparator 100%. There were 32 held-out high-confidence errors (confidence ≥0.90).

The confusion matrix reveals template shift: despite perfect training-set fit, the classifier mislabels new sentence structures. The cue comparator scores perfectly on these generated labels by design; it is not independent evidence of real-world quality. The model is a learning demonstration, not a reliable classifier for unseen operational language. The six tests cover split integrity, balanced counts, tokenizer truncation and padding, decreasing loss, output contracts, rule abstention and local serialization. The CLI save/reload prediction path was separately exercised.

### Learning checkpoints

- Build a tokenizer without fetching a model from Hugging Face.
- Create `BertConfig` and `BertForSequenceClassification` from random initialization, then train with a native PyTorch optimizer.
- Read logits, softmax, confusion matrix and high-confidence errors instead of reporting training accuracy alone.
- Save a local bundle and reload it using the actual `save_pretrained` / `from_pretrained` APIs.


## Expand the native API learning tree

Click each branch to expand its actual notebook sections and selected API symbols. The map is a navigation aid rather than a complete API test ledger. For the visual explorer, open the hosted tree above; or download and open [api-tree.html](./api-tree.html) in a browser. This README uses GitHub-native expandable details (no JavaScript required).

<details>
<summary>Hugging Face Transformers</summary>

<details>
<summary>Environment and tokenization</summary>

<details>
<summary>Setup: fresh Kaggle CPU or local environment <small>(Notebook example; section 1)</small></summary>

<p>The teaching API is pinned to Transformers 5.27.1, Tokenizers 0.23.3 and Accelerate 1.16.0. The notebook reuses an existing compatible PyTorch (2.6 or later) rather than downloading or replacing a large Torch build. Reference execution: Python 3.12, CPU…</p>
<details>
<summary>API symbols in examples</summary>

<p>Selected imported or resolved library symbols appearing in source code; not a claim each is independently tested.</p>
<p><strong>set_seed</strong> <small>(Notebook example; section 1)</small> — transformers.set_seed appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>

</details>

<details>
<summary>Deterministic seed <small>(Notebook example; section 1)</small></summary>

<p>A seed controls random initialization; identical seeds may not guarantee reproducibility across devices and versions.</p>
<details>
<summary>API symbols in examples</summary>

<p>Selected imported or resolved library symbols appearing in source code; not a claim each is independently tested.</p>
<p><strong>set_seed</strong> <small>(Notebook example; section 1)</small> — transformers.set_seed appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>

</details>


</details>


</details>

<details>
<summary>Tokenization <small>(Notebook example; section 2)</small></summary>

<p>A tokenizer maps strings into vocabulary IDs. We construct an inspectable WordLevel vocabulary and explicit special tokens, not a trained subword tokenizer.</p>
<details>
<summary>Local vocabulary and tokenizer <small>(Notebook example; section 2)</small></summary>

<p>Use the low-level Tokenizers package to construct a vocabulary and post-processing rules, then expose it through the Transformers interface.</p>
<details>
<summary>API symbols in examples</summary>

<p>Selected imported or resolved library symbols appearing in source code; not a claim each is independently tested.</p>
<p><strong>Tokenizer</strong> <small>(Notebook example; section 2)</small> — tokenizers.Tokenizer appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>Whitespace</strong> <small>(Notebook example; section 2)</small> — tokenizers.pre_tokenizers.Whitespace appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>TemplateProcessing</strong> <small>(Notebook example; section 2)</small> — tokenizers.processors.TemplateProcessing appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>PreTrainedTokenizerFast</strong> <small>(Notebook example; section 2)</small> — transformers.PreTrainedTokenizerFast appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>WordLevel</strong> <small>(Notebook example; section 2)</small> — tokenizers.models.WordLevel appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>

</details>


</details>

<details>
<summary>Tokenize, convert, encode, decode <small>(Notebook example; section 2)</small></summary>

<p>Inspect each preprocessing stage before blaming the model for an unexpected result.</p>
<details>
<summary>API symbols in examples</summary>

<p>Selected imported or resolved library symbols appearing in source code; not a claim each is independently tested.</p>
<p><strong>tokenize</strong> <small>(Notebook example; section 2)</small> — transformers.PreTrainedTokenizerFast.tokenize appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>convert_tokens_to_ids</strong> <small>(Notebook example; section 2)</small> — transformers.PreTrainedTokenizerFast.convert_tokens_to_ids appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>encode</strong> <small>(Notebook example; section 2)</small> — transformers.PreTrainedTokenizerFast.encode appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>decode</strong> <small>(Notebook example; section 2)</small> — transformers.PreTrainedTokenizerFast.decode appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>convert_ids_to_tokens</strong> <small>(Notebook example; section 2)</small> — transformers.PreTrainedTokenizerFast.convert_ids_to_tokens appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>

</details>


</details>

<details>
<summary>Unknowns and additions <small>(Notebook example; section 2)</small></summary>

<p>Unknowns expose vocabulary limits. AddedToken helps preserve domain abbreviations. Model embeddings must be resized if tokens are added after constructing a model.</p>
<details>
<summary>API symbols in examples</summary>

<p>Selected imported or resolved library symbols appearing in source code; not a claim each is independently tested.</p>
<p><strong>add_tokens</strong> <small>(Notebook example; section 2)</small> — transformers.PreTrainedTokenizerFast.add_tokens appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>add_special_tokens</strong> <small>(Notebook example; section 2)</small> — transformers.PreTrainedTokenizerFast.add_special_tokens appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>convert_tokens_to_ids</strong> <small>(Notebook example; section 2)</small> — transformers.PreTrainedTokenizerFast.convert_tokens_to_ids appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>AddedToken</strong> <small>(Notebook example; section 2)</small> — transformers.AddedToken appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>unk_token_id</strong> <small>(Notebook example; section 2)</small> — transformers.PreTrainedTokenizerFast.unk_token_id appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>

</details>


</details>

<details>
<summary>BatchEncoding, masks and padding <small>(Notebook example; section 2)</small></summary>

<p>Attention masks separate usable tokens from padding, and must be supplied when batching sequences of variable length.</p>
<details>
<summary>API symbols in examples</summary>

<p>Selected imported or resolved library symbols appearing in source code; not a claim each is independently tested.</p>
<p><strong>PreTrainedTokenizerFast</strong> <small>(Notebook example; section 2)</small> — transformers.PreTrainedTokenizerFast appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>shape</strong> <small>(Notebook example; section 2)</small> — transformers.PreTrainedTokenizerFast.input_ids.shape appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>transformers.PreTrainedTokenizerFast.attention_mask.shape</strong> <small>(Notebook example; section 2)</small> — transformers.PreTrainedTokenizerFast.attention_mask.shape appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>

</details>


</details>

<details>
<summary>Truncation and fixed-size padding <small>(Notebook example; section 2)</small></summary>

<p>Tokenizer limits and model context limits need explicit agreement.</p>
<details>
<summary>API symbols in examples</summary>

<p>Selected imported or resolved library symbols appearing in source code; not a claim each is independently tested.</p>
<p><strong>PreTrainedTokenizerFast</strong> <small>(Notebook example; section 2)</small> — transformers.PreTrainedTokenizerFast appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>decode</strong> <small>(Notebook example; section 2)</small> — transformers.PreTrainedTokenizerFast.decode appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>shape</strong> <small>(Notebook example; section 2)</small> — transformers.PreTrainedTokenizerFast.input_ids.shape appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>sep_token_id</strong> <small>(Notebook example; section 2)</small> — transformers.PreTrainedTokenizerFast.sep_token_id appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>

</details>


</details>

<details>
<summary>Dynamic pad <small>(Notebook example; section 2)</small></summary>

<p>Pad only to the biggest sequence in a batch to avoid excess computation.</p>
<details>
<summary>API symbols in examples</summary>

<p>Selected imported or resolved library symbols appearing in source code; not a claim each is independently tested.</p>
<p><strong>pad</strong> <small>(Notebook example; section 2)</small> — transformers.PreTrainedTokenizerFast.pad appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>PreTrainedTokenizerFast</strong> <small>(Notebook example; section 2)</small> — transformers.PreTrainedTokenizerFast appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>pad_token_id</strong> <small>(Notebook example; section 2)</small> — transformers.PreTrainedTokenizerFast.pad_token_id appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>

</details>


</details>

<details>
<summary>Offsets and alignment <small>(Notebook example; section 2)</small></summary>

<p>Fast tokenizers expose character ranges and word alignment. Special tokens can have empty ranges and no word ID.</p>
<details>
<summary>API symbols in examples</summary>

<p>Selected imported or resolved library symbols appearing in source code; not a claim each is independently tested.</p>
<p><strong>PreTrainedTokenizerFast</strong> <small>(Notebook example; section 2)</small> — transformers.PreTrainedTokenizerFast appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>word_ids</strong> <small>(Notebook example; section 2)</small> — transformers.PreTrainedTokenizerFast.word_ids appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>char_to_token</strong> <small>(Notebook example; section 2)</small> — transformers.PreTrainedTokenizerFast.char_to_token appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>token_to_chars</strong> <small>(Notebook example; section 2)</small> — transformers.PreTrainedTokenizerFast.token_to_chars appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>

</details>


</details>

<details>
<summary>Pair encoding <small>(Notebook example; section 2)</small></summary>

<p>Our BERT-like template encodes the second text with segment ID 1.</p>
<details>
<summary>API symbols in examples</summary>

<p>Selected imported or resolved library symbols appearing in source code; not a claim each is independently tested.</p>
<p><strong>PreTrainedTokenizerFast</strong> <small>(Notebook example; section 2)</small> — transformers.PreTrainedTokenizerFast appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>input_ids</strong> <small>(Notebook example; section 2)</small> — transformers.PreTrainedTokenizerFast.input_ids appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>sep_token_id</strong> <small>(Notebook example; section 2)</small> — transformers.PreTrainedTokenizerFast.sep_token_id appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>

</details>


</details>

<details>
<summary>Device transfer, batch decode <small>(Notebook example; section 2)</small></summary>

<p>Move a BatchEncoding and decode a batch in one operation.</p>
<details>
<summary>API symbols in examples</summary>

<p>Selected imported or resolved library symbols appearing in source code; not a claim each is independently tested.</p>
<p><strong>to</strong> <small>(Notebook example; section 2)</small> — transformers.PreTrainedTokenizerFast.to appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>batch_decode</strong> <small>(Notebook example; section 2)</small> — transformers.PreTrainedTokenizerFast.batch_decode appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>type</strong> <small>(Notebook example; section 2)</small> — transformers.PreTrainedTokenizerFast.input_ids.device.type appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>

</details>


</details>

<details>
<summary>Save/load tokenizer <small>(Notebook example; section 2)</small></summary>

<p>AutoTokenizer reads saved local artifacts, avoiding remote downloads.</p>
<details>
<summary>API symbols in examples</summary>

<p>Selected imported or resolved library symbols appearing in source code; not a claim each is independently tested.</p>
<p><strong>save_pretrained</strong> <small>(Notebook example; section 2)</small> — transformers.PreTrainedTokenizerFast.save_pretrained appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>from_pretrained</strong> <small>(Notebook example; section 2)</small> — transformers.AutoTokenizer.from_pretrained appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>encode</strong> <small>(Notebook example; section 2)</small> — transformers.PreTrainedTokenizerFast.encode appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>

</details>


</details>

<details>
<summary>Chat template <small>(Notebook example; section 2)</small></summary>

<p>The same messages serialize differently for each checkpoint. This toy Jinja template studies formatting only.</p>
<details>
<summary>API symbols in examples</summary>

<p>Selected imported or resolved library symbols appearing in source code; not a claim each is independently tested.</p>
<p><strong>apply_chat_template</strong> <small>(Notebook example; section 2)</small> — transformers.PreTrainedTokenizerFast.apply_chat_template appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>chat_template</strong> <small>(Notebook example; section 2)</small> — transformers.PreTrainedTokenizerFast.chat_template appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>

</details>


</details>


</details>


</details>

<details>
<summary>Models, configuration and encoder tasks</summary>

<details>
<summary>Models and configurations <small>(Notebook example; section 3)</small></summary>

<p>Configuration defines shapes, not trained weights. Auto factories choose implementations from the config. Tiny architectures keep this guide runnable on CPU.</p>
<details>
<summary>BERT config and AutoModel <small>(Notebook example; section 3)</small></summary>

<p>Hidden dimension must be divisible by the number of attention heads.</p>
<details>
<summary>API symbols in examples</summary>

<p>Selected imported or resolved library symbols appearing in source code; not a claim each is independently tested.</p>
<p><strong>BertConfig</strong> <small>(Notebook example; section 3)</small> — transformers.BertConfig appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>from_config</strong> <small>(Notebook example; section 3)</small> — transformers.AutoModel.from_config appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>to_dict</strong> <small>(Notebook example; section 3)</small> — transformers.BertConfig.to_dict appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>pad_token_id</strong> <small>(Notebook example; section 3)</small> — transformers.PreTrainedTokenizerFast.pad_token_id appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>

</details>


</details>

<details>
<summary>Configuration I/O <small>(Notebook example; section 3)</small></summary>

<p>Config-only changes should be made before model construction; changing the config cannot reshape instantiated tensors.</p>
<details>
<summary>API symbols in examples</summary>

<p>Selected imported or resolved library symbols appearing in source code; not a claim each is independently tested.</p>
<p><strong>save_pretrained</strong> <small>(Notebook example; section 3)</small> — transformers.BertConfig.save_pretrained appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>from_pretrained</strong> <small>(Notebook example; section 3)</small> — transformers.AutoConfig.from_pretrained appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>hidden_size</strong> <small>(Notebook example; section 3)</small> — transformers.BertConfig.hidden_size appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>

</details>


</details>

<details>
<summary>Named output and hidden-state shapes <small>(Notebook example; section 3)</small></summary>

<p>Last hidden state contains per-token vectors; pooled output is architecture-specific.</p>
<details>
<summary>API symbols in examples</summary>

<p>Selected imported or resolved library symbols appearing in source code; not a claim each is independently tested.</p>
<p><strong>PreTrainedTokenizerFast</strong> <small>(Notebook example; section 3)</small> — transformers.PreTrainedTokenizerFast appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>hidden_size</strong> <small>(Notebook example; section 3)</small> — transformers.BertConfig.hidden_size appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>num_hidden_layers</strong> <small>(Notebook example; section 3)</small> — transformers.BertConfig.num_hidden_layers appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>shape</strong> <small>(Notebook example; section 3)</small> — transformers.PreTrainedTokenizerFast.input_ids.shape appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>

</details>


</details>

<details>
<summary>Classifier and checkpoint I/O <small>(Notebook example; section 3)</small></summary>

<p>Softmax maps raw scores onto a probability simplex. Random weights are not useful classification models.</p>
<details>
<summary>API symbols in examples</summary>

<p>Selected imported or resolved library symbols appearing in source code; not a claim each is independently tested.</p>
<p><strong>save_pretrained</strong> <small>(Notebook example; section 3)</small> — transformers.PreTrainedTokenizerFast.save_pretrained appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>from_config</strong> <small>(Notebook example; section 3)</small> — transformers.AutoModelForSequenceClassification.from_config appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>from_pretrained</strong> <small>(Notebook example; section 3)</small> — transformers.AutoModelForSequenceClassification.from_pretrained appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>

</details>


</details>

<details>
<summary>Embedding resize <small>(Notebook example; section 3)</small></summary>

<p>After vocabulary growth, resize input embeddings to make newly allocated IDs valid.</p>
<details>
<summary>API symbols in examples</summary>

<p>Selected imported or resolved library symbols appearing in source code; not a claim each is independently tested.</p>
<p><strong>add_tokens</strong> <small>(Notebook example; section 3)</small> — transformers.PreTrainedTokenizerFast.add_tokens appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>

</details>


</details>


</details>

<details>
<summary>Encoder task heads <small>(Notebook example; section 4)</small></summary>

<p>Head choice determines the target tensor, output shape and loss. These tasks share BERT&#x27;s encoder but are not interchangeable.</p>
<details>
<summary>Masked language modeling <small>(Notebook example; section 4)</small></summary>

<p>Use -100 for labels that should be excluded from loss.</p>
<details>
<summary>API symbols in examples</summary>

<p>Selected imported or resolved library symbols appearing in source code; not a claim each is independently tested.</p>
<p><strong>BertConfig</strong> <small>(Notebook example; section 4)</small> — transformers.BertConfig appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>PreTrainedTokenizerFast</strong> <small>(Notebook example; section 4)</small> — transformers.PreTrainedTokenizerFast appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>convert_tokens_to_ids</strong> <small>(Notebook example; section 4)</small> — transformers.PreTrainedTokenizerFast.convert_tokens_to_ids appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>convert_ids_to_tokens</strong> <small>(Notebook example; section 4)</small> — transformers.PreTrainedTokenizerFast.convert_ids_to_tokens appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>from_config</strong> <small>(Notebook example; section 4)</small> — transformers.AutoModelForMaskedLM.from_config appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>

</details>


</details>

<details>
<summary>Token classification <small>(Notebook example; section 4)</small></summary>

<p>Sequence labels differ from token labels; special and padded positions often receive the ignore index.</p>
<details>
<summary>API symbols in examples</summary>

<p>Selected imported or resolved library symbols appearing in source code; not a claim each is independently tested.</p>
<p><strong>PreTrainedTokenizerFast</strong> <small>(Notebook example; section 4)</small> — transformers.PreTrainedTokenizerFast appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>from_config</strong> <small>(Notebook example; section 4)</small> — transformers.AutoModelForTokenClassification.from_config appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>BertConfig</strong> <small>(Notebook example; section 4)</small> — transformers.BertConfig appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>attention_mask</strong> <small>(Notebook example; section 4)</small> — transformers.PreTrainedTokenizerFast.attention_mask appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>shape</strong> <small>(Notebook example; section 4)</small> — transformers.PreTrainedTokenizerFast.input_ids.shape appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>

</details>


</details>

<details>
<summary>Extractive question answering <small>(Notebook example; section 4)</small></summary>

<p>Start and end scores locate possible spans. Apply valid span constraints before mapping to the original text.</p>
<details>
<summary>API symbols in examples</summary>

<p>Selected imported or resolved library symbols appearing in source code; not a claim each is independently tested.</p>
<p><strong>PreTrainedTokenizerFast</strong> <small>(Notebook example; section 4)</small> — transformers.PreTrainedTokenizerFast appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>from_config</strong> <small>(Notebook example; section 4)</small> — transformers.AutoModelForQuestionAnswering.from_config appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>shape</strong> <small>(Notebook example; section 4)</small> — transformers.PreTrainedTokenizerFast.input_ids.shape appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>

</details>


</details>

<details>
<summary>Multiple choice <small>(Notebook example; section 4)</small></summary>

<p>One example has an extra choice axis; labels identify a single choice.</p>
<details>
<summary>API symbols in examples</summary>

<p>Selected imported or resolved library symbols appearing in source code; not a claim each is independently tested.</p>
<p><strong>PreTrainedTokenizerFast</strong> <small>(Notebook example; section 4)</small> — transformers.PreTrainedTokenizerFast appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>from_config</strong> <small>(Notebook example; section 4)</small> — transformers.AutoModelForMultipleChoice.from_config appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>items</strong> <small>(Notebook example; section 4)</small> — transformers.PreTrainedTokenizerFast.items appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>

</details>


</details>


</details>


</details>

<details>
<summary>Autoregressive generation</summary>

<details>
<summary>Decoder-only language models <small>(Notebook example; section 5)</small></summary>

<p>A forward pass computes scores for next tokens. Generation repeatedly calls the model and selects tokens, applies stopping rules and manages cache. This model is random; outputs can be nonsense.</p>
<details>
<summary>Tiny GPT-2 and causal loss <small>(Notebook example; section 5)</small></summary>

<p>Use a short context and small vocabulary to inspect the mechanics offline.</p>
<details>
<summary>API symbols in examples</summary>

<p>Selected imported or resolved library symbols appearing in source code; not a claim each is independently tested.</p>
<p><strong>GPT2Config</strong> <small>(Notebook example; section 5)</small> — transformers.GPT2Config appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>PreTrainedTokenizerFast</strong> <small>(Notebook example; section 5)</small> — transformers.PreTrainedTokenizerFast appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>from_config</strong> <small>(Notebook example; section 5)</small> — transformers.AutoModelForCausalLM.from_config appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>items</strong> <small>(Notebook example; section 5)</small> — transformers.PreTrainedTokenizerFast.items appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>bos_token_id</strong> <small>(Notebook example; section 5)</small> — transformers.PreTrainedTokenizerFast.bos_token_id appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>

</details>


</details>

<details>
<summary>Greedy decoding <small>(Notebook example; section 5)</small></summary>

<p>Prompt IDs remain a prefix of decoder-only outputs.</p>
<details>
<summary>API symbols in examples</summary>

<p>Selected imported or resolved library symbols appearing in source code; not a claim each is independently tested.</p>
<p><strong>decode</strong> <small>(Notebook example; section 5)</small> — transformers.PreTrainedTokenizerFast.decode appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>

</details>


</details>

<details>
<summary>Sampling controls <small>(Notebook example; section 5)</small></summary>

<p>Temperature, top-k and top-p govern sampling; they are not confidence estimates.</p>
<details>
<summary>API symbols in examples</summary>

<p>Selected imported or resolved library symbols appearing in source code; not a claim each is independently tested.</p>
<p><strong>set_seed</strong> <small>(Notebook example; section 5)</small> — transformers.set_seed appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>decode</strong> <small>(Notebook example; section 5)</small> — transformers.PreTrainedTokenizerFast.decode appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>

</details>


</details>

<p><strong>Beam search</strong> <small>(Notebook example; section 5)</small> — Beam search tracks candidates, and structured generation output includes scores.</p>
<details>
<summary>GenerationConfig persistence <small>(Notebook example; section 5)</small></summary>

<p>Keep controllable generation defaults with checkpoints.</p>
<details>
<summary>API symbols in examples</summary>

<p>Selected imported or resolved library symbols appearing in source code; not a claim each is independently tested.</p>
<p><strong>GenerationConfig</strong> <small>(Notebook example; section 5)</small> — transformers.GenerationConfig appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>save_pretrained</strong> <small>(Notebook example; section 5)</small> — transformers.GenerationConfig.save_pretrained appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>from_pretrained</strong> <small>(Notebook example; section 5)</small> — transformers.GenerationConfig.from_pretrained appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>pad_token_id</strong> <small>(Notebook example; section 5)</small> — transformers.PreTrainedTokenizerFast.pad_token_id appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>eos_token_id</strong> <small>(Notebook example; section 5)</small> — transformers.PreTrainedTokenizerFast.eos_token_id appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>

</details>


</details>

<details>
<summary>Custom LogitsProcessor <small>(Notebook example; section 5)</small></summary>

<p>A processor changes token scores before selecting a token. At least one candidate must remain available.</p>
<details>
<summary>API symbols in examples</summary>

<p>Selected imported or resolved library symbols appearing in source code; not a claim each is independently tested.</p>
<p><strong>LogitsProcessorList</strong> <small>(Notebook example; section 5)</small> — transformers.LogitsProcessorList appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>convert_tokens_to_ids</strong> <small>(Notebook example; section 5)</small> — transformers.PreTrainedTokenizerFast.convert_tokens_to_ids appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>

</details>


</details>

<details>
<summary>Built-in repetition and n-gram controls <small>(Notebook example; section 5)</small></summary>

<p>Directly inspect how score rows change. These rules are not guarantees of factual correctness.</p>
<details>
<summary>API symbols in examples</summary>

<p>Selected imported or resolved library symbols appearing in source code; not a claim each is independently tested.</p>
<p><strong>RepetitionPenaltyLogitsProcessor</strong> <small>(Notebook example; section 5)</small> — transformers.RepetitionPenaltyLogitsProcessor appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>NoRepeatNGramLogitsProcessor</strong> <small>(Notebook example; section 5)</small> — transformers.NoRepeatNGramLogitsProcessor appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>MinLengthLogitsProcessor</strong> <small>(Notebook example; section 5)</small> — transformers.MinLengthLogitsProcessor appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>eos_token_id</strong> <small>(Notebook example; section 5)</small> — transformers.PreTrainedTokenizerFast.eos_token_id appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>

</details>


</details>

<details>
<summary>Stopping criteria <small>(Notebook example; section 5)</small></summary>

<p>The current sequence length includes the prompt. Return one boolean per row.</p>
<details>
<summary>API symbols in examples</summary>

<p>Selected imported or resolved library symbols appearing in source code; not a claim each is independently tested.</p>
<p><strong>StoppingCriteriaList</strong> <small>(Notebook example; section 5)</small> — transformers.StoppingCriteriaList appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>

</details>


</details>

<details>
<summary>TextIteratorStreamer <small>(Notebook example; section 5)</small></summary>

<p>A generation thread supplies fragments to an iterator. Timeout and join prevent indefinite waiting.</p>
<details>
<summary>API symbols in examples</summary>

<p>Selected imported or resolved library symbols appearing in source code; not a claim each is independently tested.</p>
<p><strong>TextIteratorStreamer</strong> <small>(Notebook example; section 5)</small> — transformers.TextIteratorStreamer appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>

</details>


</details>


</details>


</details>

<details>
<summary>Encoder-decoder, vision and audio</summary>

<details>
<summary>Encoder-decoder, vision and audio <small>(Notebook example; section 6)</small></summary>

<p>The Auto factories span hundreds of architectures. Representative architectures below run locally; architecture-specific classes not demonstrated are listed in the audit.</p>
<details>
<summary>T5 source and target sequences <small>(Notebook example; section 6)</small></summary>

<p>An encoder-decoder takes separately encoded source and target labels; the decoder is shifted by the model.</p>
<details>
<summary>API symbols in examples</summary>

<p>Selected imported or resolved library symbols appearing in source code; not a claim each is independently tested.</p>
<p><strong>T5Config</strong> <small>(Notebook example; section 6)</small> — transformers.T5Config appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>PreTrainedTokenizerFast</strong> <small>(Notebook example; section 6)</small> — transformers.PreTrainedTokenizerFast appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>from_config</strong> <small>(Notebook example; section 6)</small> — transformers.AutoModelForSeq2SeqLM.from_config appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>pad_token_id</strong> <small>(Notebook example; section 6)</small> — transformers.PreTrainedTokenizerFast.pad_token_id appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>eos_token_id</strong> <small>(Notebook example; section 6)</small> — transformers.PreTrainedTokenizerFast.eos_token_id appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>

</details>


</details>

<details>
<summary>Image preprocessing and ViT <small>(Notebook example; section 6)</small></summary>

<p>Original synthetic pixels are resized and normalized before a vision model reads them.</p>
<details>
<summary>API symbols in examples</summary>

<p>Selected imported or resolved library symbols appearing in source code; not a claim each is independently tested.</p>
<p><strong>ViTImageProcessor</strong> <small>(Notebook example; section 6)</small> — transformers.ViTImageProcessor appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>ViTConfig</strong> <small>(Notebook example; section 6)</small> — transformers.ViTConfig appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>from_config</strong> <small>(Notebook example; section 6)</small> — transformers.AutoModelForImageClassification.from_config appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>shape</strong> <small>(Notebook example; section 6)</small> — transformers.ViTImageProcessor.pixel_values.shape appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>

</details>


</details>

<details>
<summary>Image processor persistence <small>(Notebook example; section 6)</small></summary>

<p>Normalization and resizing are part of the model&#x27;s input contract.</p>
<details>
<summary>API symbols in examples</summary>

<p>Selected imported or resolved library symbols appearing in source code; not a claim each is independently tested.</p>
<p><strong>save_pretrained</strong> <small>(Notebook example; section 6)</small> — transformers.ViTImageProcessor.save_pretrained appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>from_pretrained</strong> <small>(Notebook example; section 6)</small> — transformers.AutoImageProcessor.from_pretrained appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>pixel_values</strong> <small>(Notebook example; section 6)</small> — transformers.ViTImageProcessor.pixel_values appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>

</details>


</details>

<details>
<summary>Audio feature extraction <small>(Notebook example; section 6)</small></summary>

<p>Synthetic impulses and fixed noise are non-musical signals. The configured sampling rate defines the feature extractor input.</p>
<details>
<summary>API symbols in examples</summary>

<p>Selected imported or resolved library symbols appearing in source code; not a claim each is independently tested.</p>
<p><strong>Wav2Vec2FeatureExtractor</strong> <small>(Notebook example; section 6)</small> — transformers.Wav2Vec2FeatureExtractor appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>shape</strong> <small>(Notebook example; section 6)</small> — transformers.Wav2Vec2FeatureExtractor.input_values.shape appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>attention_mask</strong> <small>(Notebook example; section 6)</small> — transformers.Wav2Vec2FeatureExtractor.attention_mask appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>

</details>


</details>


</details>


</details>

<details>
<summary>Training and data collators</summary>

<details>
<summary>Training <small>(Notebook example; section 7)</small></summary>

<p>Training changes model parameters; inference reads them. The toy samples validate interfaces only and do not claim task quality.</p>
<details>
<summary>DataCollatorWithPadding <small>(Notebook example; section 7)</small></summary>

<p>Keep labels and inputs consistent through padding.</p>
<details>
<summary>API symbols in examples</summary>

<p>Selected imported or resolved library symbols appearing in source code; not a claim each is independently tested.</p>
<p><strong>DataCollatorWithPadding</strong> <small>(Notebook example; section 7)</small> — transformers.DataCollatorWithPadding appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>default_data_collator</strong> <small>(Notebook example; section 7)</small> — transformers.default_data_collator appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>PreTrainedTokenizerFast</strong> <small>(Notebook example; section 7)</small> — transformers.PreTrainedTokenizerFast appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>

</details>


</details>

<details>
<summary>Language modeling collator <small>(Notebook example; section 7)</small></summary>

<p>MLM randomly masks selected targets; causal mode copies non-padding token labels.</p>
<details>
<summary>API symbols in examples</summary>

<p>Selected imported or resolved library symbols appearing in source code; not a claim each is independently tested.</p>
<p><strong>DataCollatorForLanguageModeling</strong> <small>(Notebook example; section 7)</small> — transformers.DataCollatorForLanguageModeling appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>PreTrainedTokenizerFast</strong> <small>(Notebook example; section 7)</small> — transformers.PreTrainedTokenizerFast appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>pad_token_id</strong> <small>(Notebook example; section 7)</small> — transformers.PreTrainedTokenizerFast.pad_token_id appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>

</details>


</details>

<details>
<summary>Token classification and seq2seq collators <small>(Notebook example; section 7)</small></summary>

<p>Token labels must align with token positions; target sequence labels may have independent length.</p>
<details>
<summary>API symbols in examples</summary>

<p>Selected imported or resolved library symbols appearing in source code; not a claim each is independently tested.</p>
<p><strong>DataCollatorForTokenClassification</strong> <small>(Notebook example; section 7)</small> — transformers.DataCollatorForTokenClassification appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>DataCollatorForSeq2Seq</strong> <small>(Notebook example; section 7)</small> — transformers.DataCollatorForSeq2Seq appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>PreTrainedTokenizerFast</strong> <small>(Notebook example; section 7)</small> — transformers.PreTrainedTokenizerFast appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>

</details>


</details>

<details>
<summary>One manual training step <small>(Notebook example; section 7)</small></summary>

<p>Confirm gradients and a parameter update.</p>
<details>
<summary>API symbols in examples</summary>

<p>Selected imported or resolved library symbols appearing in source code; not a claim each is independently tested.</p>
<p><strong>from_config</strong> <small>(Notebook example; section 7)</small> — transformers.AutoModelForSequenceClassification.from_config appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>BertConfig</strong> <small>(Notebook example; section 7)</small> — transformers.BertConfig appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>to_dict</strong> <small>(Notebook example; section 7)</small> — transformers.BertConfig.to_dict appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>

</details>


</details>

<details>
<summary>Warmup and linear scheduling <small>(Notebook example; section 7)</small></summary>

<p>Advance scheduler after optimizer.step().</p>
<details>
<summary>API symbols in examples</summary>

<p>Selected imported or resolved library symbols appearing in source code; not a claim each is independently tested.</p>
<p><strong>get_linear_schedule_with_warmup</strong> <small>(Notebook example; section 7)</small> — transformers.get_linear_schedule_with_warmup appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>get_scheduler</strong> <small>(Notebook example; section 7)</small> — transformers.get_scheduler appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>

</details>


</details>

<details>
<summary>Trainer: operation and callback <small>(Notebook example; section 7)</small></summary>

<p>Trainer coordinates batches, optimization, evaluation and persistence. The small dataset is original and the metrics do not estimate generalization.</p>
<details>
<summary>API symbols in examples</summary>

<p>Selected imported or resolved library symbols appearing in source code; not a claim each is independently tested.</p>
<p><strong>TrainingArguments</strong> <small>(Notebook example; section 7)</small> — transformers.TrainingArguments appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>from_config</strong> <small>(Notebook example; section 7)</small> — transformers.AutoModelForSequenceClassification.from_config appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>Trainer</strong> <small>(Notebook example; section 7)</small> — transformers.Trainer appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>train</strong> <small>(Notebook example; section 7)</small> — transformers.Trainer.train appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>evaluate</strong> <small>(Notebook example; section 7)</small> — transformers.Trainer.evaluate appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>

</details>


</details>


</details>


</details>

<details>
<summary>Pipelines, retrieval and latency</summary>

<details>
<summary>Pipelines and systems concerns <small>(Notebook example; section 8)</small></summary>

<p>Notebook section covering Pipelines and systems concerns. Follow the linked notebook for worked examples and exact evidence.</p>
<details>
<summary>Pipeline routing and batched output <small>(Notebook example; section 8)</small></summary>

<p>A pipeline bundles preprocessing, model inference and postprocessing. Supply actual local objects to avoid default downloads.</p>
<details>
<summary>API symbols in examples</summary>

<p>Selected imported or resolved library symbols appearing in source code; not a claim each is independently tested.</p>
<p><strong>pipeline</strong> <small>(Notebook example; section 8)</small> — transformers.pipeline appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>hidden_size</strong> <small>(Notebook example; section 8)</small> — transformers.BertConfig.hidden_size appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>

</details>


</details>

<p><strong>Mean pooled retrieval baseline</strong> <small>(Notebook example; section 8)</small> — Pool non-pad vectors and normalize for cosine similarity. Random embeddings here demonstrate mechanics only.</p>
<p><strong>Latency sanity check</strong> <small>(Notebook example; section 8)</small> — Warm up before timing repeated calls. Results only characterize this tiny CPU model.</p>
<p><strong>Attention mask invariant</strong> <small>(Notebook example; section 8)</small> — Equivalent active positions in a padded batch and a single sequence should match in evaluation mode.</p>

</details>


</details>

<details>
<summary>Gated production and capstone</summary>

<details>
<summary>Optional production APIs — gated <small>(Gated; section 9)</small></summary>

<p>These code templates are not part of the reference execution. They require compatible local checkpoints and in some cases extra hardware/dependencies. They do not download models, send telemetry, call APIs or publish data.</p>
<details>
<summary>API symbols in examples</summary>

<p>Selected imported or resolved library symbols appearing in source code; not a claim each is independently tested.</p>
<p><strong>from_pretrained</strong> <small>(Gated; section 9)</small> — transformers.AutoTokenizer.from_pretrained appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>transformers.AutoModelForCausalLM.from_pretrained</strong> <small>(Gated; section 9)</small> — transformers.AutoModelForCausalLM.from_pretrained appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>generate</strong> <small>(Gated; section 9)</small> — transformers.PreTrainedTokenizerFast.generate appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>BitsAndBytesConfig</strong> <small>(Gated; section 9)</small> — transformers.BitsAndBytesConfig appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>transformers.AutoProcessor.from_pretrained</strong> <small>(Gated; section 9)</small> — transformers.AutoProcessor.from_pretrained appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>

</details>


</details>

<details>
<summary>Capstone <small>(Notebook example; section 10)</small></summary>

<p>Create a validated, budget-limited local classifier boundary. This random model is a service skeleton, not a useful classifier. Real deployment needs trained weights, independent evaluations, monitoring and rollback.</p>
<p><strong>Exercises</strong> <small>(Notebook example; section 10)</small> — Notebook section covering Exercises. Follow the linked notebook for worked examples and exact evidence.</p>

</details>


</details>

<details>
<summary>Extended configuration and architecture labs</summary>

<details>
<summary>Extended architecture and configuration lab <small>(Notebook example; section 11)</small></summary>

<p>The library contains hundreds of architecture-specific classes. This section treats configuration serialization as a distinct, meaningful API contract, and uses task-family factories with tiny locally initialized models to exercise many public forward…</p>
<details>
<summary>Every documented configuration: safe construction and serialization <small>(Notebook example; section 11)</small></summary>

<p>Instantiate default config objects, not actual model weights. For each importable model config, test to_dict, JSON serialization and typed from_dict roundtrip. Non-PretrainedConfig names are tracked separately. Optional dependencies and constructors…</p>
<details>
<summary>API symbols in examples</summary>

<p>Selected imported or resolved library symbols appearing in source code; not a claim each is independently tested.</p>
<p><strong>get_verbosity</strong> <small>(Notebook example; section 11)</small> — transformers.utils.logging.get_verbosity appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>set_verbosity_error</strong> <small>(Notebook example; section 11)</small> — transformers.utils.logging.set_verbosity_error appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>set_verbosity</strong> <small>(Notebook example; section 11)</small> — transformers.utils.logging.set_verbosity appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>

</details>


</details>

<details>
<summary>Tokenizer model families <small>(Notebook example; section 11)</small></summary>

<p>Build small trained tokenizers locally: WordPiece, BPE and Unigram. Their training corpus is synthetic electrical status text. These are low-level tokenizer variants exposed through the Transformers wrapper.</p>
<details>
<summary>API symbols in examples</summary>

<p>Selected imported or resolved library symbols appearing in source code; not a claim each is independently tested.</p>
<p><strong>Tokenizer</strong> <small>(Notebook example; section 11)</small> — tokenizers.Tokenizer appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>Lowercase</strong> <small>(Notebook example; section 11)</small> — tokenizers.normalizers.Lowercase appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>Whitespace</strong> <small>(Notebook example; section 11)</small> — tokenizers.pre_tokenizers.Whitespace appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>train_from_iterator</strong> <small>(Notebook example; section 11)</small> — tokenizers.Tokenizer.train_from_iterator appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>PreTrainedTokenizerFast</strong> <small>(Notebook example; section 11)</small> — transformers.PreTrainedTokenizerFast appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>

</details>


</details>

<p><strong>Additional tokenizer and processor contracts</strong> <small>(Notebook example; section 11)</small> — Model-specific tokenizer classes can have incompatible vocab formats. For selected processors, test actual call behavior on locally created synthetic inputs. Results record the exact class or diagnostic.</p>
<details>
<summary>Architecture matrix and reusable factory tests <small>(Notebook example; section 11)</small></summary>

<p>We fix a small vocabulary and short input, and specify architecture-appropriate dimensions, layers and attention head counts. All models are constructed from local configs. Each successful row tests a real forward method and finite output; this does not…</p>
<details>
<summary>API symbols in examples</summary>

<p>Selected imported or resolved library symbols appearing in source code; not a claim each is independently tested.</p>
<p><strong>items</strong> <small>(Notebook example; section 11)</small> — transformers.PreTrainedTokenizerFast.items appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>

</details>


</details>

<p><strong>Decoder-only architecture matrix</strong> <small>(Notebook example; section 11)</small> — Different families share generation contracts but differ in attention, position encodings and weight layouts. Tiny explicit configs prevent default large weight allocation.</p>
<p><strong>Encoder-decoder architecture matrix</strong> <small>(Notebook example; section 11)</small> — Decoder inputs are explicit for generic base forwards. Short vocab, one encoder/decoder layer and constrained dimensions keep models small.</p>
<p><strong>Vision architecture matrix</strong> <small>(Notebook example; section 11)</small> — This tests real tensor contracts rather than only constructing configs. Convolution and windowed attention models use distinct tiny configurations.</p>
<p><strong>Audio architecture matrix</strong> <small>(Notebook example; section 11)</small> — The synthetic 512-sample wave is used to test audio tensors. Explicitly small convolution and transformer widths prevent default speech-model weight allocation.</p>

</details>


</details>

<details>
<summary>Generation processors and cache</summary>

<details>
<summary>Additional generation processing APIs <small>(Notebook example; section 11)</small></summary>

<p>Apply each real score processor to a fixed tensor and verify output shape and at least one finite token. This validates object contracts and leaves resource-dependent controls visible.</p>
<details>
<summary>Dynamic cache as a public tensor API <small>(Notebook example; section 11)</small></summary>

<p>Cache entries hold layer-indexed key/value tensors. Updating, length inspection and reset validate state independently of text quality.</p>
<details>
<summary>API symbols in examples</summary>

<p>Selected imported or resolved library symbols appearing in source code; not a claim each is independently tested.</p>
<p><strong>DynamicCache</strong> <small>(Notebook example; section 11)</small> — transformers.DynamicCache appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>update</strong> <small>(Notebook example; section 11)</small> — transformers.DynamicCache.update appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>reset</strong> <small>(Notebook example; section 11)</small> — transformers.DynamicCache.reset appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>get_seq_length</strong> <small>(Notebook example; section 11)</small> — transformers.DynamicCache.get_seq_length appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>

</details>


</details>

<p><strong>Extended lab interpretation</strong> <small>(Notebook example; section 11)</small> — A passing configuration object does not imply that its model or accelerator-specific code has run. A passing model row tests its constructor and forward contract only; shared base-class methods are not counted as fresh architecture-specific executions.…</p>

</details>


</details>

<details>
<summary>Core API contracts and trainer utilities</summary>

<details>
<summary>Core API contracts: configs, trainer utilities, task pipelines and cache lifecycle <small>(Notebook example; section 12)</small></summary>

<p>Notebook section covering Core API contracts: configs, trainer utilities, task pipelines and cache lifecycle. Follow the linked notebook for worked examples and exact evidence.</p>
<p><strong>Configuration method coverage</strong> <small>(Reference; section 12)</small> — Exercise configuration persistence, update methods and retrieval without a model download. The new spelling PreTrainedConfig and compatibility alias PretrainedConfig refer to the versioned base class.</p>
<details>
<summary>TrainingArguments and configuration field survey <small>(Notebook example; section 12)</small></summary>

<p>Read the actual public values&#x27; types. These are inspected state fields rather than verified use of every distributed, accelerator or optimizer policy.</p>
<details>
<summary>API symbols in examples</summary>

<p>Selected imported or resolved library symbols appearing in source code; not a claim each is independently tested.</p>
<p><strong>args</strong> <small>(Notebook example; section 12)</small> — transformers.Trainer.args appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>

</details>


</details>

<details>
<summary>HfArgumentParser and EvalPrediction <small>(Notebook example; section 12)</small></summary>

<p>Typed argument dataclasses keep CLI and notebook configurations consistent. EvalPrediction groups predictions and labels for metric functions.</p>
<details>
<summary>API symbols in examples</summary>

<p>Selected imported or resolved library symbols appearing in source code; not a claim each is independently tested.</p>
<p><strong>HfArgumentParser</strong> <small>(Notebook example; section 12)</small> — transformers.HfArgumentParser appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>parse_args_into_dataclasses</strong> <small>(Notebook example; section 12)</small> — transformers.HfArgumentParser.parse_args_into_dataclasses appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>parse_dict</strong> <small>(Notebook example; section 12)</small> — transformers.HfArgumentParser.parse_dict appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>EvalPrediction</strong> <small>(Notebook example; section 12)</small> — transformers.EvalPrediction appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>tolist</strong> <small>(Notebook example; section 12)</small> — transformers.EvalPrediction.label_ids.tolist appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>

</details>


</details>

<details>
<summary>Seq2SeqTrainer <small>(Notebook example; section 12)</small></summary>

<p>A seq2seq evaluation can generate target sequences instead of returning only token logits. Tiny data and bounded outputs prevent expensive evaluation.</p>
<details>
<summary>API symbols in examples</summary>

<p>Selected imported or resolved library symbols appearing in source code; not a claim each is independently tested.</p>
<p><strong>Seq2SeqTrainingArguments</strong> <small>(Notebook example; section 12)</small> — transformers.Seq2SeqTrainingArguments appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>Seq2SeqTrainer</strong> <small>(Notebook example; section 12)</small> — transformers.Seq2SeqTrainer appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>evaluate</strong> <small>(Notebook example; section 12)</small> — transformers.Seq2SeqTrainer.evaluate appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>predict</strong> <small>(Notebook example; section 12)</small> — transformers.Seq2SeqTrainer.predict appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>PreTrainedTokenizerFast</strong> <small>(Notebook example; section 12)</small> — transformers.PreTrainedTokenizerFast appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>

</details>


</details>

<details>
<summary>Additional collators <small>(Notebook example; section 12)</small></summary>

<p>DefaultDataCollator handles pre-shaped fields; use appropriate key layout for multiple choices, token flattening and permutation LM.</p>
<details>
<summary>API symbols in examples</summary>

<p>Selected imported or resolved library symbols appearing in source code; not a claim each is independently tested.</p>
<p><strong>DefaultDataCollator</strong> <small>(Notebook example; section 12)</small> — transformers.DefaultDataCollator appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>

</details>


</details>

<details>
<summary>More task pipeline contracts <small>(Notebook example; section 12)</small></summary>

<p>Use already-instantiated tiny local models and appropriate processors. The exact task pipelines available differ across versions.</p>
<details>
<summary>API symbols in examples</summary>

<p>Selected imported or resolved library symbols appearing in source code; not a claim each is independently tested.</p>
<p><strong>pipeline</strong> <small>(Notebook example; section 12)</small> — transformers.pipeline appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>

</details>


</details>

<details>
<summary>Cache batch and beam lifecycle <small>(Notebook example; section 12)</small></summary>

<p>Use real cache tensor operations to test batch expansion, selection and beam reorder.</p>
<details>
<summary>API symbols in examples</summary>

<p>Selected imported or resolved library symbols appearing in source code; not a claim each is independently tested.</p>
<p><strong>DynamicCache</strong> <small>(Notebook example; section 12)</small> — transformers.DynamicCache appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>update</strong> <small>(Notebook example; section 12)</small> — transformers.DynamicCache.update appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>batch_repeat_interleave</strong> <small>(Notebook example; section 12)</small> — transformers.DynamicCache.batch_repeat_interleave appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>batch_select_indices</strong> <small>(Notebook example; section 12)</small> — transformers.DynamicCache.batch_select_indices appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>reorder_cache</strong> <small>(Notebook example; section 12)</small> — transformers.DynamicCache.reorder_cache appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>

</details>


</details>

<details>
<summary>Stopping criterion primitives <small>(Notebook example; section 12)</small></summary>

<p>Build stopping rules directly and evaluate deterministic test sequences.</p>
<details>
<summary>API symbols in examples</summary>

<p>Selected imported or resolved library symbols appearing in source code; not a claim each is independently tested.</p>
<p><strong>MaxLengthCriteria</strong> <small>(Notebook example; section 12)</small> — transformers.MaxLengthCriteria appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>EosTokenCriteria</strong> <small>(Notebook example; section 12)</small> — transformers.EosTokenCriteria appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>MaxTimeCriteria</strong> <small>(Notebook example; section 12)</small> — transformers.MaxTimeCriteria appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>
<p><strong>eos_token_id</strong> <small>(Notebook example; section 12)</small> — transformers.PreTrainedTokenizerFast.eos_token_id appears in the example code for this section. Inspect the notebook for arguments, outputs and execution mode.</p>

</details>


</details>


</details>


</details>

<details>
<summary>Searchable API audit</summary>

<details>
<summary>Searchable public API audit <small>(Reference; section 13)</small></summary>

<p>The inventory is extracted from official version-tagged English documentation autodoc directives: explicit documented symbols and explicitly listed members. When a directive requests all members, source AST also provides resolvable directly declared…</p>
<p><strong>Closing notes</strong> <small>(Notebook example; section 13)</small> — The tutorial gives practical API use and an explicit map of untested areas. It is not exhaustive execution of all model families and arguments. Transformers is maintained by the Hugging Face team and contributors under Apache-2.0. Consult versioned…</p>

</details>


</details>


</details>

## Files and sources

- `project.py` — standalone educational CLI.
- `test_project.py` — independent tests.
- `requirements.txt` — default dependency requirements; optional native installations are described above.
- `transformers-a-practical-api-deep-dive.ipynb` — exact released version-pinned notebook, all original coverage disclosures preserved.
- `api-tree.html` — exact corresponding standalone offline visual map.

Official upstream documentation and pinned sources are cited in the notebook. This repository is an educational companion; upstream project and model terms apply separately. No repository-wide license or third-party licensing grant is declared here.
