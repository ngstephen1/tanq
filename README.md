# TANQ: An Open Domain Dataset for Table-ANswered Questions
The first open domain question answering dataset where the answers require building tables from information across multiple sources.


## Dataset
Please click the links below to download directly.

- Test set: https://storage.mtls.cloud.google.com/tanq/data/v1/test.jsonl
- Dev set: https://storage.mtls.cloud.google.com/tanq/data/v1/dev.jsonl


## Description
Description of data elements:

```
"init_qid": question identifier,
"init_question": Original question from QAMPARI before adding attributes,
"ext_question": New question with added attributes,
"ext_question_cleaned": Question without attributes pareatheness,
"ext_question_rephrased": Question rephrased by a language model, this is the question field that should be used,
"question_properties": List of the added attributes into question,
"answer_list": List of rows answers
      "init_answer_wikidata_id": Answer ID in wikidata,
      "init_answer_wikipedia_id": Answer ID in wikipedia,
      "init_answer_composed":
      "extension_answer": List of properties (columns)
            "extension_property_id": Wikidata identifier for the property,
            "extension_property_label": Name for the property,
            "extension_entity": Dict of meta data of current extension answer,
            "extension_wikidata_id": Wikidata ID for the value of the property,
            "extension_wikipedia_id": Wikipedia ID for the value of the property,
            "proof": List of evidence for the property in Wikipedia documents, detailed information could be found below,
      "init_answer_proof": List of initial proofs from QAMPARI
            "proof_text": Content of proof,
            "found_in_url": URL link where the proof is found,
      "filter_pass": Flag of whether this answer pass filters in question or not,
      "instance_type": Type of this answer, extracted from 'instance of' section from corresponding wikidata page,
"extended_types": List of successed extension types for question,
"answer_table": Golden answer table for the extended question.
```

There are three types of proofs:

- InfoboxProof

      ```
      "key": Name of the attribute this proof is related to,
      "value": Answer of the attribute in 'key',
      "section": Section name where the proof is found,
      "parent_section": Parent section's name of 'section',
      "found_in_url": URL link where the proof is found,
      "index": Index of the inforbox in original page,
      "proof_type": Fixed string: 'infobox',
      "eval_result": Evaluation result got from LLM of whether this proof is verified or not.
      ```

- TableProof

      ```
      "rows": List of row data
            "cells": List of cell data
                  "cell_value": Content of cell,
      "caption": Caption of the table if exists,
      "section": Section name where the proof is found,
      "parent_section": Parent section's name of 'section',
      "found_in_url": URL link where the proof is found,
      "index": Index of the table in original page,
      "proof_type": Fixed string: 'table'
      "eval_result": Evaluation result got from LLM of whether this proof is verified or not.
      ```

- TextProof

      ```
      "text": Context of proof,
      "section": Section name where the proof is found,
      "parent_section": Parent section's name of 'section',
      "found_in_url": URL link where the proof is found,
      "index": Index of the section content in original page,
      "proof_type": Fixed string: 'text',
      "eval_result": Evaluation result got from LLM of whether this proof is verified or not.
      ```

## Evaluation
Please set below params:

- input_path: path of evaluated data
- prediction_key: key used in `TanqEntry` to save generated table from model
- output_path: path to save evaluation results
- sample_output_path: path to save sample output

Here is an example:

```
python -m tanq.evaluate_tanq \
  --input_path=tanq/test_data/test_input.jsonl \
  --prediction_key=result_closedbook_proofs_False \
  --output_path=tanq/test_data/test_output.jsonl \
  --sample_output_path=tanq/test_data/test_sample_output.jsonl
```


## Citing this work
```latex
@article{TANQ-2024,
      title={TANQ: An open domain dataset of table answered questions},
      author={Mubashara Akhtar and Chenxi Pang and Andreea Marzoca and Yasemin Altun and Julian Martin Eisenschlos},
      year={2024},
}
```


## License and disclaimer

Copyright 2024 DeepMind Technologies Limited

All software is licensed under the Apache License, Version 2.0 (Apache 2.0);
you may not use this file except in compliance with the Apache 2.0 license.
You may obtain a copy of the Apache 2.0 license at:
https://www.apache.org/licenses/LICENSE-2.0

All other materials are licensed under the Creative Commons Attribution 4.0
International License (CC-BY). You may obtain a copy of the CC-BY license at:
https://creativecommons.org/licenses/by/4.0/legalcode

Unless required by applicable law or agreed to in writing, all software and
materials distributed here under the Apache 2.0 or CC-BY licenses are
distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND,
either express or implied. See the licenses for the specific language governing
permissions and limitations under those licenses.

This is not an official Google product.

# TANQ

**TANQ (Table-ANswered Questions)** is an open-domain QA dataset where answering requires **constructing a table** from evidence across multiple sources.

---

## Contents

- [Dataset](#dataset)
- [Data format](#data-format)
- [Quickstart](#quickstart)
  - [Set up](#set-up)
  - [Run an OpenAI-compatible server (vLLM)](#run-an-openai-compatible-server-vllm)
  - [Generate `prediction_table` with the oracle-evidence runner](#generate-prediction_table-with-the-oracle-evidence-runner)
  - [Evaluate](#evaluate)
- [Proof types](#proof-types)
- [Citing this work](#citing-this-work)
- [License and disclaimer](#license-and-disclaimer)

---

## Dataset

Download the official releases:

- **Test**: https://storage.mtls.cloud.google.com/tanq/data/v1/test.jsonl
- **Dev**: https://storage.mtls.cloud.google.com/tanq/data/v1/dev.jsonl

> Tip: These JSONL files can be large. It’s usually best to keep them **out of git** and download them locally.

---

## Data format

Each line is a JSON object with fields like:

```text
"init_qid": question identifier
"init_question": original question (from QAMPARI) before adding attributes
"ext_question": extended question with added attributes
"ext_question_cleaned": extended question without attribute parentheses
"ext_question_rephrased": rephrased question (recommended to use as the main question)
"question_properties": list of added attributes
"answer_list": list of row answers
"extended_types": list of successful extension types
"answer_table": golden answer table for the extended question
```

### `answer_list` entries

```text
"init_answer_wikidata_id": answer ID in Wikidata
"init_answer_wikipedia_id": answer page ID/title in Wikipedia
"init_answer_composed": (optional)
"extension_answer": list of properties (columns)
"init_answer_proof": initial proofs from QAMPARI
"filter_pass": whether this answer passes the filters in the question
"instance_type": entity type (from Wikidata “instance of”)
```

---

## Quickstart

### Set up

Create / activate your environment as you normally do, then install requirements for your workflow.

This repo is designed to work with **OpenAI-compatible** `/v1/chat/completions` servers (e.g. vLLM).

### Run an OpenAI-compatible server (vLLM)

Example:

```bash
vllm serve Qwen/Qwen3-4B-Thinking-2507 --host 127.0.0.1 --port 8001
```

You can sanity-check the server:

```bash
curl -s http://127.0.0.1:8001/v1/models | head
```

### Generate `prediction_table` with the oracle-evidence runner

The oracle-evidence runner uses the dataset’s oracle evidence to generate a table prediction under a key (default: `prediction_table`).

Example:

```bash
python run_openbook_oracle_evidence.py \
  --input data/v1/dev.jsonl \
  --output outputs/dev.oracle.jsonl \
  --model Qwen/Qwen3-4B-Thinking-2507 \
  --base-url http://127.0.0.1:8001/v1 \
  --api-key EMPTY
```

### Evaluate

Use the evaluation script to compute datapoint-level precision / recall / F1 between the predicted and gold tables.

```bash
python evaluate_tanq.py \
  --predictions_path outputs/dev.oracle.jsonl \
  --gold_path data/v1/dev.jsonl
```

If your predictions are stored under a different key, pass `--prediction_key`:

```bash
python evaluate_tanq.py \
  --predictions_path outputs/dev.oracle.jsonl \
  --gold_path data/v1/dev.jsonl \
  --prediction_key prediction_table
```

---

## Proof types

TANQ includes three proof types:

### InfoboxProof

```text
"key": attribute name
"value": attribute value
"section": section name
"parent_section": parent section name
"found_in_url": source URL
"index": index of the infobox in the page
"proof_type": fixed string: "infobox"
"eval_result": LLM verification result
```

### TableProof

```text
"rows": list of rows
  "cells": list of cells
    "cell_value": cell content
"caption": table caption (if any)
"section": section name
"parent_section": parent section name
"found_in_url": source URL
"index": index of the table in the page
"proof_type": fixed string: "table"
"eval_result": LLM verification result
```

### TextProof

```text
"text": proof text
"section": section name
"parent_section": parent section name
"found_in_url": source URL
"index": index of the evidence chunk
"proof_type": fixed string: "text"
"eval_result": LLM verification result
```

---

## Citing this work

```latex
@article{TANQ-2024,
      title={TANQ: An open domain dataset of table answered questions},
      author={Mubashara Akhtar and Chenxi Pang and Andreea Marzoca and Yasemin Altun and Julian Martin Eisenschlos},
      year={2024},
}
```

---

## License and disclaimer

Copyright 2024 DeepMind Technologies Limited

All software is licensed under the Apache License, Version 2.0 (Apache 2.0);
you may not use this file except in compliance with the Apache 2.0 license.
You may obtain a copy of the Apache 2.0 license at:
https://www.apache.org/licenses/LICENSE-2.0

All other materials are licensed under the Creative Commons Attribution 4.0
International License (CC-BY). You may obtain a copy of the CC-BY license at:
https://creativecommons.org/licenses/by/4.0/legalcode

Unless required by applicable law or agreed to in writing, all software and
materials distributed here under the Apache 2.0 or CC-BY licenses are
distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND,
either express or implied. See the licenses for the specific language governing
permissions and limitations under those licenses.

This is not an official Google product.