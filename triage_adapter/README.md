---
library_name: peft
base_model: nvidia/Nemotron-Mini-4B-Instruct
base_model_relation: adapter
language:
- en
license: other
license_name: nvidia-open-model-license
license_link: https://developer.download.nvidia.com/licenses/nvidia-open-model-license-agreement-june-2024.pdf
tags:
- lora
- ticket-routing
- text-classification
---

# Nemotron help-desk triage

A seven-way LoRA adapter for English IT support tickets. Four outcomes assign a support queue. Three send the ticket for human review when details are missing, multiple teams are needed, or the request falls outside IT.

## Use

Clone the project to obtain the inference code and prompt. The CLI scores the seven allowed answer tokens at the first assistant position. Free-form generation uses a different decision rule.

```sh
git clone https://github.com/Kiriti96-Ray/nemotron-helpdesk-triage
cd nemotron-helpdesk-triage
python -m pip install -r requirements.txt
python -c "from huggingface_hub import snapshot_download; snapshot_download('Kiriti-Ray/nemotron-helpdesk-triage', allow_patterns='adapter*', local_dir='hub-adapter')"
python router.py triage --adapter ./hub-adapter --ticket "Please install a code editor and replace my cracked monitor."
```

This example returns a review decision with reason `split_request`. The CLI loads the pinned base checkpoint separately. The adapter itself has 2,621,440 parameters.

## Training and evaluation

Trained on 56 synthetic tickets for two epochs, with rank-8 LoRA on query and value projections, alpha 16, seed 42 and an AdamW learning rate of 0.0002. Training supervises one answer token per ticket.

On 32 held-out synthetic tickets the adapter selected 30 correct decisions, up from 11 with the same prompt on the base checkpoint. Of 22 automatic routes, 20 were correct. Of 12 tickets that required review, 10 were flagged. A vague request was assigned to software and an office heating issue to hardware. Real help-desk performance has yet to be measured. [Detailed report, figures and individual predictions](https://github.com/Kiriti96-Ray/nemotron-helpdesk-triage/blob/main/REPORT.md)

![Base and adapter results on the triage test set](https://raw.githubusercontent.com/Kiriti96-Ray/nemotron-helpdesk-triage/main/figures/triage-results.png)

The adapter is derived from NVIDIA Nemotron-Mini-4B-Instruct. [Upstream model card](https://huggingface.co/nvidia/Nemotron-Mini-4B-Instruct)
