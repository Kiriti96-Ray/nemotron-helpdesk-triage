# Nemotron help-desk triage

An English IT ticket router built with Nemotron-Mini-4B-Instruct and LoRA. It assigns an identity, network, hardware or software queue, or flags a ticket for clarification, splitting or referral outside IT.

On 32 held-out synthetic tickets the triage adapter made 30 exact decisions, compared with 11 for the base model. It caught 10 of 12 tickets that needed human review. [Detailed report and error analysis](REPORT.md) · [Hugging Face model](https://huggingface.co/Kiriti-Ray/nemotron-helpdesk-triage)

![Comparative results on 32 held-out synthetic tickets](figures/triage-results.png)

## Try the trained adapter

Clone the repository and run these commands from its root. The release was tested with Python 3.11 on Apple Silicon. The CLI selects CUDA, MPS or CPU and downloads the pinned NVIDIA base checkpoint on first use. The GitHub checkout includes the two trained adapters.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python router.py triage --ticket "Please install a code editor and replace my cracked monitor."
```

```json
{
  "action": "review",
  "reason": "split_request",
  "next_step": "Separate the independent issues and route each ticket."
}
```

The CLI returns a decision for the caller to act on. For directly routable tickets it returns an action of `route` and the selected queue.

## Evaluate and train

```sh
python router.py evaluate-triage
python router.py train-triage --adapter ./retrained-triage
```

The four-queue pilot is also included. Use `predict --ticket "..."`, `evaluate` or `train` with the same script for that experiment. The training command writes weights, configuration and a per-ticket comparison to the selected adapter directory. [Pilot predictions](adapter/metrics.json) · [Triage predictions](triage_adapter/metrics.json)

## Model terms

The adapters are derived from NVIDIA Nemotron-Mini-4B-Instruct. The pinned upstream model card links the June 2024 NVIDIA Open Model License in its metadata and the August 2024 Community Model License in its body. Both documents accompany this release. [June agreement](nvidia-open-model-license-agreement-june-2024.pdf) · [August agreement](nvidia-community-model-license-aug2024.pdf) · [NVIDIA model card](https://huggingface.co/nvidia/Nemotron-Mini-4B-Instruct)
