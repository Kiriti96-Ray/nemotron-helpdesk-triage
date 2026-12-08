# Four-queue pilot

This rank-8 LoRA adapter selects one of four IT queues for each ticket. Run `python router.py evaluate` from the project root to reproduce the pilot evaluation. The adapter classified 12/12 synthetic test tickets correctly. The original checkpoint classified 8/12 correctly. [Predictions](metrics.json) · [Full experiment report](../REPORT.md)
