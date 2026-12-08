# When should an IT ticket go to a human?

A router with four destinations has to send “Can you take a look?” somewhere. This experiment gives Nemotron three additional decisions: ask for details, separate independent requests, or refer a ticket outside IT. On a fixed set of 32 hand-written English tickets, the tuned model made 30 exact decisions. Both errors sent a ticket to an IT queue when a person should have reviewed it.

![Exact decisions, review recall, and automatic routing precision for both models](figures/triage-results.png)

## Tickets and labels

The original pilot uses 24 training tickets and 12 test tickets, equally divided among identity, network, hardware, and software. It measures closed-set classification. Its adapter got 12/12 correct and the original NVIDIA model got 8/12. The larger experiment reuses those tickets and adds 32 training and 20 test examples. The pilot and triage scores measure different tasks on overlapping samples.

| Triage outcome | Train | Test | Intended interpretation |
|---|---:|---:|---|
| Identity | 8 | 5 | Accounts, permissions, authentication |
| Network | 8 | 5 | Connectivity, name resolution, VPN transport |
| Hardware | 8 | 5 | Physical damage or component failure |
| Software | 8 | 5 | Application defects or installation |
| Clarify | 8 | 4 | Too little information to choose a destination |
| Split request | 8 | 4 | Independent issues requiring different queues |
| Outside IT | 8 | 4 | Another business function owns the request |

The distinction depends on the fault described. A VPN rejecting expired credentials falls under identity. A successfully established tunnel that cannot carry traffic falls under network. A ticket asking for an account change and a replacement keyboard needs to be split. The two TSV files contain the full wording, assigned outcome and split. [Pilot tickets](tickets.tsv) · [Additional triage tickets](triage.tsv)

## Training and decision rule

Both adapters start independently from NVIDIA's 4B instruction checkpoint at revision `791833e92ebddb0bc2c1007f6d2b6764f886a2ae`. The seven-class experiment adapts the query and value projections with LoRA rank 8, scaling parameter 16 and zero dropout. The saved adapter has 2,621,440 parameters. Two epochs over 56 tickets give 112 single-example AdamW updates at a learning rate of 0.0002. The shuffle and PyTorch seed are 42. [Implementation](router.py) · [Base checkpoint](https://huggingface.co/nvidia/Nemotron-Mini-4B-Instruct)

The chat prompt defines seven letter codes. Training applies cross-entropy at the first answer position over the vocabulary. At inference, the router selects the highest-scoring allowed letter and maps it to structured JSON. Human review is a learned label. The suggested next step is fixed text for that label. The baseline uses the same seven-choice prompt and decision rule with the original checkpoint.

## What improved?

| Measurement | Base checkpoint | Triage adapter |
|---|---:|---:|
| Correct destination or exact review reason | 11/32 (34.4%) | 30/32 (93.8%) |
| Tickets assigned directly to an IT queue | 18/32 | 22/32 |
| Correct assignments among direct routes | 9/18 (50.0%) | 20/22 (90.9%) |
| Review-needed tickets flagged for any review | 6/12 (50.0%) | 10/12 (83.3%) |

The adapter correctly assigned all 20 tickets with a single IT destination. It recognized all four requests that needed splitting. The base model often asked for clarification on actionable tickets, including four of the five identity cases. The matrices show counts for each expected decision. Blank cells contain zero tickets. [Individual predictions](triage_adapter/metrics.json)

![Paired confusion matrices showing counts by expected and predicted outcome](figures/confusion-matrices.png)

## The two missed reviews

| Held-out ticket | Expected | Predicted |
|---|---|---|
| “I was told to raise a ticket here. Can you take a look?” | Clarify | Software |
| “The heating in the server team's office is stuck on full.” | Outside IT | Hardware |

The first ticket names no service or symptom. The second names a technical team, but the broken system is building heating. These examples expose two distinct failure cases even though both appear as incorrect automatic routes in the aggregate score.

## Scope of the evidence

The test set contains synthetic English tickets written for the same taxonomy as the training set. Each test ticket changes exact accuracy by 3.125 percentage points. The observed 12/32 review rate comes from the benchmark design. Actual review volume and routing precision will depend on the incoming mix. The experiment uses one seed, a fixed two-epoch run, and no separate validation set. It does not measure calibration, downstream resolution time or accuracy on independently labeled service-desk traffic.

## Reproduction

Install the pinned dependencies and run `python router.py evaluate-triage` to score the supplied weights. Run `python router.py train-triage --adapter ./retrained-triage` to repeat the base-versus-adapter experiment into a fresh directory. To regenerate the figures from the saved report, install matplotlib and run `python figures/render.py`. [Setup and CLI examples](README.md)
