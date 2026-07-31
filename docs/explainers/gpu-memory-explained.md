# GPU memory and the silent slowdown, explained: a case study

Written 2026-07-30, during the incident it describes. The Qwen3-Reranker-8B
scoring run on the desktop RTX 3090 (24 GB) slowed from 29 minutes per
2,500-pair checkpoint to 55+ minutes with no error, no warning, and the GPU
reporting 100% utilization throughout. This doc explains what happened, how
it was diagnosed, and how to size local inference so it does not happen
again. It generalizes to any model on any consumer GPU.

## The two speeds of memory

A GPU computes only on data in its own VRAM. The 3090's VRAM feeds its cores
at roughly 900 GB/s. Everything else (system RAM, reached over PCIe) delivers
roughly 25-30 GB/s: about thirty times slower.

For large-model inference this matters more than compute. Scoring one batch
means streaming essentially ALL the model's weights (16 GB for an 8B model in
fp16) through the cores. From VRAM that is a fraction of a second; any part
of it living across the PCIe bus multiplies that part's cost by thirty.

## The silent failure: sysmem fallback

Historically, allocating more GPU memory than exists produced a loud
out-of-memory error. Recent NVIDIA Windows drivers changed the default:
when VRAM runs out, the driver quietly places the overflow in SYSTEM RAM
("shared GPU memory" in Task Manager) and pages it over PCIe on demand.

The run keeps going. No exception, no log line. The GPU even reports 100%
utilization, because "utilization" measures whether work is scheduled, not
whether the cores are fed; they spend most of each second stalled waiting
for spilled bytes. The only honest signals are throughput (which cratered)
and the Task Manager "Shared GPU memory" graph (which read 10.5 GB during
the incident, against a 34.1 GB total working set on a 24 GB card).

The slowdown also worsens over time: allocator fragmentation grows as a long
run proceeds, so the spilled fraction (and the crawl) increases. Checkpoint
1 took 29 minutes; checkpoint 2 took roughly twice that. A run that starts
acceptable can degrade for hours while looking "busy."

Windows exposes the diagnosis for free: Task Manager > Performance > GPU.
Dedicated GPU memory pegged at the card's limit PLUS nonzero and growing
Shared GPU memory equals oversubscription. That one screenshot outranks any
amount of nvidia-smi staring (nvidia-smi shows only the dedicated side).

An optional loud-failure switch exists: the NVIDIA app's per-program "CUDA -
Sysmem Fallback Policy" set to "Prefer No Sysmem Fallback" restores the old
behavior, turning an oversized workload into an immediate OOM error instead
of a silent crawl. For batch-size tuning, loud is exactly what you want.

## Sizing a workload: arithmetic first, then confirm

The working set of transformer inference is, to first order:

    weights (fixed) + activations (scales with batch size x sequence length)

and the goal is total < VRAM, with a gigabyte or two of headroom for the
allocator, the display, and other processes.

Worked example from the incident, all numbers observed:

- 8B model, fp16: ~16 GB of weights. On a 24 GB card that leaves ~7 GB for
  activations.
- Batch 32 produced a ~34 GB working set, so activations were ~18 GB, or
  ~0.55 GB per sample (long sequences: query + full abstract, padded to the
  longest in the batch).
- Budget: 7 / 0.55 = batch ~12. So batch 16 looks borderline, batch 8 safe.

Then confirm with one or two trials, watching Shared GPU memory for the
first few minutes: near zero means fully resident, done; climbing means step
down once more. This converges in two attempts, which is not "trial and
error" so much as arithmetic with a verification step.

**And the verification step matters, because this model is deliberately
crude.** In the incident it predicted batch 16 would not fit; batch 16 then
ran fully resident at 22.3/24.0 GB with 1.7 GB to spare. The reason is
padding, the same non-linearity described above: per-sample cost is not a
constant. A batch of 32 pads every sample to the longest of 32 draws, while
a batch of 16 pads to the longest of 16, which is shorter in expectation.
So a per-sample figure measured at batch 32 OVERESTIMATES the cost at batch
16. That error direction is the useful part: the linear model is
conservative, which is what you want from a first guess, and the gap
between its prediction and reality is exactly why the empirical check is
not optional.

Two intuitions worth keeping:

- **A smaller resident batch beats a larger spilled one, always.** Batch
  size buys parallel efficiency only while the working set stays in VRAM;
  the moment it spills, the PCIe tax dwarfs any batching gain. There is no
  crossover where spilling wins.
- **fp16 (or bf16/int8) is the first lever, batch the second.** Halving
  weight bytes frees more room than any batch adjustment; this run was
  already fp16, which is why batch size was the remaining knob.

## Why the 4B was fine and the 8B was not

Same code, same pairs, same batch size. The 4B's weights (~8 GB) plus its
smaller per-sample activations landed the working set at ~24 GB: the card's
edge, with little or no spill, and the run held ~370 pairs/minute for 2.5
hours. The 8B doubled the weight bytes AND grew each sample's activations,
landing at ~34 GB: 10 GB over. Half the model sizes, all of the difference.
The lesson: a batch size validated on one model says nothing about a larger
one; every (model, GPU) pair gets its own arithmetic.

## The observability lesson

The incident was invisible for an hour because the tool printed nothing
between checkpoints (fixed the same night: a heartbeat line every ~10
batches with a timestamp, pairs/s, and ETA). The general rule, which is also
this project's CLAUDE.md rule about long-running work: silence reads as
hung, and worse, silence hides degradation. A visible rate turns "is it
slow?" from an hour-long checkpoint wait into a glance, and a rate that
decays over minutes is precisely the fingerprint that distinguishes memory
pressure (progressive) from a content-heavy chunk (flat but slower).

Throughput is the only metric that cannot lie about whether the GPU is
actually fed. Utilization and temperature kept claiming the incident run was
healthy. Power, in hindsight, was telling the truth the whole time; the next
section is how to read it.

## The power-draw tell, and what tuning can and cannot buy

A compute-limited GPU pulls toward its power cap. The incident run reported
100% utilization while drawing ~190 W on a 350 W card: cores scheduled but
starved, spending most of each cycle waiting on memory. **Low power draw at
full utilization is the one-glance diagnostic for a bandwidth-bound
workload**, and large-model inference is usually bandwidth-bound: every
batch streams all 16 GB of weights through the cores, so the ceiling is how
fast VRAM can feed them, not how fast they can multiply.

That diagnosis sorts the tuning menu cleanly. For a bandwidth-bound run,
these knobs do nothing: raising the power limit (the run is far below the
cap), core overclocks (faster cores wait faster), and spending the last
gigabyte of VRAM headroom on a bigger batch (batching gains are single-digit
percent; the re-spill they risk costs 3-5x, and headroom exists to absorb
allocator fragmentation over a long run). A VRAM overclock does target the
real bottleneck, but GDDR6X pushed past stability silently error-corrects
and retries, which can LOWER net throughput while showing no errors; a small
maybe is a poor trade against an overnight crash.

The levers that genuinely move a bandwidth-bound workload change the work,
not the card: quantization (int8 halves the bytes streamed per pass, at the
price of being a DIFFERENT model whose scores fork the cache; a deliberate
experiment, not a mid-run switch) and length-sorted batching (grouping
similar-length texts so batches stop padding everything to the longest
member; a future `rerank-score` improvement worth an estimated 15-25% on
mixed-length corpora).

## Hardening: from correct sizing to automatic recovery

Sizing arithmetic gives a good starting batch, but variable-length inputs
make any fixed choice a bet: batches pad to their longest member, so memory
per batch varies, and allocator fragmentation grows over a long run. The
batch that fits for twenty minutes can OOM in hour three. Sizing for the
worst-case batch wastes throughput on every normal one.

The better posture is three layers, each turning a worse failure into a
cheaper one:

1. **Make failure loud.** The driver's sysmem fallback policy set to "prefer
   no fallback" converts a silent 30x slowdown into an immediate
   OutOfMemoryError. You cannot recover from a failure you cannot see.
2. **Make failure cheap.** Frequent checkpoints with content-addressed
   resume mean a dead run loses minutes, and a restart skips everything
   already done.
3. **Make failure self-correcting.** Catch the OOM at the scoring call,
   clear the allocator pool, halve the batch size, and retry the SAME
   batch; nothing is lost, and the reduction sticks so the run does not
   thrash against the ceiling. Non-memory errors still re-raise: a CUDA
   assert should kill the run, not be retried.

With all three in place the sizing decision inverts: start at the
optimistic batch size and let the run find its own ceiling. This repo's
implementation is ~15 lines (`_score_with_backoff` in rerank.py), and it
paid for itself the night it was written: relaunched at batch 16, one
long-document batch tripped OOM twenty minutes in, the run printed
`cuda oom: retrying at batch size 8` and continued without losing a pair.

One caveat for eval work, stated carefully because the tempting version of
it is wrong: changing batch size changes scores slightly (padding and
accumulation order differ), and at fp16, whose relative epsilon is around
1e-3, that difference is orders of magnitude too large for a 6-decimal
rounding grid to absorb. Rounding does not make a mid-run batch change
invisible. What makes the backoff SAFE is that it happens on the far side
of the determinism boundary: these scores are computed once and committed,
the cache's content hash is what downstream runs pin, and nothing ever
re-derives a score to compare against. A self-adjusting batch size is fine
wherever results are committed rather than recomputed; it would NOT be fine
in a path that expects two runs to agree bit-for-bit.

## Epilogue: the resolution, by the numbers

Three phases of the same 8B workload, one corpus, one card:

| phase | batch | residency | throughput |
|---|---|---|---|
| spilled | 32 | ~10 GB in system RAM | 1.4 pairs/s, decaying toward 0.8 |
| resident | 16 | 22.3/24.0 GB, 0.1 GB shared | 4.2-4.4 pairs/s at first measure |
| resident, after backoff | 8 (auto) | comfortable headroom | ~6.5 pairs/s sustained |

Two things in that table are worth not glossing over. First, the recovery
from spilling is 3-5x, and it came from making the working set FIT, not
from any tuning knob. Second, the fastest phase is the smallest batch,
which looks backwards until you account for padding: smaller batches waste
less compute padding short documents up to the longest member, and the
fresh process carried none of the earlier run's allocator fragmentation.
Batch size was never the throughput lever in either direction; residency
was, and padding waste was the tiebreaker. The unspent VRAM headroom is not
waste either; it is what keeps hour eight looking like hour one.
