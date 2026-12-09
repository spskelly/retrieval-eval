# Dense retrieval, explained: embeddings, vector width, and the dimension ladder

Written 2026-07-30. Companion to `docs/explainers/reranker-explained.md` (the stage that
sits on top of this one) and `docs/explainers/metrics-explained.md` (how the output gets
scored). Implementation: `retrieval_eval/dense.py` and `embed.py`.

## What an embedding is

An embedding model reads a text and outputs a fixed-length list of numbers
(here 1,536 for text-embedding-3-small, 3,072 for 3-large): coordinates of a
point in a high-dimensional space. The model was trained so that texts that
belong together (a question and a passage answering it) land near each other,
and unrelated texts land far apart. "Near" is measured by cosine similarity,
and since every vector here is normalized to length 1, cosine is just the
dot product.

That one property is the entire retrieval mechanism: embed all 5,183
abstracts once, embed the query at search time, and relevance-as-geometry
makes ranking the corpus a single matrix-vector multiply. No index
structure, no keywords, no vocabulary matching. The trade it makes is
described in the reranker doc: each text is compressed alone, before knowing
what will be asked of it.

## The cache: embed once, retrieve forever

Embedding costs an API call per text, so it happens exactly once per model
(`retrieval-eval embed`, the only OpenAI consumer), and the result is committed:
a float16 matrix (one l2-normalized row per text) plus a sidecar mapping
sha256(text) to row index. Content addressing by text hash means the cache
does not care what file or dataset a text came from; if the bytes match, the
vector is found. Growing the query set extends the cache incrementally, with
old rows verified byte-identical.

Eval time never touches a model or the network: look up rows, dot product,
rank. The file format is deliberately boring (raw .npy plus JSON, not .npz,
because .npz is a zip that embeds timestamps and would break byte-stable
git diffs).

## Matryoshka: one cache, every width

`--dim 256` does not use a different model or a different cache. Modern
OpenAI embeddings are trained with Matryoshka representation learning: the
model is optimized so that every PREFIX of the vector is itself a working
embedding. The first 256 numbers carry the coarsest, most important
structure; later numbers add progressively finer distinctions. (Hence the
name: nested dolls.)

So the dense retriever takes the committed 3,072-wide vectors, keeps the
first `dim` numbers, re-normalizes to length 1, and retrieves with that
([dense.py] truncate + renormalize at load). One committed cache yields the
entire width ladder (256 / 768 / 1536 / 3072) for free, which turns "how
wide should our vectors be" from a re-embedding project into an afternoon
of eval runs. Asking for a width above the cache's native dimension is
refused rather than padded.

Intuition for what width buys: resolution. Few dimensions can separate
"about homelessness" from "about influenza"; separating two similar
abstracts that differ in one methodological detail needs the fine
coordinates. Returns diminish because the coarse structure does most of the
ranking work on most queries.

## What the ladder measured (the campaign's most deployable findings)

- Within one model, width has diminishing returns: small@256 keeps ~95% of
  small@1536's nDCG.
- Across models at EQUAL width, the better encoder wins big: 3large@1536
  0.7701 vs small@1536 0.7296 on test-300.
- The crossover: **3large@256 matches small@1536** (0.7295 vs 0.7296 on
  SciFact test-300). A better model at one sixth the storage matches the
  lesser model, so when choosing between a wider cheap model and a narrower
  good one, take the narrower good one. Worth stating precisely, since the
  numbers invite over-reading: a 0.0001 gap on one corpus at n=300 is
  parity within the eval's resolution, not exact equality as a property of
  the models. The portable claim is "roughly ties"; the coincidence of the
  fourth decimal is not evidence of anything, and confirming even the
  rough version would need a second corpus this project has not run.
- Width is a real quality lever at the top too: 3large@3072 beat 3large@1536
  and became the confirmed champion (0.777).
- And the capstone (see the findings doc): 3large@256 PLUS a top-20 rerank
  blend recovers full-width quality entirely. A 12x smaller vector store,
  no measurable loss on either split. Width can be traded for a second-stage
  judge.

The practical sizing recipe that falls out: pick the best encoder you can
afford, store the narrowest width that your reranker can repair, and spend
the saved storage budget on nothing, because the eval just showed you it
was free.

## The determinism details that make dense runs reproducible

Cosine scores are rounded to 6 decimals before ranking, and remaining ties
break lexicographically by doc_id ([dense.py] retrieve). Without this,
last-bit float differences across BLAS builds or CPUs could flip near-ties
and make two machines disagree about rank 10 versus rank 11. With it, the
desktop reproduced the laptop's committed baselines byte-identically on
first try. Float noise exists; the design keeps it below the resolution at
which anything is decided.
