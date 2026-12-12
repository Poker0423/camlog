# One-command reproduction of camlog's numbers. See docs/REPRODUCE.md for hardware, timings and expected numbers.
#
#   make setup                     install camlog (+ model, data, plots, results, demo, dev extras) and the official benchmark code
#                                  (TORCH_INDEX=https://download.pytorch.org/whl/cpu: CPU-only PyTorch, much smaller)
#   make data-bench                download + verify CameraLogBench only (enough for reproduce-small)
#   make data                      data-bench + Poly Haven HDRIs and training crops (needed to train)
#   make reproduce                 everything except paid agent calls (agent results come from results/agent/)
#   make reproduce-small CKPT=...  CPU check (about a minute): formula baseline + specialist on real_dev vs tests/expected
#                                  (without CKPT: split + formula baseline only)
#
# Variables (override on the command line, e.g. `make train RUNS=/scratch/runs DEVICE=cuda:1`):
PYTHON     ?= python
DATA_ROOT  ?= data/CameraLogBench
TRAIN_ROOT ?= data_train
RUNS       ?= runs
SPLITS     ?= splits
DEVICE     ?= cuda
WORKERS    ?= 8
CKPT       ?= $(RUNS)/model/camera_both/ckpt.pt
PRECISION  ?= bf16
SMALL      ?= $(RUNS)/reproduce_small
FIGURES    ?= $(RUNS)/figures
STATS      ?= $(RUNS)/stats
# Commit of github.com/MediaStorm-Tech/MediaStormBench the recorded numbers were computed with.
BENCH_REF  ?= baf2ab1fcbf7f78cb845ac20c30e55b6b1f30459
# Optional PyTorch wheel index for `make setup`, e.g. https://download.pytorch.org/whl/cpu (empty: PyPI's default build)
TORCH_INDEX ?=

A      := $(DATA_ROOT)/annotations
CROPS  := $(TRAIN_ROOT)/crops
SEEDS  := camera_both camera_both_s1 camera_both_s2
EXTRA_SEEDS := camera_both_s3 camera_both_s4  # trained later, for the seed spread only
ABLATIONS := formula_both exposure_both camera_hist camera_image camera_both_long
AGENT_RESULTS := test/test__opus_med test/test__sol_med test/test__opus_high test/test__opus_low \
                 test/test__opus_med_single agent/dev__opus agent/dev__opus_med agent/dev__sol_med \
                 extra/chart_reencode__opus_med extra/chart_reencode__opus_high
EVAL_DEV := real_dev=$(SPLITS)/real_dev.jsonl synth_scene=$(A)/synth_scene.jsonl \
            real_chart=$(A)/real_chart.jsonl reencode=$(A)/reencode.jsonl
SPECIALISTS := $(foreach r,$(SEEDS),$(RUNS)/model/$(r))

.PHONY: help followup overview-figure setup data data-bench split baseline train ablations seeds-extra scaling ablation-tables robustness v2-dev eval agent-results agent-dev agent-test analysis analysis-dev figures \
        report-tables permutation-check report report-pdf site reproduce reproduce-small env-info lint lint-ci test check-docs model-card demo-media \
        social-preview

help:  ## list the targets
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-16s %s\n", $$1, $$2}'

# One pip call, so that pip resolves cameralogbench's and camlog's requirements together (two calls downloaded
# OpenCV 5 for cameralogbench, then replaced it with the 4.x that camlog pins). With TORCH_INDEX, PyTorch comes
# from that index first; pip then keeps it because it satisfies camlog's `torch>=2.2`.
setup:  ## pip install camlog with all extras + the official cameralogbench package (pinned commit)
	$(if $(TORCH_INDEX),$(PYTHON) -m pip install --index-url $(TORCH_INDEX) torch torchvision)
	$(PYTHON) -m pip install -e ".[model,data,plots,results,demo,dev]" \
	    "cameralogbench @ git+https://github.com/MediaStorm-Tech/MediaStormBench.git@$(BENCH_REF)#subdirectory=CameraLogBench"

data-bench:  ## download + verify CameraLogBench only (pinned revision, about 3.3 GB); enough for reproduce-small
	$(PYTHON) scripts/download_data.py --data-root $(DATA_ROOT) --workers $(WORKERS)

data:  ## download + verify CameraLogBench (pinned revision), fetch Poly Haven HDRIs, cut training crops
	$(PYTHON) scripts/download_data.py --data-root $(DATA_ROOT) --hdri-root $(TRAIN_ROOT)/hdri --crops-root $(CROPS) \
	    --workers $(WORKERS)

split:  ## real -> real_dev / real_test (seeded) and check the files are byte-identical to the recorded split
	$(PYTHON) -m camlog.split --annotations $(A)/real.jsonl --out-dir $(SPLITS)
	$(PYTHON) -m camlog.reproduce check --split-dir $(SPLITS)

# Targets that read the test slice build the split first if it is missing (reproduce-small writes its own copy
# under SMALL, so `make reproduce-small report-tables` would otherwise fail on a fresh clone).
$(SPLITS)/real_test.jsonl:
	$(MAKE) --no-print-directory split

# formula baseline (CPU, minutes): every official subset, plus the held-out test slice used in the report
baseline: $(SPLITS)/real_test.jsonl  ## training-free formula baseline on every subset and on real_test (CPU)
	@mkdir -p $(RUNS)/baseline $(RUNS)/test
	for s in real real_chart synth_scene reencode; do \
	  $(PYTHON) -m cameralogbench.evidence --annotations $(A)/$$s.jsonl --data-root $(DATA_ROOT) \
	      --workers $(WORKERS) --out $(RUNS)/baseline/$${s}__formula.jsonl && \
	  $(PYTHON) -m cameralogbench.eval.score --annotations $(A)/$$s.jsonl \
	      --results $(RUNS)/baseline/$${s}__formula.jsonl --report $(RUNS)/baseline/$${s}_report || exit 1; \
	done
	for p in blind:none patches:synth_chart; do n=$${p%%:*}; \
	  $(PYTHON) -m cameralogbench.evidence --annotations $(A)/synth_chart.jsonl --data-root $(DATA_ROOT) \
	      --patches $${p##*:} --workers $(WORKERS) --out $(RUNS)/baseline/synth_chart_$${n}__formula.jsonl && \
	  $(PYTHON) -m cameralogbench.eval.score --annotations $(A)/synth_chart.jsonl \
	      --results $(RUNS)/baseline/synth_chart_$${n}__formula.jsonl --report $(RUNS)/baseline/synth_chart_$${n}_report \
	      || exit 1; \
	done
	$(PYTHON) -m cameralogbench.evidence --annotations $(SPLITS)/real_test.jsonl --data-root $(DATA_ROOT) \
	    --workers $(WORKERS) --out $(RUNS)/test/test__formula.jsonl
	$(PYTHON) -m cameralogbench.eval.score --annotations $(SPLITS)/real_test.jsonl \
	    --results $(RUNS)/test/test__formula.jsonl --report $(RUNS)/test/test_report_formula

# specialist: synthetic renders only, 20k steps, evaluated on the dev slice and the benchmark's synthetic/chart sets.
# A run whose ckpt.pt exists is not retrained.
seed_of = $(if $(filter camera_both,$(1)),0,$(patsubst camera_both_s%,%,$(1)))
$(foreach r,$(SEEDS) $(EXTRA_SEEDS),$(RUNS)/model/$(r)/ckpt.pt): $(RUNS)/model/%/ckpt.pt:
	$(PYTHON) -m camlog.train --crops $(CROPS) --arm camera --branches both --seed $(call seed_of,$*) --steps 20000 \
	    --device $(DEVICE) --out $(RUNS)/model/$* --eval $(EVAL_DEV) --data-root $(DATA_ROOT)

train: $(foreach r,$(SEEDS),$(RUNS)/model/$(r)/ckpt.pt)  ## train the specialist, 3 seeds (GPU, ~30 min each on an RTX 5090)

ablations:  ## dev-only ablations: training arm, branches, longer run (GPU, ~30-60 min each)
	@set -e; for r in $(ABLATIONS); do \
	  [ -f $(RUNS)/model/$$r/ckpt.pt ] && continue; \
	  case $$r in formula_both) args="--arm formula --branches both";; exposure_both) args="--arm exposure --branches both";; \
	    camera_hist) args="--arm camera --branches hist";; camera_image) args="--arm camera --branches image";; \
	    camera_both_long) args="--arm camera --branches both --steps 40000";; esac; \
	  $(PYTHON) -m camlog.train --crops $(CROPS) $$args --device $(DEVICE) --out $(RUNS)/model/$$r \
	      --eval $(EVAL_DEV) --data-root $(DATA_ROOT); \
	done

seeds-extra: $(foreach r,$(EXTRA_SEEDS),$(RUNS)/model/$(r)/ckpt.pt)  ## seeds 3 and 4 of the frozen config, for the seed spread (GPU)

scaling:  ## dev-only data scaling: 25 % / 50 % of the training panoramas, seed 0, same steps (GPU, ~30 min each)
	@set -e; for f in 25 50; do \
	  [ -f $(RUNS)/model/scale_$$f/ckpt.pt ] && continue; \
	  $(PYTHON) -m camlog.train --crops $(CROPS) --arm camera --branches both --seed 0 --steps 20000 \
	      --crop-fraction 0.$$f --device $(DEVICE) --out $(RUNS)/model/scale_$$f --eval $(EVAL_DEV) --data-root $(DATA_ROOT); \
	done

# Seed spread, data scaling, temperature scaling (fitted on real_dev) and the dev side of the 5-seed ensemble; the
# test slice is never read (the ensemble's single test evaluation is `python -m camlog.ensemble test`, run once).
ablation-tables:  ## docs/tables/{seed_spread,data_scaling,calibration,ensemble_dev}.md + docs/stats + docs/figures (calibration logits: GPU or CPU)
	$(PYTHON) scripts/seed_spread.py --runs $(RUNS)
	$(PYTHON) scripts/data_scaling.py --runs $(RUNS)
	$(PYTHON) -m camlog.calibration logits --runs $(RUNS) --data-root $(DATA_ROOT) --device $(DEVICE) --sets $(EVAL_DEV)
	$(PYTHON) -m camlog.calibration report --runs $(RUNS)
	$(PYTHON) -m camlog.ensemble dev --runs $(RUNS)

# The 5 seed checkpoints under delivery degradations (JPEG, H.264, downscaling, noise, exposure, contrast curve) on
# real_dev and the synthetic sets; the test slice is never read. evaluate needs ffmpeg with libx264.
robustness:  ## docs/tables/robustness.md + docs/stats + docs/figures (GPU if >= 12 GB free, else CPU; ~10 min on a 5090)
	@[ -f $(RUNS)/robustness/results.json ] || $(PYTHON) scripts/robustness.py evaluate --runs $(RUNS) \
	    --data-root $(DATA_ROOT) --splits $(SPLITS) --out $(RUNS)/robustness/results.json
	$(PYTHON) scripts/robustness.py report --results $(RUNS)/robustness/results.json

# Specialist v2, part 1 (dev only): three training-data variants of the frozen config (seed 0), each on real_dev
# and the synthetic sets, plus real_dev re-delivered as JPEG / H.264; compared with the v1 seeds by
# scripts/v2_dev.py (needs the v1 robustness results, `make robustness`). The test slice is never read.
V2_VARIANTS := v2_codec:--codec-aug=0.5 v2_optics:--optics-aug=0.5 v2_graded:--graded-negatives=0.5
v2-dev:  ## docs/tables/v2_dev.md + docs/stats/v2_dev.json: v2 variants vs the v1 seeds on dev (GPU, ~30 min each)
	@set -e; for v in $(V2_VARIANTS); do n=$${v%%:*}; f=$${v#*:}; \
	  [ -f $(RUNS)/model/$$n/ckpt.pt ] || $(PYTHON) -m camlog.train --crops $(CROPS) --arm camera --branches both \
	      --seed 0 --steps 20000 $$f --device $(DEVICE) --out $(RUNS)/model/$$n --eval $(EVAL_DEV) --data-root $(DATA_ROOT); \
	  [ -f $(RUNS)/robustness_v2/$$n.json ] || $(PYTHON) scripts/robustness.py evaluate --runs $(RUNS) \
	      --data-root $(DATA_ROOT) --splits $(SPLITS) --models $$n --kinds jpeg h264 --out $(RUNS)/robustness_v2/$$n.json; \
	done
	$(PYTHON) scripts/v2_dev.py --runs $(RUNS)

# The frozen specialists on the held-out test slice. This is the one-time final evaluation of the report: run it to
# reproduce, never to tune (tuning uses real_dev only).
eval: train  ## evaluate the 3 frozen specialists on real_test (+ dev and the synthetic sets) (GPU)
	@set -e; for r in $(SEEDS); do \
	  $(PYTHON) -m camlog.train --crops $(CROPS) --out $(RUNS)/model/$$r --eval-only --device $(DEVICE) \
	      --eval $(EVAL_DEV) real_test=$(SPLITS)/real_test.jsonl --data-root $(DATA_ROOT); \
	done

# Recorded agent results ship in results/agent/ without benchmark labels; restore adds the labels back from your
# copy of the annotations. An existing file (e.g. from your own agent-test run) is never overwritten.
agent-results:  ## restore the recorded agent results (results/agent/) into RUNS
	@set -e; for f in $(AGENT_RESULTS); do \
	  if [ -f $(RUNS)/$$f.jsonl ]; then echo "keep existing $(RUNS)/$$f.jsonl"; continue; fi; \
	  $(PYTHON) -m camlog.results restore results/agent/$$(basename $$f).jsonl \
	      --annotations $(A)/real.jsonl $(A)/real_chart.jsonl $(A)/reencode.jsonl --out $(RUNS)/$$f.jsonl; \
	done

# ---- paid agent runs: OFF by default. They call Claude Code / Codex CLIs on your subscription and use its quota
# (the test run is 3528 calls). Set AGENT_OK=yes to run, and CAMLOG_CLAUDE / CAMLOG_CODEX to the CLI binaries.
agent-guard = @if [ "$(AGENT_OK)" != "yes" ]; then \
	echo "refusing: this target calls paid model CLIs (Claude Code / Codex) and costs quota."; \
	echo "The recorded results are used instead (make agent-results). To run anyway: make $@ AGENT_OK=yes"; exit 1; fi

agent-dev:  ## [PAID, off by default] agent arms on real_dev: Opus 5.5 and GPT-6.2 Sol, medium effort
	$(agent-guard)
	@mkdir -p $(RUNS)/agent
	for arm in full expert view; do \
	  CAMLOG_CKPT=$(RUNS)/model/camera_both/ckpt.pt $(PYTHON) -m camlog.agent_cli --backend claude \
	      --annotations $(SPLITS)/real_dev.jsonl --data-root $(DATA_ROOT) --model claude-opus-5-5 --effort medium \
	      --arms $$arm --tasks curve curve_absent --rotations 2 --workers 4 \
	      --traces $(RUNS)/agent/traces_dev_opus_med --out $(RUNS)/agent/dev__opus_med.jsonl || exit 1; \
	  CAMLOG_CKPT=$(RUNS)/model/camera_both/ckpt.pt $(PYTHON) -m camlog.agent_cli --backend codex \
	      --annotations $(SPLITS)/real_dev.jsonl --data-root $(DATA_ROOT) --model gpt-6.2-sol --effort medium \
	      --arms $$arm --tasks curve curve_absent --rotations 1 --workers 2 \
	      --traces $(RUNS)/agent/traces_dev_sol_med --out $(RUNS)/agent/dev__sol_med.jsonl || exit 1; \
	done

# Sol ran later, on one option order (order 0, the prompt Opus also saw), arms in priority order for its quota.
agent-test:  ## [PAID, off by default] the frozen agent arms (Opus 5.5, GPT-6.2 Sol) on real_test, once
	$(agent-guard)
	@mkdir -p $(RUNS)/test
	CAMLOG_CKPT=$(RUNS)/model/camera_both/ckpt.pt $(PYTHON) -m camlog.agent_cli --backend claude \
	    --annotations $(SPLITS)/real_test.jsonl --data-root $(DATA_ROOT) --model claude-opus-5-5 --effort medium \
	    --arms view full expert --tasks curve curve_absent --rotations 2 --workers 6 \
	    --traces $(RUNS)/test/traces_opus_med --out $(RUNS)/test/test__opus_med.jsonl
	for arm in expert full view; do \
	  CAMLOG_CKPT=$(RUNS)/model/camera_both/ckpt.pt $(PYTHON) -m camlog.agent_cli --backend codex \
	      --annotations $(SPLITS)/real_test.jsonl --data-root $(DATA_ROOT) --model gpt-6.2-sol --effort medium \
	      --arms $$arm --tasks curve curve_absent --rotations 1 --workers 2 \
	      --traces $(RUNS)/test/traces_sol_med --out $(RUNS)/test/test__sol_med.jsonl || exit 1; \
	done

# ---- analysis of the test slice: clip-bootstrap CIs, paired tests, selective prediction (CPU, seconds)
# Inputs that are not in the repository: the formula baseline on real_test (`make baseline`, CPU) and the specialist
# predictions (`make train eval`, GPU; or the published checkpoints, `camlog fetch-weights --all`). Fail early with that hint instead of
# a Python traceback.
ANALYSIS_INPUTS := $(RUNS)/test/test__formula.jsonl \
                   $(foreach r,$(SPECIALISTS),$(r)/preds_real_dev.jsonl $(r)/preds_real_test.jsonl)
need-analysis-inputs = @missing=; for f in $(ANALYSIS_INPUTS); do [ -f "$$f" ] || missing="$$missing $$f"; done; \
	if [ -n "$$missing" ]; then echo "missing inputs:$$missing"; \
	echo "test__formula.jsonl comes from 'make baseline' (CPU), preds_real_*.jsonl from 'make train eval' (GPU)."; \
	echo "See 'Rebuilding the docs tables' in docs/REPRODUCE.md."; exit 1; fi

# Opus ran 2 option orders on test, GPT-6.2 Sol 1 (order 0). test = Opus averaged over both orders; test_r0 = order 0
# only, the identical prompt for both models (the pairing for Opus vs Sol). All three arms of both models are complete;
# TEST_EXCLUDE=sys:arm drops an unfinished arm from the scores (empty by default).
TEST_EXCLUDE ?=
TEST_ANALYSIS = $(PYTHON) -m camlog.analysis --split test \
    --agent $(RUNS)/test/test__opus_med.jsonl $(RUNS)/test/test__sol_med.jsonl \
    $(if $(TEST_EXCLUDE),--exclude $(TEST_EXCLUDE)) \
    --formula $(RUNS)/test/test__formula.jsonl --specialist $(SPECIALISTS)

analysis: agent-results  ## statistics: per-clip bootstrap CIs, paired tests, selective prediction
	$(need-analysis-inputs)
	@mkdir -p $(RUNS)/analysis
	$(TEST_ANALYSIS) --out $(RUNS)/analysis/test
	$(TEST_ANALYSIS) --rotation 0 --out $(RUNS)/analysis/test_r0 > /dev/null
	$(PYTHON) -m camlog.selective --specialist $(SPECIALISTS) --agent $(RUNS)/test/test__opus_med.jsonl \
	    --out $(RUNS)/analysis/selective_test

# ---- the dev slice: Opus 5.5 (2 option orders) vs GPT-6.2 Sol (1 order), with coverage / latency / token tables.
# The formula baseline on real_dev is the dev part of the full real-subset run (`make baseline`); dev_r0 keeps only
# option order 0 of the LLM arms, which is the same prompt for both models.
DEV_ANALYSIS = $(PYTHON) -m camlog.analysis --split dev \
    --agent $(RUNS)/agent/dev__opus_med.jsonl $(RUNS)/agent/dev__sol_med.jsonl \
    --formula $(RUNS)/baseline/real__formula.jsonl --only-clips $(SPLITS)/real_dev.jsonl \
    --specialist $(SPECIALISTS) --usage

analysis-dev: agent-results  ## dev-slice statistics incl. Sol -> RUNS/analysis/dev{,_r0}.{md,json}, FIGURES/dev_*
	@mkdir -p $(RUNS)/analysis $(FIGURES)
	$(DEV_ANALYSIS) --out $(RUNS)/analysis/dev > /dev/null
	$(DEV_ANALYSIS) --rotation 0 --out $(RUNS)/analysis/dev_r0 > /dev/null
	$(PYTHON) -m camlog.figures $(RUNS)/analysis/dev.json --split dev --prefix dev_ --out $(FIGURES)
	@for f in dev.md dev_r0.md; do \
	  if cmp -s $(RUNS)/analysis/$$f docs/stats/$$f; then echo "$$f: identical to docs/stats/$$f"; \
	  else echo "$$f: differs from docs/stats/$$f"; fi; \
	done

# ---- follow-up studies of the frozen systems, from recorded outputs only (no model call, no GPU; seconds).
# Effort: Opus at low / medium / high effort on the test slice, paired on clips and option orders (low ran the
# expert arm only and answered 39 % of the questions; a question without a valid answer counts as wrong). Frames:
# the expert arm at medium effort on the middle frame only vs the default three frames. Generalisation: Opus
# (medium, all arms; high, expert arm) on the benchmark's real_chart and reencode subsets vs the specialist seeds
# (preds_<subset>.jsonl, written by `make train`) and the formula baseline (`make baseline`). The per-call traces
# (not shipped) add model time and thinking tokens; without them docs/stats/effort_traces.* stays as recorded.
TRACES_EFFORT := low=$(RUNS)/test/traces_opus_low medium=$(RUNS)/test/traces_opus_med high=$(RUNS)/test/traces_opus_high
followup: agent-results  ## effort, frames, generalisation -> STATS/{effort_test,frames_test,generalisation}.*, FIGURES (STATS=docs/stats FIGURES=docs/figures: update the docs)
	@mkdir -p $(STATS) $(FIGURES)
	$(PYTHON) -m camlog.followup effort --run low=$(RUNS)/test/test__opus_low.jsonl \
	    --run medium=$(RUNS)/test/test__opus_med.jsonl --run high=$(RUNS)/test/test__opus_high.jsonl \
	    --out $(STATS)/effort_test > /dev/null
	$(PYTHON) -m camlog.followup frames --run k3=$(RUNS)/test/test__opus_med.jsonl \
	    --run single=$(RUNS)/test/test__opus_med_single.jsonl --arms expert --out $(STATS)/frames_test > /dev/null
	$(PYTHON) -m camlog.followup generalisation --agent $(RUNS)/extra/chart_reencode__opus_med.jsonl \
	    $(RUNS)/extra/chart_reencode__opus_high.jsonl --annotations $(A)/real_chart.jsonl $(A)/reencode.jsonl \
	    --formula $(RUNS)/baseline/real_chart__formula.jsonl $(RUNS)/baseline/reencode__formula.jsonl \
	    --specialist $(SPECIALISTS) --test-stats docs/stats/test.json --effort-stats $(STATS)/effort_test.json \
	    --out $(STATS)/generalisation > /dev/null
	@if [ -d $(RUNS)/test/traces_opus_low ] && [ -d $(RUNS)/test/traces_opus_med ] && [ -d $(RUNS)/test/traces_opus_high ]; then \
	  $(PYTHON) -m camlog.followup traces $(foreach r,$(TRACES_EFFORT),--run $(r)) \
	      --records low=$(RUNS)/test/test__opus_low.jsonl --out $(STATS)/effort_traces > /dev/null; \
	else echo "no per-call traces in $(RUNS)/test: effort_traces not rebuilt (docs/stats/effort_traces.* is the record)"; fi
	$(PYTHON) -m camlog.followup figures --generalisation $(STATS)/generalisation.json \
	    --effort $(STATS)/effort_test.json --out $(FIGURES)
	@for f in generalisation.md effort_test.md frames_test.md; do \
	  if cmp -s $(STATS)/$$f docs/stats/$$f; then echo "$$f: identical to docs/stats/$$f"; \
	  else echo "$$f: differs from docs/stats/$$f"; fi; \
	done

overview-figure:  ## docs/figures/overview.png, the README's pipeline figure (clip counts from docs/stats)
	$(PYTHON) scripts/overview_figure.py

figures:  ## report figures (needs matplotlib) -> FIGURES (make figures FIGURES=docs/figures to update the docs)
	$(need-analysis-inputs)
	@mkdir -p $(FIGURES)
	$(PYTHON) -m camlog.figures $(RUNS)/analysis/test.json --out $(FIGURES)
	$(PYTHON) -m camlog.selective --specialist $(SPECIALISTS) --agent $(RUNS)/test/test__opus_med.jsonl \
	    --out $(RUNS)/analysis/selective_test --figures $(FIGURES)

report-tables: $(SPLITS)/real_test.jsonl  ## official scorer report of the agent arms + the analysis tables -> STATS (docs/stats to update)
	$(PYTHON) -m cameralogbench.eval.score --annotations $(SPLITS)/real_test.jsonl \
	    --results $(RUNS)/test/test__opus_med.jsonl --report $(RUNS)/test/test_report_opus_med
	$(PYTHON) -m cameralogbench.eval.score --annotations $(SPLITS)/real_test.jsonl \
	    --results $(RUNS)/test/test__sol_med.jsonl --report $(RUNS)/test/test_report_sol_med
	@mkdir -p $(STATS)
	cp $(RUNS)/analysis/test.json $(RUNS)/analysis/test.md $(RUNS)/analysis/test_r0.json $(RUNS)/analysis/test_r0.md \
	    $(RUNS)/analysis/selective_test.json $(RUNS)/analysis/selective_test.md $(STATS)/
	@for f in test.md test_r0.md selective_test.md; do \
	  if cmp -s $(STATS)/$$f docs/stats/$$f; then echo "$$f: identical to docs/stats/$$f"; \
	  else echo "$$f: differs from docs/stats/$$f (expected after retraining; see docs/REPRODUCE.md)"; fi; \
	done

# Sign-flip permutation p-values for the 12 paired tests of docs/stats/test.json, from the recorded predictions
# (restored agent records, formula baseline, specialist preds); re-evaluates nothing.
permutation-check:  ## docs/stats/permutation_test.{json,md}: sign-flip check of the test report's paired p-values (CPU)
	$(PYTHON) scripts/permutation_check.py --runs $(RUNS)

# The technical report: docs/stats/report_{ablations,effort}.json from RUNS (dev and synthetic sets only), then every
# docs/tables/report_*.md, the tables inside docs/report.md and its reference list (docs/references.bib).
report:  ## docs/report.md tables + reference list from docs/stats and RUNS (no GPU, no LLM, no test-slice run)
	@if [ -d $(RUNS)/model ] && [ -d $(RUNS)/agent ]; then $(PYTHON) scripts/make_report_tables.py collect --runs $(RUNS); \
	else echo "no $(RUNS)/model or $(RUNS)/agent: keeping docs/stats/report_{ablations,effort}.json"; fi
	$(PYTHON) scripts/make_report_tables.py build

# The PDF rendition of docs/report.md, without TeX: pip install -e ".[report]" && playwright install chromium.
# Markdown -> standalone HTML styled by docs/report.css -> A4 PDF; fails if a table or figure is wider than the page.
# PREVIEW=dir also renders every page to dir/page-NN.png for a visual check.
PREVIEW ?=
report-pdf:  ## docs/report.pdf from docs/report.md (HTML + docs/report.css, printed by headless Chromium)
	$(PYTHON) scripts/build_report_pdf.py $(if $(PREVIEW),--preview $(PREVIEW))

reproduce: data split baseline train eval agent-results analysis figures report-tables followup  ## everything except paid agent calls

# ---- CPU-only check against tests/expected (no GPU, no model quota). Needs DATA_ROOT; the specialist part also
# needs one of the recorded checkpoints (`camlog fetch-weights`, see docs/REPRODUCE.md). Without CKPT the split and
# formula-baseline checks still run and the specialist part is reported as not checked.
reproduce-small:  ## CPU check (about a minute): split + formula baseline + specialist on real_dev vs tests/expected
	@mkdir -p $(SMALL)
	$(PYTHON) -m camlog.split --annotations $(A)/real.jsonl --out-dir $(SMALL)/splits > /dev/null
	$(PYTHON) -m cameralogbench.evidence --annotations $(SMALL)/splits/real_dev.jsonl --data-root $(DATA_ROOT) \
	    --workers $(WORKERS) --out $(SMALL)/dev__formula.jsonl
	@set -e; if [ -f "$(CKPT)" ]; then \
	  echo "specialist: $(CKPT) on the CPU ($(PRECISION))"; \
	  CUDA_VISIBLE_DEVICES= $(PYTHON) -m camlog.reproduce specialist --ckpt $(CKPT) --device cpu \
	      --precision $(PRECISION) --annotations $(SMALL)/splits/real_dev.jsonl --data-root $(DATA_ROOT) \
	      --out $(SMALL)/specialist; \
	  $(PYTHON) -m camlog.reproduce check --expected tests/expected --split-dir $(SMALL)/splits \
	      --formula $(SMALL)/dev__formula.jsonl --specialist $(SMALL)/specialist/preds_real_dev.jsonl \
	      --ckpt $(CKPT) --report $(SMALL)/check.json; \
	else \
	  echo "CKPT=$(CKPT) not found: the specialist part is skipped (recorded checkpoints: docs/REPRODUCE.md)"; \
	  $(PYTHON) -m camlog.reproduce check --expected tests/expected --split-dir $(SMALL)/splits \
	      --formula $(SMALL)/dev__formula.jsonl --report $(SMALL)/check.json; \
	fi

env-info:  ## print the hardware / software stack (attach it when comparing timings or results)
	@$(PYTHON) -c "import platform, sys; print('python', sys.version.split()[0]); print('platform', platform.platform())"
	@$(PYTHON) -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda); \
	  print('gpu', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')" || echo "torch not installed"
	@lscpu 2>/dev/null | grep -m1 'Model name' | sed 's/  */ /g' || true
	@nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null || true

lint:  ## ruff
	$(PYTHON) -m ruff check camlog tests scripts

lint-ci:  ## check the GitHub Actions workflows with actionlint (`pip install actionlint-py shellcheck-py`)
	actionlint

test:  ## default CPU test suite (no data, no GPU)
	$(PYTHON) -m pytest -q

check-docs:  ## release checks: dead links, machine paths / e-mails / credentials / benchmark data, model-card tables
	$(PYTHON) scripts/check_links.py
	$(PYTHON) scripts/check_hygiene.py
	$(PYTHON) scripts/model_card.py --runs $(RUNS) --check
	$(PYTHON) scripts/make_report_tables.py build --check
	$(PYTHON) scripts/build_site.py --check
	$(PYTHON) scripts/site_extras.py --check
	@if [ -d $(RUNS)/model ] && [ -d $(RUNS)/agent ]; then \
	  $(PYTHON) scripts/make_report_tables.py collect --runs $(RUNS) --check; fi

# The project page: docs/site/{index.html,data.json,data.js} from docs/stats and docs/tables/report_main.md (no
# network). `python scripts/site_extras.py --runs $(RUNS)` refreshes the curve samples and trace excerpts it reads.
# SHOTS=dir also screenshots it at 1440 / 390 px, light and dark (needs Playwright's Chromium, like report-pdf).
SHOTS ?=
social-preview:  ## docs/figures/social_preview.png, the GitHub social preview (1280 x 640) from the curve samples
	$(PYTHON) scripts/social_preview.py

site:  ## docs/site/ project page + data.json from the generated statistics and table (SHOTS=dir: screenshots too)
	$(PYTHON) scripts/build_site.py
	$(if $(SHOTS),$(PYTHON) scripts/screenshot_site.py --out $(SHOTS))

model-card:  ## rewrite the tables of docs/MODEL_CARD.md from docs/stats and RUNS/model/*/metrics.json
	$(PYTHON) scripts/model_card.py --runs $(RUNS)

# docs/demo media: pip install -e ".[model,demo,record,dev]" && playwright install chromium (ffmpeg on PATH).
# The video films docs/site/index.html, so the page must be current (make site) before recording.
demo-media:  ## re-record docs/demo (demo.mp4, demo.gif, terminal.gif) with the three specialist checkpoints
	$(PYTHON) scripts/build_site.py --check
	$(PYTHON) scripts/record_demo.py --ckpt $(foreach r,$(SPECIALISTS),$(r)/ckpt.pt)
	$(PYTHON) scripts/record_terminal.py --ckpt $(foreach r,$(SPECIALISTS),$(r)/ckpt.pt)
