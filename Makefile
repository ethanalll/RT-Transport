.DEFAULT_GOAL := help
DATA ?= $(if $(wildcard /local/eb/.),/local/eb/$(or $(USER),$(shell id -un))/relrel-rt,$(HOME)/scratch/relrel-rt)
VENV ?= $(CURDIR)/.venv
PYTHON ?= "$(VENV)/bin/python"
CARGO ?= cargo
MATURIN ?= "$(VENV)/bin/maturin"
CORPUS ?= global-quantile
HOLDOUT ?= holdout-val
CORPORA ?=
RUN ?= pilot
SEED ?= 0
DATA_SEED ?= 0
DEVICE ?= cuda:0
GPUS ?= 1
GPU_IDS ?=
EMBED_DEVICE ?= $(DEVICE)
EVAL ?= amazon
STEPS ?= 7629
BATCH ?= 128
CONTEXT ?= 1024
WIDTH ?= 128
CHECKPOINT_EVERY ?= 250
SAVE_EVERY ?= 2000
SAVE_STEPS ?=
SAVE_DIR ?=
STEP ?=
FLEX ?= 1
COMPILE ?= $(if $(filter cuda%,$(DEVICE)),1,0)
FK_SLOTS ?= 5
MASKED_CONTROL ?= 0
ROTATIONS ?= $(if $(filter 1,$(MASKED_CONTROL)),0,1)
ROW_POOL ?= 0
POOL_AFTER ?= 2
NATIVE_BIN ?= $(CURDIR)/rustler/target/release/rustler

experiment = $(PYTHON) -m rt.experiment
gpu_env = $(if $(strip $(GPU_IDS)),CUDA_VISIBLE_DEVICES="$(GPU_IDS)")
train_command = $(if $(filter 1,$(GPUS)),$(experiment),$(PYTHON) -m torch.distributed.run --standalone --local-addr 127.0.0.1 --nproc-per-node "$(GPUS)" --module rt.experiment)
data_command = $(PYTHON) -m rt.experiment_data
run_args = --data-root "$(DATA)" --corpus "$(CORPUS)" --run "$(RUN)" --seed "$(SEED)" --data-seed "$(DATA_SEED)"
batch_args = --device "$(DEVICE)" --batch "$(BATCH)" --context "$(CONTEXT)" --width "$(WIDTH)"
ifeq ($(filter 0 1,$(COMPILE)),)
$(error COMPILE must be 0 or 1)
endif
compile_arg = $(if $(filter 1,$(COMPILE)),--compile,--no-compile)
model_args = --flex "$(FLEX)" --fk-slots "$(FK_SLOTS)" --masked-control "$(MASKED_CONTROL)" --rotations "$(ROTATIONS)" --row-pool "$(ROW_POOL)" --pool-after "$(POOL_AFTER)"
save_args = --save-every "$(SAVE_EVERY)" $(if $(strip $(SAVE_STEPS)),--save-steps "$(SAVE_STEPS)") $(if $(strip $(SAVE_DIR)),--save-dir "$(SAVE_DIR)")
prepare_args = --data-root "$(DATA)" --device "$(EMBED_DEVICE)" --native-bin "$(NATIVE_BIN)" $(if $(MODEL_PATH),--model-path "$(MODEL_PATH)")
eval_args = --eval "$(EVAL)" --holdout "$(HOLDOUT)" $(if $(EVAL_BATCHES),--eval-batches "$(EVAL_BATCHES)")

.PHONY: help setup native download-relbench preprocess-relbench preprocess-synthetic train evaluate summarize check-model bench-flex train-paired evaluate-paired compare
help:
	@echo 'See EXPERIMENTS.md for setup, storage layout and example Slurm jobs.'
	@echo '  make setup native'
	@echo '  make check-model DEVICE=cpu'
	@echo '  RT-Transport defaults to FK_SLOTS=5 ROTATIONS=1 ROW_POOL=0 POOL_AFTER=2.'
	@echo '  FLEX=1 selects FlexAttention (default). FLEX=0 uses chunked attention.'
	@echo '  COMPILE=1 (CUDA default) compiles the outer model for training or both benchmark arms.'
	@echo '  make bench-flex CORPUS=global-quantile COMPILE=1 BATCH=128 CONTEXT=1024'
	@echo '  Use MASKED_CONTROL=1 only for the matched masked baseline.'
	@echo '  make train-paired RUN=pilot CORPUS=global-quantile SEED=0 GPUS=4'
	@echo '  make evaluate-paired RUN=pilot CORPUS=global-quantile SEED=0 EVAL=amazon'
	@echo '  make compare RUN=pilot CORPUS=global-quantile SEED=0 EVAL=amazon'
	@echo '  make download-relbench EVAL=amazon'
	@echo '  make preprocess-relbench EVAL=amazon'
	@echo '  make preprocess-synthetic CORPUS=global-quantile'
	@echo '  make train CORPUS=global-quantile SEED=0 RUN=pilot GPUS=4 BATCH=128 [SAVE_EVERY=2000]'
	@echo '  make evaluate CORPUS=global-quantile SEED=0 RUN=pilot EVAL=amazon [STEP=2000]'
	@echo '  make evaluate CORPUS=global-quantile SEED=0 RUN=pilot EVAL=synthetic HOLDOUT=holdout-val'
	@echo '  make summarize RUN=pilot EVAL=amazon [CORPORA=local-orig,global-quant]'

setup:
	@test -x "$(VENV)/bin/python" || uv venv --python 3.12 "$(VENV)"
	uv pip install --python "$(VENV)/bin/python" -r requirements-experiments.txt

native:
	cd rustler && VIRTUAL_ENV="$(VENV)" $(MATURIN) develop --uv --release --locked
	cd rustler && PYO3_PYTHON="$(VENV)/bin/python" $(CARGO) build --release --locked --bin rustler

download-relbench:
	$(data_command) download --data-root "$(DATA)" --relbench "$(EVAL)"

preprocess-relbench:
	$(gpu_env) $(data_command) preprocess $(prepare_args) --source relbench --relbench "$(EVAL)"

preprocess-synthetic:
	$(gpu_env) $(data_command) preprocess $(prepare_args) --source synthetic --corpus "$(CORPUS)"

bench-flex:
	$(gpu_env) $(PYTHON) -m scripts.bench_flex "$(DATA)/synthetic/pre/$(CORPUS)" --batch "$(BATCH)" --context "$(CONTEXT)" --width "$(WIDTH)" --fk-slots "$(FK_SLOTS)" $(compile_arg)

train:
	$(gpu_env) $(train_command) train $(run_args) $(batch_args) $(model_args) --steps "$(STEPS)" --checkpoint-every "$(CHECKPOINT_EVERY)" $(save_args) $(if $(filter 1,$(RESUME)),--resume) $(compile_arg)

evaluate:
	$(gpu_env) $(experiment) evaluate $(run_args) $(batch_args) $(model_args) $(eval_args) $(if $(strip $(SAVE_DIR)),--save-dir "$(SAVE_DIR)") $(if $(strip $(STEP)),--step "$(STEP)") $(if $(CHECKPOINT),--checkpoint "$(CHECKPOINT)")

summarize:
	$(experiment) summarize $(run_args) $(model_args) $(eval_args) $(if $(CORPORA),--corpora "$(CORPORA)")

# Use the normal runner and separate run directories for all three arms.
train-paired evaluate-paired:
	@test -z "$(strip $(SAVE_DIR) $(STEP) $(CHECKPOINT) $(EVAL_BATCHES))" || { echo 'Paired runs use per-run checkpoints and complete evaluations of the final weights.' >&2; exit 1; }
	$(MAKE) $(@:-paired=) RUN="$(RUN)-masked" MASKED_CONTROL=1 ROTATIONS=0 ROW_POOL=0
	$(MAKE) $(@:-paired=) RUN="$(RUN)-full" MASKED_CONTROL=0 ROTATIONS=0 ROW_POOL=0
	$(MAKE) $(@:-paired=) RUN="$(RUN)-rotated" MASKED_CONTROL=0 ROTATIONS=1 ROW_POOL=0

compare:
	$(experiment) compare $(run_args) --flex "$(FLEX)" $(eval_args) $(if $(strip $(STEP)),--step "$(STEP)") $(if $(CHECKPOINT),--checkpoint "$(CHECKPOINT)")

check-model:
	$(gpu_env) $(experiment) check-model --device "$(DEVICE)" $(model_args) $(if $(CHECKPOINT),--checkpoint "$(CHECKPOINT)")
