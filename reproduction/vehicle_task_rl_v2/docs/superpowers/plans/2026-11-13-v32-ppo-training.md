# V3.2 PPO Training Plan

> **For agentic workers:** Use the inline execution plan and test-driven development.

**Goal:** Train a fresh V3 graph actor-critic with PPO on V3.2 TRAIN and analyze only the sealed DEVELOPMENT cohort.

**Architecture:** Add an isolated PPO runner that reuses the existing V3 graph/model and PPO update math, but permits full-day trajectories beyond 720 minutes. Use random initialization, no teacher/BC weights, atomic checkpoints, and a four-hour wall-clock cap. Never load TEST.

**Tech Stack:** Python 3.12, PyTorch, existing `VehicleTaskEnv`, V3 graph/model, V3.2 reader.

**Spec:** User request in this conversation; prior agreed V3.2 benchmark and pure-model constraints.

## Global Constraints
- Load only V3.2 TRAIN and DEVELOPMENT; TEST and CONFIRMATION remain unopened.
- Preserve all existing data, model checkpoints, and experiment outputs.
- Primary objective is total tardiness; report 720-minute completion separately.
- Fresh random initialization; do not load BC or heuristic parameters.
- Stop at four hours, numerical failure, or user interruption; checkpoint completed updates atomically.

## Review Focus
- Trajectories may exceed 720; they must be scored, not discarded.
- Action ordering must exactly match environment feasibility ordering.
- PPO updates must reset returns at day boundaries.
- Checkpoint writes must not leave a partial model or resume from another experiment.
- Evaluation must not accidentally request a held-out cohort.

---

### Task 1: Isolated V3.2 PPO trainer

**Files:**
- Create: `src/vehicle_task_rl/rebuild/v32_ppo.py`
- Create: `experiments/ppo_v32_train_20261113.py`
- Create: `tests/rebuild/test_v32_ppo.py`
- Create: `diagnostics/ppo_rebuild_v32_20261113/training_plan_notes.md`

**Interfaces:** `collect_v32_rollout(model, days, schema, *, rng, device, should_stop)` returns complete PPO entries and day metrics; the runner loads sealed cohorts using `load_v32_cohort` and persists checkpoints/results under a new run directory.

- [ ] Write tests proving full-day collection accepts a completed schedule beyond 720 and records its tardiness, while action support equals the environment.
- [ ] Run the tests and confirm the expected missing-interface failure.
- [ ] Implement rollout and run the tests to green.
- [ ] Add a bounded runner with fresh initialization, train-only random sampling, development-only rule/model evaluation, and atomic checkpoints.
- [ ] Run a one-update CPU smoke test and verify the checkpoint/result contract.
- [ ] Run the V3.2 PPO training with a four-hour cap, then analyze the saved run against development-set reference rules.
