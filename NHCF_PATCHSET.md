# NHCF SGLang v0.5.19 A100 patchset

This branch maintains the NHCF A100 deployment changes on top of the official
SGLang `v0.5.19` tag.

## Base

- Branch: `release/v0.5.19-a100`
- Upstream repository: `https://github.com/sgl-project/sglang.git`
- Upstream tag: `v0.5.19`
- Upstream commit: `0bcd822377da7b5718e674eaf9c870d349424dd1`
- Release tag: `nhcf-v0.5.19-a100-w8a8-dp2-r1`

## Included changes

| Local commit | Purpose | Source reference |
| --- | --- | --- |
| `51bee9bf7f` | Synchronize first-stage pipeline receive with local forward execution. | `NanHuInfer@f6c0e69829cadaf028b7c88b9f32bcb79349eb5a` |
| `7052b81a6e` | Preserve deterministic sampling penalizer order. | `NanHuInfer@6275d4373539865e7eff153310bb8a673e735758`; conceptually backported from upstream `cb6fccc1c2c198519368c633c8928c1c495bf48d` |
| `68bbe94bda` | Recognize `Zero21ModelForCausalLM` as an MLA model. | `NanHuInfer@6275d4373539865e7eff153310bb8a673e735758` |
| `7e6e9e5e8d` | Support Zero21 in the fused MoE tuning utility. | `NanHuInfer@6275d4373539865e7eff153310bb8a673e735758` |
| `d6de12b3a0` | Add A100 Triton 3.7.1 MoE tuning configurations. | `NanHuInfer@f6c0e69829cadaf028b7c88b9f32bcb79349eb5a` and `NanHuInfer@6275d4373539865e7eff153310bb8a673e735758` |
| `6616e56c54` | Add the opt-in SM80 W8A8 DeepGEMM MoE backend. | `NanHuInfer@0f031569dbee79b5a81f7f42e22750a9b42dc2ac`; from `aspeedOpsXilai` |
| `97313e845a` | Tune the A100 TP8 custom all-reduce threshold. | `NanHuInfer@68882dd7a404904edc3023e75b8ed53b4c6172c5`; from `aspeedOpsXilai` |
| `72743942a4` | Handle DP-padded rows in FlashInfer MLA extend. | `NanHuInfer@68882dd7a404904edc3023e75b8ed53b4c6172c5`; from `aspeedOpsXilai` |

The ordered-penalizer change is a release-specific conceptual backport, not an
exact cherry-pick of upstream commit
`cb6fccc1c2c198519368c633c8928c1c495bf48d`.

## Runtime dependencies and activation

- The W8A8 MoE path is disabled by default. Set
  `SGLANG_OPT_A100_W8A8_MOE=1` to enable it on the intended SM80/A100 runtime.
- The corresponding DeepGEMM source is pinned to
  `0454c56588d0c516fe6d6959b4dcc74577495246`.
- Zero21 integration also requires the external package
  `zero21-sglang-plugin==0.1.0`, sourced from
  `NanHuInfer@6275d4373539865e7eff153310bb8a673e735758`. The plugin is not
  vendored into this repository.
- The Zero21 fused MoE tuning utility enables Hugging Face remote model code.
  Run it only with a model repository whose code has been reviewed and trusted.

## Deliberate exclusions

- The CUDA 12 dependency overlay observed in the runtime image's
  `python/pyproject.toml` is not included. It is an image/build-environment
  concern and has no sufficiently clear patch provenance for this source
  branch.
- The external Zero21 plugin implementation is not copied into SGLang.
- No unrelated changes from the live `/sgl-workspace/sglang` worktree are
  included.

## Validation scope

The patchset is checked for clean diffs and Python syntax. Full behavioral and
performance validation requires the target NVIDIA A100-SXM4-80GB environment,
the pinned DeepGEMM build, the external Zero21 plugin when applicable, and the
deployment topology named by each optimization (for example TP8 or DP2).
