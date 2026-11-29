<p align="center">
  <img src="docs/source/_static/RoboVerse86.22.svg" width="50%" alt="RoboVerse">
</p>

![RoboVerse](docs/source/_static/Robo.png)


<p align="center">
  <a href="https://roboverseorg.github.io"><img src="https://img.shields.io/badge/project-page-brightgreen" alt="Project Page"></a>
  <a href="https://arxiv.org/abs/2504.18904"><img src="https://img.shields.io/badge/paper-preprint-red" alt="Paper"></a>
  <a href="https://roboverse.wiki"><img src="https://img.shields.io/badge/doc-page-orange" alt="Documentation"></a>
  <a href="https://github.com/RoboVerseOrg/RoboVerse/actions/workflows/tests.yml"><img src="https://img.shields.io/github/actions/workflow/status/RoboVerseOrg/RoboVerse/tests.yml?branch=main&label=tests" alt="Tests"></a>
  <a href="https://github.com/RoboVerseOrg/RoboVerse/actions/workflows/nightly-gate.yml"><img src="https://img.shields.io/github/actions/workflow/status/RoboVerseOrg/RoboVerse/nightly-gate.yml?branch=main&label=nightly%20gate" alt="Nightly gate"></a>
  <a href="https://github.com/RoboVerseOrg/RoboVerse/issues"><img src="https://img.shields.io/github/issues/RoboVerseOrg/RoboVerse?color=yellow" alt="Issues"></a>
  <a href="https://github.com/RoboVerseOrg/RoboVerse/discussions"><img src="https://img.shields.io/github/discussions/RoboVerseOrg/RoboVerse?color=blueviolet" alt="Discussions"></a>
  <a href="https://discord.gg/6e2CPVnAD3"><img src="https://img.shields.io/discord/1356345436927168552?logo=discord&color=blue" alt="Discord"></a>
  <a href="docs/source/_static/wechat.jpg"><img src="https://img.shields.io/badge/wechat-QR_code-green" alt="WeChat"></a>
</p>


## What RoboVerse is (1.0)

RoboVerse is an **evaluation entry for robot policies**: one evaluator, one result schema, explicit
information-access tiers (what a policy may see is part of the protocol), tasks that passed a replay gate on
the engines the release stands behind (MuJoCo and Isaac Sim 6), and a leaderboard where every number has a
result file. Policies plug in as a tiny Python protocol or are served over HTTP from their own environment,
so a model never has to leave your infrastructure to be scored.

- [Evaluate a policy in ten minutes](docs/source/start/evaluate_a_policy.md)
- [Add a task](docs/source/start/add_a_task.md) and [add a robot](docs/source/start/add_a_robot.md): the gate is the review
- [Leaderboard](docs/source/dataset_benchmark/benchmark/leaderboard.md), generated from `results/`
- `roboverse_pack/tasks/RETIRED_TASKS.md`: what was removed by the gate and how to bring it back

## 💡 News
- [2026-11-28] 1.0: the benchmark protocol (`python -m metasim bench`), information-access tiers, the methods x perspectives matrix, and a task registry curated to what passes the gate.
- [2025-04-10] RoboVerse gets accepted by RSS 2025!
- [2025-04-03] Code released! This codebase is actively evolving, and we are continuously working to improve it. Contributions from the open-source community are highly encouraged, and we welcome feedback and bug reports through the GitHub Issues page.

## 🚀 Getting Started

This repository contains both layers of RoboVerse: the simulation core **MetaSim** (`packages/metasim`, package `roboverse-metasim`, import `metasim`) and the content, learning code and examples (`roboverse-py`, repo root). Both are released together from one tag.

```bash
git clone https://github.com/RoboVerseOrg/RoboVerse.git
cd RoboVerse
python -m pip install -e "packages/metasim[mujoco]" -e ".[mujoco]"   # MetaSim first, then RoboVerse
```

Your first result, from the repository root (assets download on first use):

```bash
python -m metasim bench run --task pick_cube --sim mujoco --policy replay --episodes 10   # the task's demo ceiling
python -m metasim bench validate bench_results/*.json                                     # the file checks against itself
```

Then [evaluate a policy in ten minutes](docs/source/start/evaluate_a_policy.md): plug in your own policy, in
process or served over HTTP, pick what it may see, score the suite, and submit a leaderboard row. The
[benchmark page](docs/source/dataset_benchmark/benchmark/overview.md) says what a number means and the
[leaderboard](docs/source/dataset_benchmark/benchmark/leaderboard.md) is generated from the committed results.

For development:

```bash
python -m pip install -e "packages/metasim[dev,examples,mujoco]" -e ".[dev,mujoco]"
```

Repository layout (one directory per concern, no top-level scratch):

| Directory | What lives there |
|---|---|
| `packages/metasim/` | the simulation core (`roboverse-metasim`): simulator handlers, scenario config, task registry, its own tests and docs |
| `roboverse_pack/` | content: tasks, robots, scenes, grounds, queries, randomization (`roboverse-py`) |
| `roboverse_learn/` | RL / IL / VLA training and evaluation code |
| `examples/` | the numbered tutorial chain (`0_static_scene.py` → `16_…`) plus dexhands, RL, motion-planning and viewer demos |
| `tests/` | RoboVerse content and integration tests (`pytest tests/`) |
| `tools/` | maintained integrations and utilities: `*_integration/` (LIBERO, ManiSkill, mjlab, robosuite, RoboTwin, EmbodiedGen), `dashboard/`, asset upload |
| `scripts/` | developer scripts (data collection, conversion, parity probes); being consolidated into `tools/` |
| `docs/` | the Sphinx wiki (roboverse.wiki) |
| `third_party/` | vendored / submodule dependencies (`curobo`, `gsnet`) |

Please refer to the [documentation](https://roboverse.wiki/metasim/) for simulator-specific installation details.

We also provide detailed [tutorials](https://roboverse.wiki/metasim/get_started/quick_start/0_static_scene.html) for getting started.

## 🥰 Contributing
Contributions are welcome! Please see [CONTRIBUTING.md](./CONTRIBUTING.md) for more details on how to contribute to this project.

## 🎅 Wish List
If you have any feature requests (e.g., support for new simulators, new tasks, new workflows, or new features), feel free to add them to the Wish List section of our [GitHub Discussions](https://github.com/RoboVerseOrg/RoboVerse/discussions/categories/wish-list).

You can also upvote the requests you find most relevant or important. We'll prioritize updates based on the number of upvotes each request receives!

## 📖 License and Acknowledgments

The RoboVerse source code is licensed under the Apache License 2.0.

The MetaSim core package lives in this repository under [`packages/metasim`](packages/metasim) and is published as `roboverse-metasim`.

RoboVerse makes use of the following simulation frameworks, renderers, and libraries:
- [Isaac Lab](https://github.com/isaac-sim/IsaacLab), which is built on top of [Isaac Sim](https://docs.isaacsim.omniverse.nvidia.com/latest/index.html)
- [Isaac Gym](https://developer.nvidia.com/isaac-gym)
- [MuJoCo](https://github.com/google-deepmind/mujoco)
- [SAPIEN](https://github.com/haosulab/SAPIEN)
- [PyBullet](https://github.com/bulletphysics/bullet3)
- [Genesis](https://github.com/Genesis-Embodied-AI/Genesis)
- [cuRobo](https://github.com/NVlabs/curobo)
- [PyRep](https://github.com/stepjam/PyRep), which is built on top of [CoppeliaSim](https://www.coppeliarobotics.com/)
- [Blender](https://www.blender.org/)

RoboVerse also integrates data from the following projects:
- [RLBench](https://github.com/stepjam/RLBench)
- [Maniskill](https://github.com/haosulab/ManiSkill)
- [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO)
- [Meta-World](https://github.com/Farama-Foundation/Metaworld)
- [robosuite](https://github.com/ARISE-Initiative/robosuite)
- [GraspNet](https://graspnet.net/)
- [ARNOLD](https://arnold-benchmark.github.io/)
- [GAPartNet](https://github.com/PKU-EPIC/GAPartNet)
- [GAPartManip](https://arxiv.org/abs/2411.18276)
- [UniDoorManip](https://github.com/sectionZ6/UniDoorManip)
- [SimplerEnv](https://github.com/simpler-env/SimplerEnv)
- [RLAfford](https://github.com/hyperplane-lab/RLAfford)
- [Open6DOR](https://github.com/Selina2023/Open6DOR)
- [CALVIN](https://github.com/mees/calvin)
- [GarmentLab](https://github.com/GarmentLab/GarmentLab)
- [Matterport3D](https://github.com/niessner/Matterport)
- [VLN-CE](https://github.com/jacobkrantz/VLN-CE)
- [vMaterials](https://developer.nvidia.com/vmaterials)
- [HumanoidBench](https://github.com/carlosferrazza/humanoid-bench)

### Third-party code

Beyond the data above, RoboVerse **includes or adapts source code** from the projects below.
Each is used under its own license; every affected file carries a header naming the upstream,
its license, and our changes — the only exceptions are the components listed as *Unresolved* in
`THIRD_PARTY_NOTICES.md`. **[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) is the
authoritative index** — it maps each path in this repo to its upstream, license, and license
text. See also [`NOTICE`](NOTICE).

- [FastTD3](https://github.com/younggyoseo/FastTD3) (MIT) — `roboverse_learn/rl/fast_td3/`
- [CleanRL](https://github.com/vwxyzjn/cleanrl) (MIT) — `roboverse_learn/rl/clean_rl/`
- [stable-baselines3](https://github.com/DLR-RM/stable-baselines3) (MIT)
- [diffusion_policy](https://github.com/real-stanford/diffusion_policy) (MIT) — `roboverse_learn/il/policies/dp/`
- [robomimic](https://github.com/ARISE-Initiative/robomimic) (MIT), [robosuite](https://github.com/ARISE-Initiative/robosuite) (MIT)
- [ACT](https://github.com/tonyzhaozh/act) (MIT) — `roboverse_learn/il/policies/act/`
- [minGPT](https://github.com/karpathy/minGPT) (MIT), [DETR](https://github.com/facebookresearch/detr) (Apache-2.0)
- [BeyondMimic](https://github.com/HybridRobotics/whole_body_tracking) (MIT) — `roboverse_pack/tasks/beyondmimic/`
- [ManiSkill](https://github.com/haosulab/ManiSkill) & [ManiSkill2-real2sim](https://github.com/simpler-env/ManiSkill2_real2sim) (Apache-2.0)
- [MuJoCo Playground](https://github.com/google-deepmind/mujoco_playground) (Apache-2.0), [mjlab](https://github.com/mujocolab/mjlab) (Apache-2.0)
- [Isaac Lab](https://github.com/isaac-sim/IsaacLab) (BSD-3-Clause), [rsl_rl](https://github.com/leggedrobotics/rsl_rl) (BSD-3-Clause)

If you contribute code adapted from another project, follow the attribution rule in
[`AGENTS.md`](AGENTS.md) — the header is required, not optional.

Asset licenses are documented per integration under `docs/source/dataset_benchmark/`; follow
the original terms for each. Please contact us if you spot an attribution error or omission —
we will correct it promptly.

## Citation
If you find RoboVerse useful, please consider citing it:
```bibtex
@misc{geng2025roboverse,
      title={RoboVerse: Towards a Unified Platform, Dataset and Benchmark for Scalable and Generalizable Robot Learning}, 
      author={Haoran Geng and Feishi Wang and Songlin Wei and Yuyang Li and Bangjun Wang and Boshi An and Charlie Tianyue Cheng and Haozhe Lou and Peihao Li and Yen-Jen Wang and Yutong Liang and Dylan Goetting and Chaoyi Xu and Haozhe Chen and Yuxi Qian and Yiran Geng and Jiageng Mao and Weikang Wan and Mingtong Zhang and Jiangran Lyu and Siheng Zhao and Jiazhao Zhang and Jialiang Zhang and Chengyang Zhao and Haoran Lu and Yufei Ding and Ran Gong and Yuran Wang and Yuxuan Kuang and Ruihai Wu and Baoxiong Jia and Carlo Sferrazza and Hao Dong and Siyuan Huang and Yue Wang and Jitendra Malik and Pieter Abbeel},
      year={2025},
      eprint={2504.18904},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2504.18904}, 
}
```
