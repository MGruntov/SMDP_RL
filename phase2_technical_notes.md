# Phase 2 Technical Notes

## OptionBase Issue and Resolution
- `OptionBase` came from the conceptual Sutton options interface (initiation set, intra-option policy, termination) and from older example code that imported `OptionBase` from `smdpfier.option`.
- The installed `smdpfier` 0.2.0 package only exposes fixed `Option` sequences, so `OptionBase` is not present and the import fails.
- We still need `OptionBase`-style behavior for **stateful options** because they must (a) choose actions based on the current observation and (b) terminate early when a threshold is reached.
- A fixed `Option` sequence cannot react to state or decide to end early; it is a static list of actions with a fixed length.
- Resolution: define a local `OptionBase` protocol (`begin`, `act`, `preview`) and a custom `StatefulSMDPWrapper` that steps the environment one tick at a time, checks termination, and builds the SMDP transition.
- Open-loop options were kept compatible with `smdpfier` by generating dynamic `Option` sequences, since they are intentionally state-agnostic after selection.

## SMDP Variants and Macro-Actions
- **Open-loop (crude, human-defined)**
  - Macro-actions: `extend_left`, `extend_right`, `extend_up`, `extend_down`.
  - Each option applies a fixed torque for a duration sampled from the initial shoulder angle.
  - Implemented as dynamic `Option` sequences via `build_open_loop_options()`.

- **Stateful (crude, human-defined)**
  - Macro-actions: `swing_left`, `swing_right` (shoulder threshold), `elbow_up`, `elbow_down` (elbow threshold).
  - Termination is state-dependent and checked each primitive step.
  - Implemented with `StatefulSMDPWrapper` and the local `OptionBase`.

- **Learned intra-option policies**
  - Macro-actions: 25 learned options (target + 3 radial rings with 8 angles each).
  - Each option is a learned policy trained toward a fixed subgoal in target-relative space.
  - Executed via `LearnedIntraSMDPWrapper`, with intrinsic reward based on subgoal distance plus control cost.

## Phase 2 Continuing Task and Average Reward
- **Continuing environment**: `ContinuingReacherWrapper` respawns the target when hit; no termination or truncation.
- **Hit criterion**: fingertip-to-target distance (obs[-2:]) within a configurable radius; adds a hit bonus to reward.
- **Average-reward objective**: differential PPO with running $
\rho$ updated from reward per tick.
  - Adjusted reward uses $r - \rho \cdot k$ where $k$ is option duration (1 for MDP).
  
-$\gamma$ set to 1.0 for the average-reward runs.
- **Logging**: windowed averages over primitive ticks for `avg_reward`, `hit_rate`, and `avg_option_duration`, plus `rho`.
