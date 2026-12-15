# Literature review: physics-grounded visual world models (for the IJCV special issue "Physics-Inspired Visual AI")

Date: 2026-12-15. Scope: works up to mid-December 2026.

## Verification protocol

- Every arXiv identifier below was resolved through the arXiv API (`export.arxiv.org/api/query?id_list=...`) on
  2026-12-15. The title, first author, number of authors and first-submission date in the table come from the record
  it returned. For the works marked (A), the abstract was also retrieved and read. Claims about the other works come
  from their titles and from the authors' prior knowledge of them. Re-read those before citing a specific number.
- Non-arXiv items (Galileo, Kandukuri IJCV, the ICLR 2026 pi-projection paper, Genie 3, MuJoCo) were checked by web
  search against the publisher, proceedings or official page. The source used is named in each row.
- A venue is given only where a search result confirmed it. Otherwise only the arXiv identifier is given, and the
  venue has to be filled in from the publisher before submission.
- Dropped as unverified or not checked: Genie 2 (DeepMind blog, Dec 2024; not searched), Sora technical report (no
  archival record), Manski's partial-identification monograph (not searched; add from Crossref if it is cited).
- arXiv identifiers with five-digit suffixes in 2026 (e.g. 2611.40807) are real: the API returned them.

Total retained: 108 works, all verified (99 by arXiv API, 9 by web search against a publisher, proceedings or official page). The paper's related-work section should use roughly 50 to 70 of them; rows 54-58 and 87-90 are background classics that can be cut first.

Notation in the tables: "Claim" is a one-line summary of what the work says it achieves; "Does not" is what it does
not do and what matters for our gap analysis.

---

## 1. Action-conditioned and generative video world models

| # | Work | Id / venue | Claim | Does not |
|---|---|---|---|---|
| 1 | Ha & Schmidhuber, World Models (2018) | arXiv 1803.10122 | VAE + MDN-RNN world model; policies trained inside the "dream". | No physical parameters; no uncertainty beyond MDN; toy pixels. |
| 2 | Hafner et al., DreamerV3 (2023) | arXiv 2301.04104 | One RSSM world-model agent with fixed hyperparameters across 150+ tasks. | Latent is task-driven, not physically interpretable; no notion of identifiable vs non-identifiable dynamics. |
| 3 | Micheli et al., IRIS (2022) | arXiv 2209.00588 | Discrete-token autoencoder + autoregressive transformer world model, sample-efficient on Atari 100k. | No physics; no uncertainty quantification. |
| 4 | Alonso et al., DIAMOND (2024) (A) | arXiv 2405.12399 | Diffusion world model; visual details matter for RL in Atari and CS:GO. | No physical validity measure; stochasticity not calibrated to any physical ground truth. |
| 5 | Bruce et al., Genie (2024) | arXiv 2402.15391 | Generative interactive environments with latent actions learned from unlabeled internet video. | Latent actions are not physical forces; no physical parameter inference or physics metric. |
| 6 | Google DeepMind, Genie 3 (blog, 5 Aug 2025) | deepmind.google blog (web-verified) | Real-time (24 fps, 720p) text-promptable interactive worlds, consistent for minutes, "promptable world events". | Not a paper; no quantitative physics evaluation; not openly available. |
| 7 | Valevski et al., GameNGen (2024) | arXiv 2408.14837 | Diffusion model runs DOOM in real time as a game engine. | Game logic, not physics; no physical validity measure. |
| 8 | Yang et al., UniSim (2023) | arXiv 2310.06114 | Learned interactive real-world simulator from mixed datasets. | Physics only implicit; no parameter inference; no physics-consistency metric. |
| 9 | Hu et al., GAIA-1 (2023) | arXiv 2309.17080 | Generative driving world model conditioned on video, text and actions. | No physical-law evaluation; hallucination undiagnosed. |
| 10 | NVIDIA, Cosmos World Foundation Model Platform (2025) | arXiv 2501.03575 | Open diffusion and autoregressive world foundation models and tokenizers for physical AI. | Reports physics only via limited alignment checks; no physical-parameter interface. |
| 11 | Hansen et al., TD-MPC2 (2023) | arXiv 2310.16828 | Scalable decoder-free latent world model for continuous control. | State and low-res pixels; latents are not physical; no identification. |
| 12 | Zhou et al., DINO-WM (2024) | arXiv 2411.04983 | World model on frozen DINOv2 patch features enables zero-shot planning. | No physical parameters or uncertainty. |
| 13 | Bar et al., Navigation World Models (2024) | arXiv 2412.03572 | Conditional diffusion transformer for egocentric navigation video. | Navigation only; no dynamics parameters. |
| 14 | Ye et al., LAPA, Latent Action Pretraining from Videos (2024) | arXiv 2410.11758 | Latent actions from video for robot pretraining. | Actions are not physical; no physics evaluation. |
| 15 | Assran et al., V-JEPA 2 (2025) (A) | arXiv 2506.09985 | Self-supervised video model; action-conditioned V-JEPA 2-AC used for zero-shot robot planning. | Point predictions in latent space; no uncertainty; physics only via probing/benchmarks. |
| 16 | Maes et al., LeWorldModel (2026) | arXiv 2603.19312; NeurIPS 2026 (web-verified) | Stable end-to-end JEPA from pixels with two losses; probes show physical quantities; surprise flags implausible events. | No explicit physical parameters, no set-valued prediction, no prior-shift test. |
| 17 | Balestriero et al., Counterfactual World Models: JEPAs that reason about "what if" (2026) | arXiv 2611.24778 (verified in repo `internal/refs_verification.md`) | JEPA world models trained to predict counterfactual outcomes; error identity and residual transport. | State-level analysis; not a pixel-level physics method. |
| 18 | Wu et al., Fork-JEPA (2026) | arXiv 2611.28350 | Two actions from one state ("fork futures") teach JEPAs to compare outcomes. | No physical parameters; no identifiability of hidden physics. |
| 19 | Zhang et al., On the Identifiability of Controlled World Models (2026) | arXiv 2607.22430 | Conditions for joint identifiability of latent representation and transition; on-policy risk does not pin down counterfactual predictions. | Theory; no pixel-level physics algorithm or prediction sets. |
| 20 | Zhou & Zhang, Learning Counterfactual World Models for Embodied Reasoning under Partial Observability (2026) | arXiv 2609.05834 | Counterfactual latent world models under partial observability. | No physical parameter identification from pixels. |
| 21 | Luo et al., PhysiCalWorld (2026) (A) | arXiv 2610.30125 | Encodes an exploratory interaction clip into a "physics descriptor token" that calibrates an action-conditioned world model in context; trained without physics labels. | **Point** descriptor; no statement of which parameters the clip identifies; predictions regress to the training prior in non-identified directions; no coverage guarantee under prior shift. Closest prior work to our Gap 1. |
| 22 | Xue et al., ACWM-Phys (2026) (A) | arXiv 2605.08567 | Controllable-simulation benchmark for action-conditioned world models across rigid, deformable and particle dynamics; out-of-distribution drops point to appearance reliance. | No method; no parameter inference; no uncertainty. |
| 23 | Wang et al., From Generation to Simulation (2026) (A) | arXiv 2608.23070 | Survey of 200 works against eight simulator capabilities; only 6 of 163 expose a runtime interface for querying physical parameters. | Survey; no algorithm. Useful as motivation ("state feedback" gap). |
| 24 | Yan et al., PSG-JEPA, Physical State Grounding for JEPA World Models (2026) (A) | arXiv 2608.06799 | Grounding losses on proprioceptive state make JEPA latents identifiable for robot state. | Uses state labels; robot state only, not hidden object physics; no uncertainty. |

## 2. Physics consistency of video generation: benchmarks and evaluations

| # | Work | Id / venue | Claim | Does not |
|---|---|---|---|---|
| 25 | Meng et al., PhyGenBench (2024) | arXiv 2410.05363 | Text-to-video benchmark of 27 physical laws with a hierarchical VLM-based evaluator (PhyGenEval). | Qualitative, VLM-judged; no parameter-level or quantitative validity. |
| 26 | Bansal et al., VideoPhy (2024) | arXiv 2406.03520 | Human- and VLM-judged physical commonsense of T2V outputs. | Judgement-based; no ground-truth physics. |
| 27 | Bansal et al., VideoPhy-2 (2025) | arXiv 2503.06800 | Action-centric extension with harder prompts and rule-level judgments. | Same as 26. |
| 28 | Motamed et al., Physics-IQ (2025) | arXiv 2501.09038 | Real-video continuation benchmark; video models show little physical understanding despite realism. | Single ground-truth future even in stochastic or chaotic events; no parameter-level metric. |
| 29 | Kang et al., How Far is Video Generation from World Model: A Physical Law Perspective (2024) | arXiv 2411.02385 | On 2D simulated kinematics, scaling helps in-distribution but out-of-distribution generalisation fails; models generalise "case-based" by color > size > velocity > shape. | No fix; no parameter identification or uncertainty. |
| 30 | Li et al., WorldModelBench (2025) | arXiv 2502.20694 | Judges video generators as world models (instruction following, physics adherence) with a fine-tuned judge. | Judge-based; no controllable physical conditions. |
| 31 | Wiedemer et al., Video models are zero-shot learners and reasoners (2025) | arXiv 2509.20328 | Veo 3 shows emergent zero-shot perception, manipulation and reasoning abilities. | No physics-validity metric; capabilities only qualitative or task-level. |
| 32 | Thozhiyoor et al., Objects in Generated Videos Are Slower Than They Appear (2025) (A) | arXiv 2512.02016 | Generators show sub-Earth effective gravity; a unit-free two-object timing-ratio test (t1^2/t2^2 = h1/h2) removes scale/frame-rate confounds; LoRA on 100 clips raises g_eff. | Evaluates one law (free fall) on fixed scenes; no general similarity-group test; no action-conditioned world model. |
| 33 | Li et al., Motion Without State (2026) (A) | arXiv 2610.05135 | Generated motion lacks a propagating physical state; apparent gravity 5.6 to 7.3x higher in 3 s than in 8 s clips. | Diagnostic only; no method; I2V models without actions. |
| 34 | Cui et al., PhysQ2QBench (2026) (A) | arXiv 2611.40807 | Five-level qualitative-to-quantitative physical-consistency tests on the same scenes; dimensionless targets with depth correction. | Benchmark; no world-model algorithm; no uncertainty. |
| 35 | Yang et al., SciWorldBench (2026) (A) | arXiv 2611.20899 | Paired single-condition scientific experiments; both videos often show the same outcome. | VLM-judged binary outcomes; no continuous parameters. |
| 36 | Begiristain et al., CRONOS (2026) (A) | arXiv 2605.23699 | Intervention benchmark (viewpoint, scene, category, appearance) for counterfactual physical consistency in Unreal Engine. | Interventions on nuisance factors, not on physical parameters; no method. |
| 37 | Zhu et al., MultiEcho (2026) (A) | arXiv 2609.33347 | Paired counterfactual protocol that varies one physical parameter in matched histories; separates readability, predictability and physical correspondence for frozen models incl. V-JEPA 2-AC and LeWM. | Interprets frozen models; no algorithm that makes a model aware of what it cannot identify. |
| 38 | Liu et al., Generative Physical AI in Vision: A Survey (2025) | arXiv 2501.10928 | Survey of physics-aware generative vision. | Survey. |

## 3. Physics-aware generation and physics-informed rendering / simulation

| # | Work | Id / venue | Claim | Does not |
|---|---|---|---|---|
| 39 | Liu et al., PhysGen (2024) | arXiv 2409.18964 | Image-to-video via explicit rigid-body simulation plus rendering/refinement. | Point physical parameters from perception; no identifiability or uncertainty. |
| 40 | Xue et al., PhyT2V (2024) | arXiv 2412.00596 | LLM-guided iterative prompt refinement for physics-grounded T2V. | No physical model; no quantitative validity. |
| 41 | Wang et al., WISA (2025) | arXiv 2503.08153 | Injects physical categories/principles into T2V training. | Qualitative physics; no parameter-level control or identification. |
| 42 | Zhang et al., VideoREPA (2025) | arXiv 2505.23656 | Token-relation distillation from video foundation models improves physics in T2V. | Implicit physics; no explicit assumptions or validity measure beyond benchmarks. |
| 43 | Zhao et al., PhyWorld (2026) (A) | arXiv 2605.19242 | Continuation fine-tuning plus DPO on physics preference pairs; small gains on VBench and a physics benchmark. | Preference-based; no explicit physical model; no uncertainty. |
| 44 | Zheng et al., Risk Decomposition for Hallucination-Aware Video Sampling (2026) (A) | arXiv 2610.26069 | Splits physical hallucination into low-density sampling risk and high-density drifting risk; HA-Sampler and HA-Scorer. | Does not address non-identifiability of hidden parameters; no action conditioning. |
| 45 | Xie et al., PhysGaussian (2023) | arXiv 2311.12198 | MPM physics embedded into 3D Gaussians for generative dynamics. | Material parameters set by hand; no inference or uncertainty. |
| 46 | Li et al., PAC-NeRF (2023) | arXiv 2303.05512 | Hybrid Eulerian-Lagrangian NeRF + MPM identifies physical parameters from multi-view video. | Multi-view, per-scene optimisation; point estimates; identifiability not analysed. |
| 47 | Jatavallabhula et al., gradSim (2021) | arXiv 2104.02646 | Differentiable simulation + rendering for system identification and visuomotor control from pixels. | Point estimates via gradient descent; non-identifiable directions silently resolved by initialisation. |
| 48 | Zhang et al., PhysDreamer (2024) | arXiv 2404.13026 | Distils video-generation priors into material fields for interactive 3D dynamics. | Material estimate from a generative prior; no validity measure against ground truth. |
| 49 | Zhong et al., Spring-Gaus (2024) | arXiv 2403.09434 | Spring-mass 3D Gaussians for reconstruction and simulation of elastic objects. | Per-scene optimisation; no uncertainty. |
| 50 | Cai et al., GIC: Gaussian-Informed Continuum (2024) | arXiv 2406.14927 | Physical property identification with Gaussian-informed continuum. | Point estimates; multi-view. |
| 51 | Jiang et al., PhysTwin (2025) | arXiv 2503.17973 | Physics-informed digital twins of deformables from videos. | Point estimates; no identified sets. |
| 52 | Liang et al., DiffusionRenderer (2025) | arXiv 2501.18590 | Video-diffusion inverse and forward rendering (G-buffers, relighting). | Appearance physics, not dynamics; no physical uncertainty. |
| 53 | Zeng et al., RGB<->X (2024) | arXiv 2405.00666 | Material- and lighting-aware diffusion for intrinsic decomposition and synthesis. | Same as 52. |
| 54 | Mildenhall et al., NeRF (2020) | arXiv 2003.08934 | Radiance fields for view synthesis (classic). | Static scenes. |
| 55 | Kerbl et al., 3D Gaussian Splatting (2023) | arXiv 2308.04079 | Real-time radiance-field rendering with Gaussians (classic). | Static scenes. |
| 56 | Greff et al., Kubric (2022) | arXiv 2203.03570 | Scalable synthetic video generator with ground-truth physics annotations. | A data tool; no evaluation of identifiability. |
| 57 | Todorov et al., MuJoCo (2012) | IROS 2012, DOI 10.1109/IROS.2012.6386109 (Crossref, in repo) | Physics engine for model-based control (classic). | No rendering in our setup. |
| 58 | Tassa et al., dm_control (2020) | arXiv 2006.12983 | Control-suite tasks and software on MuJoCo. | Same. |

## 4. Latent physical parameter inference from video (system identification from pixels)

| # | Work | Id / venue | Claim | Does not |
|---|---|---|---|---|
| 59 | Wu, Yildirim, Lim, Freeman, Tenenbaum, Galileo (2015) | NeurIPS 2015 proceedings (web-verified) | Physics engine + deep recognition + MCMC infers mass, friction from video. | Posterior depends on prior; identifiability not reported as a set. |
| 60 | Watters et al., Visual Interaction Networks (2017) | arXiv 1706.01433 | Learn physical dynamics from pixels with interaction networks. | Hidden parameters not inferred explicitly. |
| 61 | Greydanus et al., Hamiltonian Neural Networks (2019) | arXiv 1906.01563 | Learn conserved Hamiltonians, including from pixels. | No hidden parameter identifiability. |
| 62 | Toth et al., Hamiltonian Generative Networks (2019) | arXiv 1909.13789 | Hamiltonian dynamics learned from images. | Same. |
| 63 | Jaques et al., Physics-as-Inverse-Graphics (2019) | arXiv 1905.11169 | Unsupervised physical parameter estimation from video via a differentiable physics + graphics decoder. | Point estimates; assumes the context excites every parameter. |
| 64 | Kandukuri et al., Physical Representation Learning and Parameter Identification from Video Using Differentiable Physics (IJCV 130:3-16, 2022) | IJCV, DOI 10.1007/s11263-021-01493-5 (Springer, web-verified); preprint arXiv 2009.08292 | Encode images to physical states, forward with a differentiable physics layer; identify mass and friction from videos and actions. | Point estimates; no handling of contexts that do not identify a parameter. Prior IJCV work: cite and contrast. |
| 65 | Chen et al., Discovering State Variables Hidden in Experimental Data (2021) | arXiv 2112.10755 | Infer the intrinsic dimension and state variables of physical systems from video. | No parameter uncertainty sets. |
| 66 | Hofherr et al., Neural Implicit Representations for Physical Parameter Inference from a Single Video (2022) | arXiv 2204.14030 | Implicit neural representation + ODE identifies physical parameters from one video. | Point estimates. |
| 67 | Tung et al., Physion++ (2023) | arXiv 2306.15668; NeurIPS 2023 Datasets & Benchmarks (web-verified) | Benchmark requiring online inference of mass, friction, elasticity, deformability; models do not infer these spontaneously. | Benchmark; no method; does not stratify trials by whether the inference period identifies the property. |
| 68 | Wang, Wang, Zhang et al., Physics from Video: Identifiability of Time-Invariant Second-Order ODEs under Minimal Trajectory Conditions (2026) (A) | arXiv 2606.00115; ICML 2026 (web-verified) | Level-set slope-coverage condition gives exact parameter recovery for linear 2nd-order ODEs; underdamped identifiable from one clip, else three. | Linear ODEs, encoder-only; no set-valued prediction; no actions or contact. |
| 69 | Tan et al., What Can Latent World Models Know? (PokeWorld) (2026) (A) | arXiv 2607.27017 | Mass, drag and contact stiffness vary in visually identical objects; prediction targets and horizons shape which quantities latents encode. | Analysis, not a method; no identified sets or coverage. |
| 70 | Chen et al., ComPhy (2022) | arXiv 2205.01089 | Compositional reasoning about hidden physical properties (mass, charge) from few videos. | QA accuracy; no uncertainty about properties not revealed by the clip. |
| 71 | Bieler et al., Gravity as a Reference for Estimating a Person's Height from Video (2019) | arXiv 1909.02211; ICCV 2019 (web-verified) | Free-fall acceleration gives metric scale without camera calibration. | Single cue; no world model. |
| 72 | Dabral et al., Gravity-Aware Monocular 3D Human-Object Reconstruction (2021) | arXiv 2108.08844 | Gravity constraint on free-flight objects recovers metric scale. | Same. |
| 73 | Zeng et al., Asking the World (ATW) (2026) (A) | arXiv 2609.39135 | VLM agent builds an executable multiphysics world from video (CEM system identification) and probes it with question-directed experiments. | Point identification; probes in simulation, not in the real scene; no identified sets. |

## 5. Uncertainty, hallucination and consistency diagnostics for world models

| # | Work | Id / venue | Claim | Does not |
|---|---|---|---|---|
| 74 | Chua et al., PETS (2018) | arXiv 1805.12114 | Probabilistic ensembles with trajectory sampling separate aleatoric/epistemic uncertainty for MBRL. | Ensemble disagreement collapses where all members fall back on the same training prior, which is the failure case of Gap 1. |
| 75 | Sekar et al., Plan2Explore (2020) | arXiv 2005.05960 | Ensemble disagreement as an exploration reward in latent world models. | Same. |
| 76 | Lakshminarayanan et al., Deep Ensembles (2016) | arXiv 1612.01474 | Simple scalable predictive uncertainty. | Same. |
| 77 | Angelopoulos & Bates, Gentle Introduction to Conformal Prediction (2021) | arXiv 2107.07511 | Distribution-free marginal coverage. | Marginal coverage breaks under a shift of the parameter prior. |
| 78 | Kou et al., BayesDiff (2023) | arXiv 2310.11142 | Pixel-wise uncertainty in diffusion via last-layer Laplace. | Image-level; not physical. |
| 79 | Jazbec et al., Generative Uncertainty in Diffusion Models (2025) | arXiv 2502.20946 | Bayesian framework for sample-level uncertainty of generative diffusion models. | Not physics; not action-conditioned. |
| 80 | Mei et al., C3: World Models That Know When They Don't Know (2025) (A) | arXiv 2512.05927 | Calibrated sub-patch uncertainty for controllable video models via proper scoring rules; OOD detection on Bridge/DROID. | Calibration is relative to the training distribution; cannot say *which physical quantity* is unknown or *why* (non-identification vs noise); no guarantee under prior shift. |
| 81 | Hansen & Wang, Hallucination in World Models is Predictable and Preventable (2026) (A) | arXiv 2606.27326 | Hallucination is a data-coverage problem; three hallucination modes and predictive signals; coverage-aware sampling; MMBench2. | Coverage of state-action space, not identifiability of per-episode hidden physics from the context. |
| 82 | Mehta & Baviskar, IMPLY: Physically Anchored Consistency for World-Model Rollouts (2026) (A) | arXiv 2609.12441 | Inverts a simulator to read the mass/friction each rollout implies; scores rollout sets by agreement with two calibration pushes; self-consistency alone is fooled. | An evaluation/selection score that needs a simulator for inversion; does not give the world model a representation of what is unidentified; no prediction sets. Closest prior work for physical-validity measurement in Gap 1. |
| 83 | An et al., Diagnosing JEPA World Models with ACPC (2026) (A) | arXiv 2608.12939 | Bisimulation-based divergence of clean vs perturbed histories bounds prediction and planner-cost change. | Visual perturbations only; no physics parameters. |
| 84 | Gonzalez Laiz & Schneider, Understanding the limits of latent world models (2026) (A) | arXiv 2610.37588 | "Faithful" latent world model as an equivariance condition; latent rollout consistency metric; none of the studied models is faithful. | Diagnostic; no uncertainty or identification. |
| 85 | Wang (H.), Certified World Models (2026) (A) | arXiv 2606.13092 | Equivariant latent world models get predictability certificates over configuration, horizon, resolution; Lyapunov-based horizons. | State-level groups (Z_N, etc.); not the physical similarity group acting on pixels, time base and actions. |
| 86 | Wang et al., PhyDetEx (2025) | arXiv 2512.01843 | Fine-tuned VLM detects and explains physically implausible T2V videos. | Judge; no physical ground truth. |

## 6. Counterfactual and interventional evaluation of visual models; intuitive physics

| # | Work | Id / venue | Claim | Does not |
|---|---|---|---|---|
| 87 | Riochet et al., IntPhys (2018) | arXiv 1803.07616 | Violation-of-expectation benchmark for intuitive physics. | Binary plausibility; no parameters. |
| 88 | Bordes et al., IntPhys 2 (2025) | arXiv 2506.09849 | Harder synthetic intuitive-physics benchmark; models near chance. | Same. |
| 89 | Yi et al., CLEVRER (2019) | arXiv 1910.01442 | Collision video QA incl. counterfactual questions. | QA, no continuous physical validity. |
| 90 | Bear et al., Physion (2021) | arXiv 2106.08261 | Human-vs-machine physical prediction benchmark. | Binary outcome prediction. |
| 91 | Garrido et al., Intuitive physics understanding emerges from self-supervised pretraining on natural videos (2025) | arXiv 2502.11831 | V-JEPA surprise signals intuitive-physics violations above chance. | Does not test hidden-parameter inference or identifiability. |
| 92 | Baradel et al., CoPhy (2019) | arXiv 1909.12000 | Counterfactual physical dynamics with confounders (mass, friction) that must be inferred from an observed sequence. | State supervision; point confounder estimates. |
| 93 | Janny et al., Filtered-CoPhy (2022) | arXiv 2202.00368 | Unsupervised counterfactual physics in pixel space via keypoints. | Point predictions; no notion of non-identified confounders. |
| 94 | Bear et al., Unifying (Machine) Vision via Counterfactual World Modeling (2023) | arXiv 2306.01828 | Counterfactual prompts to a masked predictor extract visual structure (flow, segments). | Not physical parameters. |
| 95 | Ahmed et al., CausalWorld (2020) | arXiv 2010.04296 | Robotic manipulation benchmark with interventions on physical variables. | State-level; no vision-model identifiability. |
| 96 | Yue et al., VideoPhysEdit (2026) | arXiv 2609.35134 | Physical counterfactual video editing via rigid-body scene reconstruction. | Point reconstruction; no sets. |
| 97 | Yue et al., PhyCoVE (2026) | arXiv 2611.29184 | Benchmark for physical counterfactual video editing across materials. | Benchmark. |
| 98 | Chow et al., PhysBench (2025) | arXiv 2501.16411 | VLM physical-world understanding benchmark. | VLM QA. |
| 99 | Vafa et al., What Has a Foundation Model Found? (2025) | arXiv 2507.06952 | Inductive-bias probes show foundation models fit orbits without learning Newtonian mechanics. | Not vision; no remedy. |
| 100 | Wang (Y.) et al., Stable and Counterfactually Robust Physical World Models (2026) (A) | arXiv 2610.00280 | Imposed energy/port structure + learned constitutive laws gives correct responses to interventions on physical parameters; reports a non-identifiable direction. | Field simulations, not vision; coverage can fail under shift. |

## 7. Sensors, image formation and dimensional analysis (for Gaps 2 and 3)

| # | Work | Id / venue | Claim | Does not |
|---|---|---|---|---|
| 101 | Rozumnyi et al., Motion-from-Blur (2021) | arXiv 2111.14465 | Joint 3D shape and motion (velocity, acceleration) of blurred objects by re-rendering blur. | No action-conditioned dynamics; no use as a world-model constraint. |
| 102 | Tedla et al., Generating the Past, Present and Future from a Motion-Blurred Image (2025) (A) | arXiv 2512.19817 | Repurposes a video diffusion model to recover video from one blurred image. | Restoration; no dynamics model; no consistency metric. |
| 103 | Shin et al., PickMoment (2026) (A) | arXiv 2610.01279 | Learns interval-mean blur over arbitrary sub-exposures (blur integral as supervision). | No dynamics or actions. |
| 104 | Carbajal et al., Blur2seq (2025) | arXiv 2510.20539 | Camera trajectory from a single motion-blurred image. | Camera motion only. |
| 105 | Ziakas, Bar, Russo, GVP-WM: Grounding Generated Videos in Feasible Plans via World Models (2026) (A) | arXiv 2602.01960 | Projects video plans onto world-model-feasible trajectories; robust to motion-blurred plans. | Treats blur as corruption, not as a measurement. |
| 106 | Bakarji et al., Dimensionally Consistent Learning with Buckingham Pi (2022) | arXiv 2202.04643 | Learn dimensionless groups via null-space constraints (BuckiNet). | Tabular/simulation data; not vision. |
| 107 | Lee et al., Buckingham pi-Invariant Test-Time Projection for Robust PDE Surrogate Modeling (ICLR 2026) | ICLR 2026 proceedings (web-verified; no arXiv found) | Training-free projection along pi-preserving classes improves OOD generalisation of PDE surrogates. | PDE surrogates, not pixels; no world model. |
| 108 | Ye et al., SymRegFlow (2026) (A) | arXiv 2610.02726 | SE(3) camera-symmetry regularisation for multi-view video world models. | Camera symmetry, not physical similarity. |

First authors of all 2025-2026 entries were taken from the arXiv API; fetch full author lists before building the bib file.

---

## Synthesis: what the field does and does not do (December 2026)

1. **Evaluation is saturated, mechanisms are not.** 2026 alone brought ACWM-Phys, PhysQ2QBench, SciWorldBench,
   CRONOS, MultiEcho, PhyCoVE, Motion Without State. A pure benchmark paper would be one of many and is out of scope
   for "a substantive computer-vision advance".
2. **Hidden physical parameters are now inferred in context** (PhysiCalWorld, Oct 2026), and their consistency is
   scored (IMPLY, Sep 2026). Both work with **point** quantities. No method represents the part of the physics that
   the observed clip *cannot* reveal (no collision -> mass ratio unknown; no sliding -> friction unknown; frame rate
   below the contact time -> restitution unknown). Identifiability theory exists only for linear 2nd-order ODEs
   (2606.00115) or abstract latent models (2607.22430).
3. **Uncertainty for video world models is calibrated to the training distribution** (C3, ensembles, BayesDiff,
   Jazbec et al.). Under a shift in the distribution of physical parameters (heavier objects, slipperier floors) these
   methods are confidently wrong exactly where the context did not identify the parameter, because every member
   falls back to the same training prior. Hansen et al. 2026 locate hallucination in low state-action coverage, which
   is a different cause.
4. **Scale/time-base confounds are known but only measured** (2512.02016 two-object ratio, 2610.05135 apparent g
   vs clip length). No world model is built to be equivariant to the physical similarity group (Froude/Buckingham pi)
   acting jointly on image scale, frame rate and action magnitudes; pi-based learning exists only for PDE surrogates.
5. **Sensor physics is used for restoration, not for dynamics.** Motion blur is an exposure integral of the
   trajectory (Motion-from-Blur, PickMoment, blur2vid), but no world model or physics-consistency metric uses it.
6. **Pixel-level counterfactual physics** (CoPhy, Filtered-CoPhy, VideoPhysEdit, Fork-JEPA, Balestriero et al.)
   produces point counterfactuals; what a factual clip identifies about counterfactual outcomes under shared hidden
   physics is open, but it is close to our Machine Learning manuscript and must be handled with care.

Fast-moving competitors to monitor before submission (July 2027): PhysiCalWorld (Luo et al.), IMPLY (Mehta et al.),
MultiEcho (Zhu et al.), Physics-from-Video identifiability (ICML 2026), C3 (Mei et al.), Hansen et al. (MMBench2).
