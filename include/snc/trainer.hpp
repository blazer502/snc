// Frozen-structure trainer (new-plan.md sections 8.1 & 8.4).
//
// Trains the synaptic weights of a FIXED SNNGraph topology with e-prop, a
// local, online approximation to BPTT (Bellec et al. 2020). The structural
// prior (which neurons connect to which, and with what delay) is held constant;
// only weights move -- this isolates the value of the topology itself.
//
// Learning rule (per sample, summed over the T-step window):
//   eligibility   E_s   = sum_t  psi_post(s)[t] * tr_pre(s)[t]
//   learn signal  L_j   = output: (softmax_j - onehot_j)          [delta]
//                         hidden: sum_k B[j,k] * delta_k           [random feedback]
//   update        w_s  -= lr * L_post(s) * E_s
// where psi is the surrogate spike derivative and tr is a low-passed pre-spike
// trace. The trainer owns its own SIGNED weight vector (topology + delays come
// from the graph), so learning is decoupled from the graph's Dale-sign layout.

#pragma once

#include <cstdint>
#include <random>
#include <vector>

#include "snc/dataset.hpp"
#include "snc/encoders.hpp"
#include "snc/runtime.hpp"  // LIFParams
#include "snc/snn_graph.hpp"

namespace snc {

struct TrainConfig {
  int num_steps = 30;
  LIFParams lif;                       // threshold / decay / reset / refractory
  Encoder encoder = Encoder::Poisson;
  EncoderParams enc;                   // gain / max_rate / threshold
  float lr = 0.02f;
  float w_init = 0.3f;                 // initial weight scale (uniform [0, w_init])
  float w_max = 4.0f;                  // weight clamp magnitude
  float surrogate_scale = 0.3f;        // gamma in the triangular surrogate
  float feedback_scale = 1.0f;         // random-feedback matrix scale
  bool train_hidden = true;            // false => readout-only (reservoir mode)
  // Weight-mirror feedback (Akrout 2019): instead of a FIXED random DFA matrix B,
  // LEARN B locally so it aligns to the forward readout weights (B -> W_read^T) using
  // only the readout's response to injected noise -- no weight/sign transport. On this
  // Dale substrate the forward signs are a candidate STATIONARY target (see --dale).
  bool mirror = false;
  float mirror_lr = 0.01f;             // Hebbian probe rate:  B += lr * xi (x) y
  float mirror_decay = 0.01f;          // B <- (1-decay) B + ... ; fixed point B* = W_read
  float mirror_sigma = 1.0f;           // probe-noise std
  int mirror_batch = 32;               // noise samples averaged per mirror step (denoises B)
  // Dale constraint: fix each weight's SIGN to its pre-neuron's polarity (excitatory /
  // inhibitory by cell type). This makes the forward sign structure STATIONARY, so the
  // mirror's sign target never moves -- the hypothesised reason it works better here.
  bool dale = false;
  // Layer-wise feedback: instead of flat DFA (output error broadcast to every hidden
  // neuron via B_[n_internal x classes]), propagate the learning signal BACKWARD along the
  // forward edges -- L_j = sum_{e: j->i} B_syn[e] * L_i -- so error reaches deep layers
  // through the topology, one hop at a time (Feedback Alignment). With --mirror the
  // per-synapse feedback B_syn is LEARNED to align to the forward weight w[e]; without it,
  // B_syn is fixed random (the FA control that Rung 3 shows collapses with depth).
  bool layerwise = false;
  // Per-layer feedback normalisation: rescale each hidden layer's L to unit RMS in the
  // backward pass, so the learning signal does not vanish/explode through many hops
  // (isolates alignment from feedback magnitude). Needs `layers` (widths per layer).
  bool fb_norm = false;
  std::vector<int> layers;             // [dim, hidden..., classes] -- for per-layer norm
  // Three-factor neuromodulated learning: instead of a supervised per-output
  // error, sample an action from the output, receive a single scalar reward
  // (right/wrong), and modulate the eligibility by the reward advantage
  // (REINFORCE). The brain's dopamine-gated rule; needs no target vector.
  bool reward_mode = false;
  float reward_baseline_decay = 0.99f; // EMA decay for the reward baseline
  // Rung-1 variance ladder (rung-c-scope): the REINFORCE gradient estimator, same reward
  // objective E[R], at decreasing variance. 0 = single-sample + EMA baseline (L0, current);
  // 1 = RLOO with `reward_samples` action samples + leave-one-out baseline (L1); 2 = exact
  // policy gradient delta_k = p_label*(p_k - 1[k==label]) -- deterministic, zero action-
  // sampling variance (L2, the variance->0 anchor). Used to test whether the structural
  // reward advantage survives as variance -> 0 (confound) or persists (real prior).
  int reward_estimator = 0;
  int reward_samples = 8;               // M for RLOO (L1)
  uint64_t seed = 1;
};

struct EpochStats {
  double loss = 0.0;
  double train_acc = 0.0;
  double test_acc = 0.0;
  long long spikes = 0;
  long long synaptic_events = 0;
  double energy = 0.0;                 // alpha*spikes + beta*events
  double sign_agree = 0.0;             // mirror mode: frac sign(B)==sign(W_read) over readout edges
};

class Trainer {
 public:
  Trainer(const SNNGraph& graph, const TrainConfig& cfg);

  // One pass over `train` (SGD, one update per sample), then evaluate on
  // `test`. Samples are visited in a seeded-shuffled order each epoch.
  EpochStats train_epoch(const Dataset& train, const Dataset& test, int epoch);

  // Argmax-accuracy over a dataset using current weights (no learning).
  double evaluate(const Dataset& d) const;

  // Weight carry-over across structural epochs (two-timescale co-training).
  const std::vector<float>& weights() const { return w_; }
  void set_weights(const std::vector<float>& w);  // size must == num_synapses

  // Rung-0 diagnostics (roadmap-v4 / rung-c-scope): per-sample REINFORCE-variance
  // signatures accumulated during train_epoch -- reward-advantage variance, policy
  // entropy, and the gradient-noise scale (mean / var of the applied update's L2 norm).
  // Used to test whether a structural arm's reward-tax tracks its gradient variance.
  struct RewardDiag { double adv_var = 0, entropy = 0, grad_mean = 0, grad_var = 0; long long n = 0; };
  RewardDiag reward_diag() const;
  void reset_diag();

  // Activity statistics consumed by the structural update. Accumulated during
  // train_epoch (not evaluate); indexed by current-graph synapse / neuron id.
  const std::vector<long long>& syn_deliveries() const { return syn_deliv_; }
  const std::vector<long long>& neuron_fires() const { return neur_fire_; }
  void reset_stats();

 private:
  const SNNGraph& g_;
  TrainConfig cfg_;

  std::vector<float> w_;               // signed weight per synapse
  std::vector<long long> syn_deliv_;   // per-synapse spike deliveries (training)
  std::vector<long long> neur_fire_;   // per-neuron firings (training)
  std::vector<float> B_;               // [num_internal * classes] feedback (fixed or mirror-learned)
  std::vector<int> internal_idx_;      // internal neuron id -> row in B_ (or -1)
  int n_internal_ = 0;
  int classes_ = 0;
  // Readout edges (internal j -> output channel k) for the mirror probe: the forward
  // map y = W_read . xi and the target W_read for the sign-agreement diagnostic.
  struct ReadoutEdge { int syn; int iidx; int k; };
  std::vector<ReadoutEdge> readout_;
  std::mt19937_64 mirror_rng_;
  std::vector<int8_t> syn_sign_;       // Dale mode: fixed sign (+1/-1) per synapse (else empty)
  std::vector<float> B_syn_;           // layerwise mode: per-synapse feedback weight (fixed or mirrored)
  std::mt19937_64 action_rng_;         // samples actions in reward_mode
  float reward_baseline_ = 0.0f;       // EMA reward (neuromodulator reference)
  // Rung-0 diagnostic accumulators (per-sample, reset via reset_diag()).
  double dbg_sum_adv_ = 0, dbg_sumsq_adv_ = 0, dbg_sum_ent_ = 0, dbg_sum_gn_ = 0, dbg_sumsq_gn_ = 0;
  long long dbg_n_ = 0;

  // Channel -> input neuron ids, resolved once for fast injection.
  std::vector<std::vector<int>> chan_to_neurons_;

  // Run the LIF window for one sample. Fills `counts` (per output channel).
  // When `elig` is non-null, also accumulates per-synapse eligibility E_s and
  // per-neuron surrogate-weighted activity needed for the weight update.
  void run_sample(const std::vector<float>& x, uint64_t sample_seed,
                  std::vector<float>& counts, std::vector<double>* elig,
                  long long& spikes, long long& events,
                  std::vector<long long>* syn_deliv,
                  std::vector<long long>* neur_fire) const;

  void apply_update(const std::vector<double>& elig,
                    const std::vector<float>& counts, int label);

  // Weight-mirror: one Akrout probe step driving B toward the forward readout weights,
  // transport-free (uses the readout only as a forward map on injected noise).
  void mirror_step();
  // Fraction of readout edges where sign(B[j,k]) == sign(W_read[j,k]) (chance 0.5).
  double sign_agreement() const;
};

}  // namespace snc
