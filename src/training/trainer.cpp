#include "snc/trainer.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>

namespace snc {

Trainer::Trainer(const SNNGraph& graph, const TrainConfig& cfg)
    : g_(graph), cfg_(cfg) {
  classes_ = std::max(1, g_.num_output_channels);

  // Signed weights initialised positive so the frozen graph spikes from step 0.
  std::mt19937_64 rng(cfg_.seed);
  std::uniform_real_distribution<float> wu(0.0f, cfg_.w_init);
  w_.resize(g_.num_synapses());
  for (float& w : w_) w = wu(rng);
  // Dale: fix each synapse's sign to its pre-neuron's polarity, and init with that sign.
  if (cfg_.dale) {
    syn_sign_.assign(g_.num_synapses(), 1);
    for (int i = 0; i < g_.num_neurons; ++i) {
      const int8_t s = (g_.sign[i] < 0) ? -1 : 1;
      for (int e = g_.row_ptr[i]; e < g_.row_ptr[i + 1]; ++e) {
        syn_sign_[e] = s;
        w_[e] = s * std::fabs(w_[e]);
      }
    }
  }
  syn_deliv_.assign(g_.num_synapses(), 0);
  neur_fire_.assign(g_.num_neurons, 0);

  // Channel -> input neuron ids (resolved once).
  chan_to_neurons_.assign(g_.num_input_channels, {});
  for (int id : g_.input_neurons) {
    const int c = g_.channel[id];
    if (c >= 0 && c < g_.num_input_channels) chan_to_neurons_[c].push_back(id);
  }

  // Random fixed feedback matrix B for hidden learning signals (broadcast
  // alignment). One row per internal (hidden) neuron.
  internal_idx_.assign(g_.num_neurons, -1);
  n_internal_ = 0;
  for (int i = 0; i < g_.num_neurons; ++i)
    if (g_.role[i] == GraphRole::INTERNAL) internal_idx_[i] = n_internal_++;
  std::normal_distribution<float> bn(0.0f, cfg_.feedback_scale);
  B_.resize(static_cast<std::size_t>(n_internal_) * classes_);
  for (float& b : B_) b = bn(rng);

  // Layer-wise feedback: one feedback weight per forward synapse, init random (the fixed-FA
  // control); the mirror aligns it to w[e]. Feedback flows back along the forward topology.
  if (cfg_.layerwise) {
    B_syn_.resize(g_.num_synapses());
    for (float& b : B_syn_) b = bn(rng);
  }

  // Readout edges: synapses from an INTERNAL neuron to an OUTPUT neuron. W_read[j,k] is
  // that synapse's (signed) weight; the mirror drives B[j,k] toward it.
  // NOTE: this is a READOUT mirror -- it aligns feedback to the internal->output weights.
  // In a >1-hidden-layer net only the LAST hidden layer has such edges, so earlier layers'
  // B rows decay to 0 and freeze; deep nets need a per-layer mirror (future work). Valid as
  // written for single-hidden-layer (the tested config) and the last-layer feedback.
  for (int i = 0; i < g_.num_neurons; ++i) {
    if (internal_idx_[i] < 0) continue;
    for (int e = g_.row_ptr[i]; e < g_.row_ptr[i + 1]; ++e) {
      const int p = g_.post_ids[e];
      if (g_.role[p] == GraphRole::OUTPUT && g_.channel[p] >= 0 && g_.channel[p] < classes_)
        readout_.push_back({e, internal_idx_[i], g_.channel[p]});
    }
  }
  mirror_rng_.seed(cfg_.seed ^ 0xDA1E5EEDC0DEULL);

  action_rng_.seed(cfg_.seed ^ 0xA5A5C0FFEEULL);
  reward_baseline_ = 1.0f / classes_;  // start the baseline at chance
}

void Trainer::set_weights(const std::vector<float>& w) {
  if (w.size() == w_.size()) w_ = w;
}

void Trainer::reset_stats() {
  std::fill(syn_deliv_.begin(), syn_deliv_.end(), 0);
  std::fill(neur_fire_.begin(), neur_fire_.end(), 0);
}

void Trainer::run_sample(const std::vector<float>& x, uint64_t sample_seed,
                         std::vector<float>& counts, std::vector<double>* elig,
                         long long& spikes, long long& events,
                         std::vector<long long>* syn_deliv,
                         std::vector<long long>* neur_fire) const {
  const int n = g_.num_neurons;
  const auto& rp = g_.row_ptr;
  const auto& post = g_.post_ids;
  const auto& del = g_.delays;
  const float thr = cfg_.lif.threshold;
  const float decay = cfg_.lif.decay;
  const float reset = cfg_.lif.reset;
  const int refr_steps = cfg_.lif.refractory;
  const float gamma = cfg_.surrogate_scale;
  const int T = cfg_.num_steps;

  int max_delay = 1;
  for (int s = 0; s < g_.num_synapses(); ++s)
    max_delay = std::max(max_delay, del[s]);
  const int ring_len = max_delay + 1;

  std::vector<float> v(n, 0.0f), ext(n, 0.0f), tr(n, 0.0f), psi(n, 0.0f);
  std::vector<int> refr(n, 0);
  std::vector<unsigned char> fired(n, 0);
  std::vector<float> ring(static_cast<std::size_t>(ring_len) * n, 0.0f);

  // Encode this sample into a per-step injection schedule.
  auto evs = encode(cfg_.encoder, x.data(), g_.num_input_channels, T, cfg_.enc,
                    sample_seed);
  std::vector<std::vector<std::pair<int, float>>> by_step(T);
  for (const InputEvent& e : evs) {
    if (e.time < 0 || e.time >= T) continue;
    if (e.channel_id < 0 || e.channel_id >= g_.num_input_channels) continue;
    for (int nid : chan_to_neurons_[e.channel_id])
      by_step[e.time].emplace_back(nid, e.amplitude);
  }

  std::fill(counts.begin(), counts.end(), 0.0f);

  for (int t = 0; t < T; ++t) {
    float* slot = &ring[static_cast<std::size_t>(t % ring_len) * n];
    for (const auto& kv : by_step[t]) ext[kv.first] += kv.second;

    // Integrate / fire / surrogate.
    for (int j = 0; j < n; ++j) {
      float vpre;
      if (refr[j] > 0) {
        --refr[j];
        v[j] = reset;
        vpre = reset;
        fired[j] = 0;
      } else {
        v[j] = decay * v[j] + ext[j] + slot[j];
        vpre = v[j];
        if (v[j] >= thr) {
          v[j] = reset;
          refr[j] = refr_steps;
          fired[j] = 1;
        } else {
          fired[j] = 0;
        }
      }
      ext[j] = 0.0f;
      slot[j] = 0.0f;
      // Triangular surrogate derivative, width = threshold.
      const float d = std::fabs(vpre - thr) / (thr > 0 ? thr : 1.0f);
      psi[j] = d < 1.0f ? gamma * (1.0f - d) : 0.0f;
      if (fired[j]) {
        ++spikes;
        if (neur_fire) ++(*neur_fire)[j];
        if (g_.role[j] == GraphRole::OUTPUT && g_.channel[j] >= 0)
          counts[g_.channel[j]] += 1.0f;
      }
    }

    // Low-passed pre-spike trace (bounded ~[0,1] at steady firing).
    for (int j = 0; j < n; ++j)
      tr[j] = decay * tr[j] + (1.0f - decay) * (fired[j] ? 1.0f : 0.0f);

    // Eligibility: E_s += psi_post(s) * tr_pre(s).  (pre = the CSR row owner)
    if (elig) {
      for (int i = 0; i < n; ++i) {
        const float tri = tr[i];
        if (tri == 0.0f) continue;
        for (int e = rp[i]; e < rp[i + 1]; ++e)
          (*elig)[e] += static_cast<double>(psi[post[e]]) * tri;
      }
    }

    // Deliver fired spikes into the future ring slots (signed weight).
    for (int i = 0; i < n; ++i) {
      if (!fired[i]) continue;
      for (int e = rp[i]; e < rp[i + 1]; ++e) {
        const int dt = (t + del[e]) % ring_len;
        ring[static_cast<std::size_t>(dt) * n + post[e]] += w_[e];
        ++events;
        if (syn_deliv) ++(*syn_deliv)[e];
      }
    }
  }
}

void Trainer::apply_update(const std::vector<double>& elig,
                           const std::vector<float>& counts, int label) {
  // Softmax over output-channel spike counts.
  std::vector<float> p(classes_);
  float mx = *std::max_element(counts.begin(), counts.end());
  double sum = 0.0;
  for (int k = 0; k < classes_; ++k) { p[k] = std::exp(counts[k] - mx); sum += p[k]; }
  for (int k = 0; k < classes_; ++k) p[k] /= static_cast<float>(sum);

  // Rung-0 diagnostic: policy entropy H = -sum_k p_k ln p_k (both modes).
  double H = 0.0;
  for (int k = 0; k < classes_; ++k)
    if (p[k] > 0.0f) H -= static_cast<double>(p[k]) * std::log(static_cast<double>(p[k]));
  dbg_sum_ent_ += H;

  // Output learning signal delta_k. Reward modes all optimise the SAME objective E[R]
  // (R = 1[action == label]); they differ only in the VARIANCE of the gradient estimate
  // (Rung-1 variance ladder). w -= lr*delta*E is REINFORCE ascent (label only scores an
  // action -- no target vector).
  std::vector<float> delta(classes_);
  if (cfg_.reward_mode) {
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    auto sample = [&]() { float r = u(action_rng_), cdf = 0.0f;
      for (int k = 0; k < classes_; ++k) { cdf += p[k]; if (r <= cdf) return k; } return classes_ - 1; };
    if (cfg_.reward_estimator == 2) {
      // L2 -- exact policy gradient: delta_k = p_label*(p_k - 1[k==label]). Deterministic,
      // zero action-sampling variance (the supervised gradient scaled by current reward p_label).
      const float pl = p[label];
      for (int k = 0; k < classes_; ++k) delta[k] = pl * (p[k] - (k == label ? 1.0f : 0.0f));
    } else if (cfg_.reward_estimator == 1) {
      // L1 -- RLOO: M actions, leave-one-out baseline b_m = (sum_j R_j - R_m)/(M-1); same PG,
      // lower variance, no learned critic and no bias.
      const int M = std::max(2, cfg_.reward_samples);
      std::vector<int> acts(M); std::vector<float> Rm(M); float sumR = 0.0f;
      for (int m = 0; m < M; ++m) { acts[m] = sample(); Rm[m] = (acts[m] == label) ? 1.0f : 0.0f; sumR += Rm[m]; }
      for (int k = 0; k < classes_; ++k) delta[k] = 0.0f;
      double advsum = 0.0;
      for (int m = 0; m < M; ++m) {
        const float adv = Rm[m] - (sumR - Rm[m]) / (M - 1);
        advsum += adv;
        for (int k = 0; k < classes_; ++k) delta[k] += adv * (p[k] - (k == acts[m] ? 1.0f : 0.0f));
      }
      for (int k = 0; k < classes_; ++k) delta[k] /= static_cast<float>(M);
      const double madv = advsum / M;
      dbg_sum_adv_ += madv; dbg_sumsq_adv_ += madv * madv;
    } else {
      // L0 -- single-sample REINFORCE + EMA baseline (the current worst-case variance).
      const int a = sample();
      const float R = (a == label) ? 1.0f : 0.0f;
      const float adv = R - reward_baseline_;
      for (int k = 0; k < classes_; ++k) delta[k] = adv * (p[k] - (k == a ? 1.0f : 0.0f));
      dbg_sum_adv_ += adv; dbg_sumsq_adv_ += static_cast<double>(adv) * adv;
      reward_baseline_ = cfg_.reward_baseline_decay * reward_baseline_ +
                         (1.0f - cfg_.reward_baseline_decay) * R;
    }
  } else {
    for (int k = 0; k < classes_; ++k) delta[k] = p[k] - (k == label ? 1.0f : 0.0f);
  }

  // Per-neuron learning signal L_j.
  std::vector<float> L(g_.num_neurons, 0.0f);
  for (int j = 0; j < g_.num_neurons; ++j)
    if (g_.role[j] == GraphRole::OUTPUT && g_.channel[j] >= 0 && g_.channel[j] < classes_)
      L[j] = delta[g_.channel[j]];

  if (cfg_.train_hidden && cfg_.layerwise) {
    // Feedback Alignment: propagate L backward along the forward edges. Neurons are
    // numbered contiguously by layer and edges go strictly forward, so DESCENDING id order
    // is reverse-layer order: when we reach hidden j, every post it targets is already set.
    const auto& rp = g_.row_ptr;
    if (cfg_.fb_norm && cfg_.layers.size() >= 3) {
      // Layer-by-layer, rescaling each hidden layer's L to unit RMS so the feedback signal
      // does not vanish/explode across depth (isolates alignment from magnitude).
      std::vector<int> off(cfg_.layers.size() + 1, 0);
      for (std::size_t l = 0; l < cfg_.layers.size(); ++l) off[l + 1] = off[l] + cfg_.layers[l];
      for (int l = static_cast<int>(cfg_.layers.size()) - 2; l >= 1; --l) {
        double sumsq = 0.0;
        int cnt = 0;
        for (int j = off[l]; j < off[l + 1]; ++j) {
          if (g_.role[j] != GraphRole::INTERNAL) continue;
          float s = 0.0f;
          for (int e = rp[j]; e < rp[j + 1]; ++e) s += B_syn_[e] * L[g_.post_ids[e]];
          L[j] = s;
          sumsq += static_cast<double>(s) * s;
          ++cnt;
        }
        const double rms = cnt ? std::sqrt(sumsq / cnt) : 0.0;
        if (rms > 1e-12)
          for (int j = off[l]; j < off[l + 1]; ++j) L[j] /= static_cast<float>(rms);
      }
    } else {
      for (int j = g_.num_neurons - 1; j >= 0; --j) {
        if (g_.role[j] != GraphRole::INTERNAL) continue;
        float s = 0.0f;
        for (int e = rp[j]; e < rp[j + 1]; ++e) s += B_syn_[e] * L[g_.post_ids[e]];
        L[j] = s;
      }
    }
  } else if (cfg_.train_hidden) {
    for (int j = 0; j < g_.num_neurons; ++j) {          // flat DFA
      if (internal_idx_[j] < 0) continue;
      const float* b = &B_[static_cast<std::size_t>(internal_idx_[j]) * classes_];
      float s = 0.0f;
      for (int k = 0; k < classes_; ++k) s += b[k] * delta[k];
      L[j] = s;
    }
  }

  // Gradient-descent step: w_s -= lr * L_post(s) * E_s / T  (T-normalised).
  const float scale = cfg_.lr / std::max(1, cfg_.num_steps);
  const auto& rp = g_.row_ptr;
  double gn2 = 0.0;                               // Rung-0: squared L2 norm of this sample's update
  for (int i = 0; i < g_.num_neurons; ++i)
    for (int e = rp[i]; e < rp[i + 1]; ++e) {
      const float lpost = L[g_.post_ids[e]];
      if (lpost == 0.0f) continue;
      const float upd = scale * lpost * static_cast<float>(elig[e]);
      gn2 += static_cast<double>(upd) * upd;
      w_[e] -= upd;
      w_[e] = std::clamp(w_[e], -cfg_.w_max, cfg_.w_max);
      if (!syn_sign_.empty())                    // Dale: never let the sign flip
        w_[e] = (syn_sign_[e] > 0) ? std::max(0.0f, w_[e]) : std::min(0.0f, w_[e]);
    }
  dbg_sum_gn_ += std::sqrt(gn2); dbg_sumsq_gn_ += gn2; ++dbg_n_;
}

Trainer::RewardDiag Trainer::reward_diag() const {
  RewardDiag d; d.n = dbg_n_;
  if (dbg_n_ > 0) {
    const double na = static_cast<double>(dbg_n_);
    const double ma = dbg_sum_adv_ / na;
    d.adv_var = std::max(0.0, dbg_sumsq_adv_ / na - ma * ma);
    d.entropy = dbg_sum_ent_ / na;
    d.grad_mean = dbg_sum_gn_ / na;
    d.grad_var = std::max(0.0, dbg_sumsq_gn_ / na - d.grad_mean * d.grad_mean);
  }
  return d;
}

void Trainer::reset_diag() {
  dbg_sum_adv_ = dbg_sumsq_adv_ = dbg_sum_ent_ = dbg_sum_gn_ = dbg_sumsq_gn_ = 0.0;
  dbg_n_ = 0;
}

void Trainer::mirror_step() {
  // Akrout weight mirror: probe the readout with noise xi, observe y = W_read . xi, and
  // nudge B toward the input->output correlation. Fixed point B[j,k] = W_read[j,k], so the
  // DFA feedback L_j = sum_k B[j,k] delta_k -> (W_read^T delta)_j -- backprop's feedback --
  // learned WITHOUT reading any weight/sign of W (only its response to xi).
  const int M = std::max(1, cfg_.mirror_batch);
  if (cfg_.layerwise) {
    // Global per-synapse probe: inject noise xi over all neurons, take ONE forward step
    // y = W . xi, and correlate. E[xi_pre * y_post] = w[e] * sigma^2 -> B_syn[e] -> w[e].
    const int n = g_.num_neurons;
    const auto& rp = g_.row_ptr;
    const auto& post = g_.post_ids;
    std::normal_distribution<float> nz(0.0f, cfg_.mirror_sigma);
    std::vector<float> xi(n), y(n);
    std::vector<double> acc(g_.num_synapses(), 0.0);
    for (int m = 0; m < M; ++m) {
      for (float& x : xi) x = nz(mirror_rng_);
      std::fill(y.begin(), y.end(), 0.0f);
      for (int i = 0; i < n; ++i) {
        const float xii = xi[i];
        for (int e = rp[i]; e < rp[i + 1]; ++e) y[post[e]] += w_[e] * xii;
      }
      for (int i = 0; i < n; ++i) {
        const float xii = xi[i];
        for (int e = rp[i]; e < rp[i + 1]; ++e)
          acc[e] += static_cast<double>(xii) * y[post[e]];
      }
    }
    const float a = 1.0f - cfg_.mirror_decay, lr = cfg_.mirror_lr / M;
    for (std::size_t e = 0; e < B_syn_.size(); ++e)
      B_syn_[e] = a * B_syn_[e] + lr * static_cast<float>(acc[e]);
    return;
  }
  if (readout_.empty()) return;
  std::normal_distribution<float> nz(0.0f, cfg_.mirror_sigma);
  std::vector<float> xi(n_internal_), y(classes_);
  std::vector<double> acc(static_cast<std::size_t>(n_internal_) * classes_, 0.0);
  for (int m = 0; m < M; ++m) {                 // average M noise probes -> denoise B*=W_read
    for (float& x : xi) x = nz(mirror_rng_);
    std::fill(y.begin(), y.end(), 0.0f);
    for (const ReadoutEdge& r : readout_)       // y_k = sum_j W_read[j,k] xi_j
      y[r.k] += w_[r.syn] * xi[r.iidx];
    for (int j = 0; j < n_internal_; ++j) {
      const float xj = xi[j];
      double* a = &acc[static_cast<std::size_t>(j) * classes_];
      for (int k = 0; k < classes_; ++k) a[k] += static_cast<double>(xj) * y[k];
    }
  }
  const float a = 1.0f - cfg_.mirror_decay, lr = cfg_.mirror_lr / M;
  for (std::size_t i = 0; i < B_.size(); ++i)   // B <- (1-decay) B + lr * <xi (x) y>
    B_[i] = a * B_[i] + lr * static_cast<float>(acc[i]);
}

double Trainer::sign_agreement() const {
  long long agree = 0, total = 0;
  if (cfg_.layerwise) {                          // per-synapse B_syn vs forward w
    for (int i = 0; i < g_.num_neurons; ++i) {   // only INTERNAL-pre edges (those used in FA)
      if (g_.role[i] != GraphRole::INTERNAL) continue;
      for (int e = g_.row_ptr[i]; e < g_.row_ptr[i + 1]; ++e) {
        if (w_[e] == 0.0f) continue;
        if ((B_syn_[e] >= 0.0f) == (w_[e] >= 0.0f)) ++agree;
        ++total;
      }
    }
    return total ? static_cast<double>(agree) / total : 0.0;
  }
  for (const ReadoutEdge& r : readout_) {
    const float w = w_[r.syn];
    if (w == 0.0f) continue;                    // undefined forward sign
    const float b = B_[static_cast<std::size_t>(r.iidx) * classes_ + r.k];
    if ((b >= 0.0f) == (w >= 0.0f)) ++agree;
    ++total;
  }
  return total ? static_cast<double>(agree) / total : 0.0;
}

EpochStats Trainer::train_epoch(const Dataset& train, const Dataset& test,
                                int epoch) {
  EpochStats st;
  std::vector<int> order(train.size());
  std::iota(order.begin(), order.end(), 0);
  std::mt19937_64 rng(cfg_.seed ^ (0x9e3779b97f4a7c15ULL * (epoch + 1)));
  std::shuffle(order.begin(), order.end(), rng);

  std::vector<float> counts(classes_, 0.0f);
  std::vector<double> elig(g_.num_synapses());
  double loss_sum = 0.0;
  int correct = 0;

  for (int idx : order) {
    std::fill(elig.begin(), elig.end(), 0.0);
    const uint64_t sseed = cfg_.seed ^ (0xD1B54A32D192ED03ULL * (idx + 1)) ^
                           (static_cast<uint64_t>(epoch) << 32);
    run_sample(train.x[idx], sseed, counts, &elig, st.spikes,
               st.synaptic_events, &syn_deliv_, &neur_fire_);

    // Loss + prediction for reporting.
    float mx = *std::max_element(counts.begin(), counts.end());
    double sum = 0.0;
    for (int k = 0; k < classes_; ++k) sum += std::exp(counts[k] - mx);
    const int y = train.y[idx];
    loss_sum += -(counts[y] - mx) + std::log(sum);
    int pred = 0;
    for (int k = 1; k < classes_; ++k)
      if (counts[k] > counts[pred]) pred = k;
    if (pred == y) ++correct;

    apply_update(elig, counts, y);
    if (cfg_.mirror && cfg_.train_hidden) mirror_step();   // keep B aligned to the drifting W_read
  }

  st.loss = train.size() ? loss_sum / train.size() : 0.0;
  st.train_acc = train.size() ? static_cast<double>(correct) / train.size() : 0.0;
  st.test_acc = evaluate(test);
  st.energy = 1.0 * st.spikes + 0.2 * st.synaptic_events;
  st.sign_agree = cfg_.mirror ? sign_agreement() : 0.0;
  return st;
}

double Trainer::evaluate(const Dataset& d) const {
  std::vector<float> counts(classes_, 0.0f);
  long long spikes = 0, events = 0;
  int correct = 0;
  for (int i = 0; i < d.size(); ++i) {
    // Fixed seed per sample so evaluation is deterministic across epochs.
    const uint64_t sseed = cfg_.seed ^ (0xD1B54A32D192ED03ULL * (i + 1));
    run_sample(d.x[i], sseed, counts, nullptr, spikes, events, nullptr, nullptr);
    int pred = 0;
    for (int k = 1; k < classes_; ++k)
      if (counts[k] > counts[pred]) pred = k;
    if (pred == d.y[i]) ++correct;
  }
  return d.size() ? static_cast<double>(correct) / d.size() : 0.0;
}

}  // namespace snc
