/**
 * Exploratory M2 = M1 plus menu-level shifts in log sensitivity (h_m01_item_effects with one change). Not
 * preregistered. Each observation's log sensitivity adds sigma_menu * u_menu[g] (shared by every cell on menu g)
 * and sigma_arm_menu * v_arm_menu[g, a] (specific to arm a on menu g); both are shared by instructions and
 * presentations. Specification section 4.3. The M1 description follows.
 *
 * M1 description:
 * Specification: applications/seu_sensitivity_study/EXPLORATORY_ITEM_EFFECTS_20261202.md, sections 4.1-4.2.
 *
 * Choice logits are alpha_obs * (eta + item_dev): each arm has a fixed item deviation (its working value minus its
 * assessed expected utility), shared by its instruction cells and presentations. Within each block (an arm's pool
 * items, or an arm's items for one matched task) the deviation is tau[b] * B[b] * z_item[b], where the fixed
 * orthonormal basis B[b] spans the complement of the block's family indicators and its within-family-centred
 * assessed expected utilities (eta_tilde). Sensitivity, priors and coding are otherwise those of the frozen model.
 */
data {
  int<lower=1> J;
  int<lower=2> K;
  int<lower=2> R;
  int<lower=1> P;

  matrix<lower=0,upper=1>[J, R] eta;
  vector<lower=0,upper=1>[K] utility_values;

  int<lower=1> M_total;
  array[M_total] int<lower=1,upper=J> cell;
  array[M_total, R] int<lower=0,upper=1> I;
  array[M_total] int<lower=1> y;
  vector[M_total] s;

  matrix[J, P] X;
  array[J] int<lower=1> M_per_cell;

  int<lower=1> A;
  array[J] int<lower=1,upper=A> arm_of_cell;
  int<lower=1> NB;
  int<lower=1> Q;
  array[NB] int<lower=1,upper=A> block_arm;
  array[NB] matrix[R, Q] B;
  array[NB] vector[R] eta_tilde;
  array[NB] int<lower=2> block_size;

  int<lower=1> G;
  array[M_total] int<lower=1,upper=G> menu_of_obs;

  real<lower=0> prior_tau_sd;
  real<lower=0> prior_sigma_menu_sd;
  real<lower=0> prior_sigma_arm_menu_sd;
  int<lower=0,upper=1> save_observation_quantities;
}

transformed data {
  array[J] int cell_count = rep_array(0, J);
  array[M_total] int<lower=2> N_obs;
  array[M_total] int start;
  int total_alts = 0;
  int M_gq = save_observation_quantities ? M_total : 0;
  array[NB] real var_eta;

  if (utility_values[1] != 0 || utility_values[K] != 1)
    reject("utility_values must have endpoints 0 and 1");
  for (k in 2:K) {
    if (utility_values[k] <= utility_values[k - 1])
      reject("utility_values must be strictly increasing");
  }
  for (m in 1:M_total) {
    cell_count[cell[m]] += 1;
    N_obs[m] = sum(I[m]);
    start[m] = total_alts + 1;
    total_alts += N_obs[m];
    if (y[m] > N_obs[m])
      reject("y[", m, "] = ", y[m], " must be <= N_obs[", m, "] = ", N_obs[m]);
  }
  for (j in 1:J) {
    if (cell_count[j] != M_per_cell[j])
      reject("cell_count[", j, "] = ", cell_count[j], " but M_per_cell[", j, "] = ", M_per_cell[j]);
  }
  {
    real mean_size = mean(to_vector(N_obs));
    if (abs(mean(s)) > 1e-6)
      reject("s must be centered (mean 0); got mean(s) = ", mean(s));
    for (m in 1:M_total) {
      if (abs(s[m] - (N_obs[m] - mean_size)) > 1e-6)
        reject("s[", m, "] does not equal the centred menu size");
    }
  }
  for (b in 1:NB) {
    if (max(abs(B[b]' * B[b] - diag_matrix(rep_vector(1, Q)))) > 1e-8)
      reject("B[", b, "] must have orthonormal columns");
    if (max(abs(B[b]' * eta_tilde[b])) > 1e-8)
      reject("B[", b, "] must be orthogonal to eta_tilde[", b, "]");
    var_eta[b] = dot_self(eta_tilde[b]) / block_size[b];
    if (var_eta[b] <= 0)
      reject("eta_tilde[", b, "] must have positive variance");
  }

  array[total_alts] int active;
  {
    int pos = 1;
    for (m in 1:M_total) {
      for (r in 1:R) {
        if (I[m, r] == 1) {
          active[pos] = r;
          pos += 1;
        }
      }
    }
  }
}

parameters {
  real gamma0;
  vector[P] gamma;
  real gamma_size;
  real<lower=0> sigma_cell;
  vector[J] z_alpha;
  vector<lower=0>[NB] tau;
  array[NB] vector[Q] z_item;
  real<lower=0> sigma_menu;
  real<lower=0> sigma_arm_menu;
  vector[G] u_menu;
  matrix[G, A] v_arm_menu;
}

transformed parameters {
  vector[J] log_alpha_cell = gamma0 + X * gamma + sigma_cell * z_alpha;
  vector<lower=0>[J] alpha_cell = exp(log_alpha_cell);
  matrix[A, R] item_dev = rep_matrix(0, A, R);
  for (b in 1:NB) {
    item_dev[block_arm[b]] += tau[b] * (B[b] * z_item[b])';
  }
}

model {
  matrix[J, R] working = eta + item_dev[arm_of_cell];

  gamma0 ~ normal(2.5, 0.5);
  gamma ~ normal(0, 0.5);
  gamma_size ~ normal(0, 0.2);
  sigma_cell ~ normal(0, 0.3);
  z_alpha ~ std_normal();
  tau ~ normal(0, prior_tau_sd);
  for (b in 1:NB)
    z_item[b] ~ std_normal();
  sigma_menu ~ normal(0, prior_sigma_menu_sd);
  sigma_arm_menu ~ normal(0, prior_sigma_arm_menu_sd);
  u_menu ~ std_normal();
  to_vector(v_arm_menu) ~ std_normal();

  for (m in 1:M_total) {
    row_vector[N_obs[m]] value = working[cell[m], active[start[m]:(start[m] + N_obs[m] - 1)]];
    real alpha_m = exp(log_alpha_cell[cell[m]] + gamma_size * s[m] + sigma_menu * u_menu[menu_of_obs[m]]
                       + sigma_arm_menu * v_arm_menu[menu_of_obs[m], arm_of_cell[cell[m]]]);
    y[m] ~ categorical_logit(alpha_m * (value - max(value))');
  }
}

generated quantities {
  vector[NB] alignment_r2;
  real alpha_ratio_per_alt = exp(gamma_size);
  array[M_total] int y_pred;
  vector[M_gq] log_lik;
  vector[M_gq] alpha_obs;

  for (b in 1:NB) {
    real var_dev = square(tau[b]) * dot_self(z_item[b]) / block_size[b];
    alignment_r2[b] = var_eta[b] / (var_eta[b] + var_dev);
  }
  {
    matrix[J, R] working = eta + item_dev[arm_of_cell];
    for (m in 1:M_total) {
      row_vector[N_obs[m]] value = working[cell[m], active[start[m]:(start[m] + N_obs[m] - 1)]];
      real alpha_m = exp(log_alpha_cell[cell[m]] + gamma_size * s[m] + sigma_menu * u_menu[menu_of_obs[m]]
                       + sigma_arm_menu * v_arm_menu[menu_of_obs[m], arm_of_cell[cell[m]]]);
      vector[N_obs[m]] logits = alpha_m * (value - max(value))';
      y_pred[m] = categorical_logit_rng(logits);
      if (save_observation_quantities) {
        log_lik[m] = categorical_logit_lpmf(y[m] | logits);
        alpha_obs[m] = alpha_m;
      }
    }
  }
}
