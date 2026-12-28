# 11 · Deep Learning & Reinforcement Learning

> **Production status tags:** `[Production Workhorse]` MLP Classifier, Convolutional Neural Network (CNN), LSTM, GRU, Transformer Encoder · `[Specialized]` MLP Regressor, Residual CNN (ResNet-style), Autoencoder, Variational Autoencoder (VAE), Generative Adversarial Network (GAN), Deep Q-Network (DQN) · `[Foundational]` SimpleRNN, Tabular Q-Learning

This optional module covers the neural-network and reinforcement-learning algorithms associated with *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow*: dense MLPs for classification and regression, convolutional networks including a ResNet-style residual stack, recurrent and attention-based sequence models (SimpleRNN, LSTM, GRU, Transformer encoder), unsupervised generative representations (Autoencoder, VAE, GAN), and tabular / deep reinforcement learning (Q-Learning, DQN). It benchmarks **thirteen algorithms** across task-appropriate datasets using Keras 3 / TensorFlow 2.

TensorFlow is **not required** for the other nine modules. Imports are lazy, so running `pytest`, importing the Streamlit app, or working with classical modules works without TensorFlow installed. Install the optional deep-learning dependencies before running this pipeline:

```bash
pip install -r requirements.txt -r requirements-dl.txt
```

The architectures and epoch budgets are deliberately small and CPU-friendly (the full pipeline runs in a few minutes on a laptop CPU) while exercising the real Keras/TensorFlow APIs: Sequential and Functional models, subclassed layers, callbacks, `tf.data.Dataset`, `tf.GradientTape`, and `@tf.function`.

---

## 1. Mathematical intuition & objective functions

Everything in this module is trained by gradient descent on mini-batches. For a parameter vector $\theta$, the update is

$$
\theta_{t+1} = \theta_t - \eta\,\nabla_\theta \mathcal{L}(\theta_t; \mathcal{B}_t),
$$

where $\mathcal{B}_t$ is a mini-batch and $\mathcal{L}$ is the task loss below. TensorFlow's autodiff computes the gradients; Adam adapts per-parameter step sizes.

### 1.1 MLP Classifier

A multilayer perceptron composes affine maps and elementwise non-linearities:

$$
h^{(1)} = \sigma(W_1 x + b_1), \quad h^{(2)} = \sigma(W_2 h^{(1)} + b_2), \quad
\hat{p} = \operatorname{sigmoid}(w^\top h^{(2)} + b),
$$

with ReLU activations, dropout ($p=0.2$) for regularization, and binary cross-entropy loss

$$
\mathcal{L} = -\frac{1}{n}\sum_{i=1}^{n}\left[y_i\log \hat{p}_i + (1-y_i)\log(1-\hat{p}_i)\right].
$$

The benchmark uses 30 breast-cancer features, 32→16 hidden units, and early stopping on a validation split. MLPs are universal approximators for tabular data when features are scaled, but they need more data and tuning than gradient-boosted trees in many structured tasks.

### 1.2 MLP Regressor

The same architecture predicts a continuous target with a linear output unit and mean-squared error:

$$
\mathcal{L} = \frac{1}{n}\sum_{i=1}^{n}\left(y_i - \hat{y}_i\right)^2.
$$

Both features and target are standardized (`StandardScaler`) so the squared loss is well-conditioned; predictions are inverse-transformed for evaluation on California Housing. The network (64→32→1) learns smooth non-linear interactions but cannot extrapolate far outside the training target range.

### 1.3 Convolutional Neural Network (CNN)

A convolution applies a shared kernel $K$ across spatial positions:

$$
(f * K)(i,j) = \sum_{u,v} f(i+u, j+v)\,K(u,v).
$$

Weight sharing gives translation equivariance and far fewer parameters than a dense layer over pixels. The benchmark applies two `Conv2D → ReLU → MaxPool` blocks (16 then 32 filters, 3×3 kernels, `padding="same"`) to normalized 8×8 digit images, then flattens and classifies with a dense softmax head under sparse categorical cross-entropy:

$$
P(y=c \mid x) = \frac{e^{z_c}}{\sum_{j=1}^{10} e^{z_j}},
\qquad
\mathcal{L} = -\frac{1}{n}\sum_i \log P(y_i \mid x_i).
$$

Pooling reduces spatial resolution and builds a small translation-invariant receptive field. On tiny 8×8 digits a compact CNN already trains in seconds on CPU yet demonstrates the full convolution/pooling pipeline.

### 1.4 Residual CNN (ResNet-style)

Very deep plain networks suffer from optimization degradation: adding layers can increase training error. A residual block adds the input of the block to its transformed output through an identity shortcut:

$$
y = F(x; \{W_i\}) + x,
$$

where $F$ is two 3×3 convolutions. Gradients flow directly through the identity path, making deeper stacks easier to optimize. The benchmark builds a Functional Keras model with two residual blocks (16 filters each) on 8×8 digits, global average pooling, and a dense softmax head. On small images the residual model has more parameters than the plain CNN and is tagged `[Specialized]`; on larger/deeper vision tasks the skip connection is the standard design.

### 1.5 Recurrent networks: SimpleRNN, LSTM, GRU

Recurrent networks process a sequence step by step, maintaining a hidden state:

$$
h_t = \tanh(W_x x_t + W_h h_{t-1} + b).
$$

A **SimpleRNN** is this vanilla recurrence; gradients over long sequences shrink or explode ($\prod_t \partial h_t / \partial h_{t-1}$), so it forgets long-range dependencies. **LSTM** adds gated memory cells:

$$
\begin{aligned}
i_t &= \sigma(W_i [h_{t-1}, x_t] + b_i), &
f_t &= \sigma(W_f [h_{t-1}, x_t] + b_f),\\
o_t &= \sigma(W_o [h_{t-1}, x_t] + b_o), &
\tilde{c}_t &= \tanh(W_c [h_{t-1}, x_t] + b_c),\\
c_t &= f_t \odot c_{t-1} + i_t \odot \tilde{c}_t, &
h_t &= o_t \odot \tanh(c_t).
\end{aligned}
$$

**GRU** simplifies the LSTM to two gates (update and reset):

$$
z_t = \sigma(W_z[h_{t-1}, x_t]),\quad
r_t = \sigma(W_r[h_{t-1}, x_t]),\quad
\tilde{h}_t = \tanh(W_h[r_t \odot h_{t-1}, x_t]),\quad
h_t = (1-z_t)\odot h_{t-1} + z_t \odot \tilde{h}_t.
$$

All three use 32 hidden units and classify 24-step noisy sinusoidal waveforms into three frequencies (0.12, 0.24, 0.36 cycles/step). The gated models handle the longer dependencies better, while SimpleRNN serves as the pedagogical baseline. Recurrence is sequential, so training is less GPU-parallel than attention.

### 1.6 Transformer Encoder

Self-attention computes pairwise compatibility and mixes information across all positions in parallel:

$$
\operatorname{Attention}(Q,K,V) = \operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V,
$$

with multi-head projections and residual `Add` + `LayerNormalization` blocks. Since attention is permutation-equivariant, sinusoidal or learned **positional embeddings** are added to the input. The benchmark is a lightweight encoder: 1-D convolution to 16 channels, learned positional embedding, 2-head multi-head attention (`key_dim=8`), a 32-unit feed-forward block, global max pooling, and a softmax head. It matches or beats recurrent models on the short synthetic waveforms and is the modern default for sequence and text tasks, at $O(T^2)$ attention cost.

### 1.7 Autoencoder

An autoencoder learns a bottleneck representation by reconstructing its input:

$$
\mathcal{L}_{\text{AE}} = \frac{1}{n}\sum_{i=1}^{n}\left\lVert x_i - g(f(x_i))\right\rVert_2^2,
$$

where the encoder $f:\mathbb{R}^{64}\to\mathbb{R}^{8}$ compresses 8×8 digit pixels and the decoder $g$ reconstructs them. The bottleneck forces the model to retain the most salient variation; the encoder can be used for denoising, compression, visualization or anomaly scores (high reconstruction error on unusual inputs). This is an undercomplete deterministic autoencoder with sigmoid outputs in $[0,1]$.

### 1.8 Variational Autoencoder (VAE)

A VAE places a prior $p(z)=\mathcal{N}(0,I)$ on the latent code and learns an approximate posterior $q_\phi(z\mid x)=\mathcal{N}(\mu_\phi(x), \operatorname{diag}(\sigma_\phi^2(x)))$ by maximizing the evidence lower bound (ELBO):

$$
\mathcal{L}_{\text{VAE}} = \mathbb{E}_{q_\phi(z\mid x)}\left[\log p_\theta(x\mid z)\right] - \mathrm{KL}\!\left(q_\phi(z\mid x)\,\Vert\,p(z)\right).
$$

Gradients through the sampling step use the **reparameterization trick** $z = \mu + \sigma \odot \varepsilon$, $\varepsilon \sim \mathcal{N}(0,I)$, implemented in a custom Keras layer. The benchmark trains with an explicit `tf.GradientTape` loop and `@tf.function` over a shuffled `tf.data.Dataset`, using a small KL weight (`0.01`) on a 8-dimensional latent bottleneck. Unlike the deterministic autoencoder, the VAE latent space is smooth and supports sampling/generation; reconstruction error alone is not the objective, so its MSE can differ slightly from the AE.

### 1.9 Generative Adversarial Network (GAN)

A GAN trains two networks in a minimax game:

$$
\min_G \max_D \; \mathbb{E}_{x\sim p_{\text{data}}}[\log D(x)] + \mathbb{E}_{z\sim p(z)}[\log(1-D(G(z)))].
$$

The generator $G$ maps 8-dimensional Gaussian noise to 2-D points; the discriminator $D$ scores real vs fake points. The benchmark uses BCE-with-logits, Adam ($\eta=2\times10^{-4}$, $\beta_1=0.5$), two separate gradient updates per step, and 2,500 steps on an eight-mode ring of Gaussians. Generated sample quality is summarized by the energy distance between real and generated clouds

$$
\mathcal{D}^2 = 2\,\mathbb{E}\lVert X-Y\rVert - \mathbb{E}\lVert X-X'\rVert - \mathbb{E}\lVert Y-Y'\rVert
$$

(lower is better; 0 for identical distributions). GANs produce sharp samples and need no explicit likelihood, but training is unstable, sensitive to architecture/learning rates, and lacks a reliable convergence metric.

### 1.10 Tabular Q-Learning

Reinforcement learning models an agent interacting with an environment via states $s$, actions $a$, rewards $r$ and transitions. Q-Learning estimates the optimal action-value function

$$
Q^*(s,a) = \mathbb{E}\left[r_t + \gamma \max_{a'} Q^*(s_{t+1}, a') \mid s_t=s, a_t=a\right]
$$

with the off-policy TD update

$$
Q(s,a) \leftarrow Q(s,a) + \alpha\left[r + \gamma \max_{a'} Q(s',a') - Q(s,a)\right].
$$

The benchmark uses a deterministic 4×4 GridWorld: 16 one-hot states, four actions (up/right/down/left), reward $+1$ at the goal $(3,3)$, $-0.04$ per step, 40-step episode limit, $\alpha=0.1$, $\gamma=0.95$, 200 episodes with $\epsilon$-greedy exploration ($\epsilon=0.3$). A tabular Q-table needs no function approximation and is fully inspectable, but scales only to small discrete state/action spaces.

### 1.11 Deep Q-Network (DQN)

DQN replaces the Q-table with a neural network $Q_\theta(s,a)$ and stabilizes bootstrapped targets with **experience replay** and a periodically synchronized **target network**:

$$
\mathcal{L}(\theta) = \mathbb{E}_{(s,a,r,s')\sim \mathcal{D}}\left[\left(r + \gamma (1-d)\max_{a'} Q_{\theta^-}(s',a') - Q_\theta(s,a)\right)^2\right],
$$

where $\mathcal{D}$ is a replay buffer and $\theta^-$ are slow-moving target weights. The benchmark trains a 16→32→32→4 MLP on the same GridWorld, with buffer size 5,000, batch size 32, $\epsilon$ decayed from 1.0 to 0.05 over 220 episodes, target-network sync every 10 episodes, and 250 episodes total. DQN handles high-dimensional/continuous states where tables are impossible but is slower, less stable, and more sensitive to hyperparameters than tabular Q-Learning.

---

## 2. Production status rationale

| Algorithm | Status | Why |
|---|---|---|
| MLP Classifier | `[Production Workhorse]` | Strong, flexible tabular baseline when features are scaled; needs tuning and lacks tree ensembles' out-of-the-box ease |
| MLP Regressor | `[Specialized]` | Smooth non-linear regression for large numeric datasets; often beaten by boosting on small/medium tabular data |
| Convolutional Neural Network (CNN) | `[Production Workhorse]` | Default architecture for images, spectrograms and local spatial patterns; parameter sharing is highly efficient |
| Residual CNN (ResNet-style) | `[Specialized]` | Enables very deep vision networks via skip connections; overkill on tiny 8×8 digits but essential on larger images |
| SimpleRNN | `[Foundational]` | Teaching baseline for sequence recurrence; vanishing gradients limit long-range dependencies |
| LSTM | `[Production Workhorse]` | Proven gated recurrent architecture for sequences with long-range dependencies; slower than attention to train |
| GRU | `[Production Workhorse]` | Lighter gated alternative to LSTM with comparable accuracy and faster training |
| Transformer Encoder | `[Production Workhorse]` | Parallel self-attention is the modern standard for text/sequence tasks; quadratic cost in sequence length |
| Autoencoder | `[Specialized]` | Compact representation, denoising, compression and reconstruction-error anomaly detection |
| Variational Autoencoder (VAE) | `[Specialized]` | Principled latent-variable generation and smooth latent spaces; blurrier likelihoods and posterior-collapse risk |
| Generative Adversarial Network (GAN) | `[Specialized]` | Sharp high-fidelity generation, but unstable training and no reliable likelihood/convergence measure |
| Tabular Q-Learning | `[Foundational]` | Exact, interpretable RL baseline for small discrete environments; state space explodes combinatorially |
| Deep Q-Network (DQN) | `[Specialized]` | Neural Q-learning for high-dimensional states; needs replay/target networks and careful tuning |

---

## 3. Trade-off comparison

| Algorithm | Status | Training speed | Inference latency | Scalability | Missing values | Interpretability | Key hyperparameters |
|---|---|---|---|---|---|---|---|
| MLP Classifier | [Production Workhorse] | Moderate on CPU; fast on GPU | Microseconds–milliseconds | High; mini-batches and GPU | No — impute and scale first | Low–moderate | hidden units, activation, dropout, learning rate, batch size, epochs |
| MLP Regressor | [Specialized] | Moderate; small dense networks converge quickly | Microseconds–milliseconds | High; GPU for wide layers | No — impute and standardize features/target | Low–moderate | depth, width, activation, learning rate, target scaling, epochs |
| Convolutional Neural Network (CNN) | [Production Workhorse] | Moderate–slow on CPU; fast on GPU | Low–moderate | High for images/spectrograms | No — normalize pixels | Low | filters, kernel size, pooling, stride, depth, dropout |
| Residual CNN (ResNet-style) | [Specialized] | Moderate; skip connections add small overhead | Low–moderate | High; enables much deeper networks | No — normalize inputs | Low–moderate | blocks, filters, kernel size, normalization |
| SimpleRNN | [Foundational] | Moderate; sequential dependency limits parallelism | Low–moderate | Limited by vanishing/exploding gradients | No — impute/resample sequences | Low–moderate | units, sequence length, activation, return_sequences |
| LSTM | [Production Workhorse] | Slow–moderate; gated updates are sequential | Moderate | Good for long sequences; less parallel than attention | No — handle explicitly in preprocessing | Low–moderate | units, dropout, recurrent_dropout, sequence length |
| GRU | [Production Workhorse] | Moderate; fewer gates than LSTM | Moderate | Good for long sequences; lighter memory | No — handle explicitly in preprocessing | Low–moderate | units, reset_after, dropout, sequence length |
| Transformer Encoder | [Production Workhorse] | Fast on GPU; moderate CPU for short sequences | Low–moderate | Excellent with parallel hardware; $O(T^2)$ attention | No — pad/mask explicitly | Moderate (attention, not causal) | model dimension, heads, feed-forward width, layers, positional encoding |
| Autoencoder | [Specialized] | Fast for small dense inputs | Microseconds (encoder only) | High; bottleneck controls compression | No — impute or mask | Moderate | latent dimension, hidden layers, activation, loss, epochs |
| Variational Autoencoder (VAE) | [Specialized] | Moderate; AE cost + KL and sampling | Microseconds | High; prior enables sampling | No — impute first | Moderate–low | latent dimension, KL weight, hidden layers, learning rate, epochs |
| Generative Adversarial Network (GAN) | [Specialized] | Moderate–slow; unstable inner loop | Microseconds (generator) | Good with GPU; sensitive to balance | No — complete data required | Low | latent dim, depth, lr, beta1, steps, batch size |
| Tabular Q-Learning | [Foundational] | Very fast for small tables | Microseconds (lookup) | Limited; combinatorial state growth | Not applicable | High (Q-values) | learning rate, discount, epsilon, episodes |
| Deep Q-Network (DQN) | [Specialized] | Slow–moderate; replay + target sync | Low–moderate | Good for high-dimensional states | No — consistent state encoding | Low–moderate | replay size, batch size, epsilon schedule, target update, network size |

---

## 4. Benchmark design

Different algorithms are evaluated on task-appropriate datasets and metrics, so **accuracy is only comparable within the same task** (e.g., the three sequence models and Transformer on the same waveform split). All splits are deterministic with `RANDOM_STATE = 42`.

| Algorithm(s) | Dataset | Split / input | Key settings | Primary metric(s) |
|---|---|---|---|---|
| MLP Classifier | Breast Cancer Wisconsin (569 × 30) | Stratified 80/20, standardized | 32→16→dropout 0.2→1, Adam, 25 epochs, batch 32, early stopping patience 5 | Accuracy, F1, ROC-AUC, PR-AUC, log-loss, Brier |
| MLP Regressor | California Housing 4,000-row subsample (8 features) | 80/20, X and y standardized | 64→32→1 ReLU, Adam 1e-3, MSE, 40 epochs, batch 64, early stopping patience 4 | RMSE, MAE, MAPE, R² |
| CNN | 8×8 Digits (1,797 × 64, 10 classes) | Stratified 80/20, pixels /16 | Conv16→Pool→Conv32→Pool→Dense64→Dense10, 12 epochs, batch 64 | Accuracy, F1, OVR ROC-AUC, log-loss |
| Residual CNN (ResNet-style) | 8×8 Digits | Same split | Conv16 stem + 2 residual blocks (2 Conv16 each), global avg pooling, Dense64→10, 18 epochs | Accuracy, F1, OVR ROC-AUC, log-loss |
| SimpleRNN / LSTM / GRU | Synthetic sinusoidal waveforms (750 × 24 × 1, 3 classes) | Stratified 80/20 | 32 units → Dense3 softmax, 20 epochs, batch 32 | Accuracy, F1, OVR ROC-AUC, log-loss |
| Transformer Encoder | Same waveforms | Same split | Conv1D16 + positional embedding, 2-head attention (`key_dim=8`), FFN 32→16, global max pool, Adam 2e-3, 22 epochs | Accuracy, F1, OVR ROC-AUC, log-loss |
| Autoencoder | 8×8 Digits as 64-dim vectors, /16 | 80/20 | 64→32→8 latent→32→64 sigmoid, MSE, 15 epochs, batch 64 | Reconstruction MSE |
| Variational Autoencoder (VAE) | Same digits vectors | Same split | 8-dim latent, KL weight 0.01, custom sampling layer + `GradientTape`, 20 epochs, batch 64 | Reconstruction MSE (mean-code decode) |
| Generative Adversarial Network (GAN) | 2-D eight-Gaussians ring (2,000 points) | Full set, batch 64 | G 8→64→64→2; D 2→64→32→1; Adam 2e-4, β1=0.5; 2,500 steps | Energy distance (lower is better) |
| Tabular Q-Learning | 4×4 GridWorld, 16 one-hot states | 200 training episodes, 50 greedy eval episodes | α=0.1, γ=0.95, ε=0.3, reward +1 goal / −0.04 step, 40-step cap | Success rate, mean return |
| Deep Q-Network (DQN) | Same GridWorld, one-hot states | 250 training episodes, 50 greedy eval episodes | 16→32→32→4, replay 5,000, batch 32, ε 1→0.05 over 220 episodes, target sync every 10, γ=0.95 | Success rate, mean return |

---

## 5. Run it

```bash
# 1. install the optional deep-learning stack
pip install -r requirements.txt -r requirements-dl.txt

# 2. run the benchmark
python 11_deep_learning_and_rl/pipeline.py
```

The pipeline trains all thirteen models, writes artifacts under `artifacts/11_deep_learning_and_rl/`, and prints a comparison table:

```text
benchmark.csv · models.joblib · metadata.json · predictions.csv
plots/training_curves.png · plots/mlp_roc_pr.png · plots/digits_confusion.png
plots/reconstructions.png · plots/gan_samples.png · plots/rl_learning_curves.png
plots/mlp_regressor_diagnostics.png
```

Verified results from the reference verification run (CPU, TensorFlow 2.21 / Keras 3.13, `RANDOM_STATE = 42`; training is stochastic at the batch/sample level, so small variation is expected):

| Algorithm | Task / dataset | Verified result |
|---|---|---|
| MLP Classifier | Breast Cancer | Accuracy 0.9649 · F1 0.9722 · ROC-AUC 0.9937 |
| MLP Regressor | California Housing subsample | RMSE 0.5817 · R² 0.7296 |
| CNN | 8×8 Digits | Accuracy 0.9583 · F1 0.9575 · OVR ROC-AUC 0.9990 |
| Residual CNN (ResNet-style) | 8×8 Digits | Accuracy 0.8778 · F1 0.8771 · OVR ROC-AUC 0.9922 |
| SimpleRNN | Sinusoidal waveforms | Accuracy 0.9800 · F1 0.9797 |
| LSTM | Sinusoidal waveforms | Accuracy 0.9200 · F1 0.9196 |
| GRU | Sinusoidal waveforms | Accuracy 0.9867 · F1 0.9866 |
| Transformer Encoder | Sinusoidal waveforms | Accuracy 0.9933 · F1 0.9933 |
| Autoencoder | Digits reconstruction | Reconstruction MSE 0.0376 |
| Variational Autoencoder (VAE) | Digits reconstruction | Reconstruction MSE 0.0303 |
| Generative Adversarial Network (GAN) | Eight-Gaussians ring | Energy distance 0.3857 (lower is better) |
| Tabular Q-Learning | 4×4 GridWorld | Success rate 1.0000 · mean return 0.8000 |
| Deep Q-Network (DQN) | 4×4 GridWorld | Success rate 1.0000 · mean return 0.8000 |

The perfect 0.8 return on the 4×4 GridWorld corresponds to the optimal path: six moves from (0,0) to (3,3), with −0.04 on each of the first five steps plus +1.0 on the final step (−5 × 0.04 + 1.0 = 0.8). Both RL agents find that shortest path.

Live prediction in the workbench is available for **MLP Classifier** using the 30-feature breast-cancer schema. Other module 11 models are task-specific (images, sequences, latent 2-D data or RL states) and are benchmark-only; requesting them from `predict_live` raises an informative error.

---

## 6. Notebook

`notebook.ipynb` walks through: environment and optional TensorFlow check, dataset overview (breast cancer, digits, waveform, Gaussian ring), a small MLP classifier trained from scratch, training curves for the dense/recurrent/transformer models, digit reconstructions and GAN samples, RL GridWorld trajectories/return curves, and a comparison against the classical tabular modules.

---

## 7. Practical notes

- **Scale inputs and targets.** Neural networks converge poorly on unscaled tabular features; both MLP Classifier and MLP Regressor standardize inputs inside a train-only fit (the regressor also standardizes the target).
- **Trees vs neural nets on tabular data.** On small/medium structured datasets, gradient-boosted trees (module 05) usually match or beat MLPs with far less tuning. Neural networks shine with large datasets, unstructured inputs (images, sequences, text), multi-task/transfer learning and GPU scale.
- **Why did the deeper residual CNN score lower here?** In this run the plain CNN converged in 12 epochs to 0.958 test accuracy while the deeper residual model reached 0.878 in 18 epochs without learning-rate scheduling or batch normalization. Residual connections enable deeper networks to train, but they do not guarantee a win at tiny image sizes and short budgets; on real image resolutions, add normalization, augmentation and longer schedules. This is an explicit honesty point in the benchmark.
- **Recurrent vs attention.** GRU/LSTM/Transformer all separate the three frequencies well; attention trains more in parallel and captures long-range interactions, while recurrent models stream step-by-step and have smaller per-step state. On longer sequences, consider positional encoding + masking carefully.
- **Autoencoder vs VAE.** Use an autoencoder for compression/denoising or reconstruction-error anomaly scores. Use a VAE when you need a smooth latent prior for sampling or interpolation; watch the KL weight — too large causes posterior collapse (the decoder ignores $z$), too small approaches a deterministic autoencoder.
- **GANs are hard to evaluate.** Energy distance on a 2-D toy dataset checks that samples cover the data modes, but real image GANs need FID/precision-recall, visual inspection and careful monitoring of discriminator/generator balance.
- **RL reproducibility.** Q-Learning and DQN are seeded, but DQN performance depends on replay sampling, target-sync frequency and ε schedule. The GridWorld is a deterministic toy check that the learning loop works; production RL needs environment versioning, reward-shaping audits and much larger evaluation suites.
- **Dependency footprint.** TensorFlow installs are large and version-sensitive. The rest of ML-Foundry deliberately imports Keras lazily so classical modules, tests and the Streamlit workbench run without it.
