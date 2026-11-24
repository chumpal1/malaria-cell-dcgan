# Malaria Cell DCGAN

A Deep Convolutional GAN trained to generate 64×64 RGB images of red blood cells from the NIH Malaria dataset, with a diagnostic look at why training broke down.

Built for **MET CS 767** at Boston University. It is adapted from the [TensorFlow DCGAN tutorial](https://www.tensorflow.org/tutorials/generative/dcgan) (Apache 2.0) and course materials by Prof. Eric Braude.

## What's in the notebook

| Section | What it does |
|---|---|
| Data | Loads `malaria` from TensorFlow Datasets, resizes to 64×64, scales to [-1, 1] for a `tanh` output |
| Generator | Dense → 4×4×512, then four `Conv2DTranspose` upsampling blocks (BatchNorm + LeakyReLU) to 64×64×3 |
| Discriminator | Three strided `Conv2D` blocks (LeakyReLU + Dropout 0.3) → single logit |
| Training | Custom `tf.GradientTape` loop for 30 epochs, one-sided label smoothing (real = 0.9), Adam (G: 2e-4, D: 1e-4, β₁ = 0.5), per-epoch loss tracking, checkpoints every 5 epochs |
| Evaluation | Discriminator accuracy on 1,000 real and 1,000 generated images, per-channel color histograms, real vs. generated grids |
| Application | Seeded generation (`generate_cells`), latent-space interpolation between two noise vectors (`morph_cells`), and discriminator scoring of individual images |

## Results

**Training did not converge to a healthy equilibrium.** For the first ~15 epochs the discriminator loss drifts down toward the ln 2 balance point while the generator loss rises slowly. Around epoch 16 the discriminator takes over: its loss drops below 0.5 and the generator loss jumps past 4, ending above 5.

<img src="assets/loss_curves.png" width="480">

The final generator shows **mode collapse**: every noise vector maps to nearly the same blob. Real cells are round and lightly stained, sometimes with visible parasites.

| Real cells | Generated cells (epoch 30) |
|:---:|:---:|
| <img src="assets/real_cells.png" width="300"> | <img src="assets/generated_cells.png" width="300"> |

The discriminator confirms it: it labels **98% of real images real and 100% of generated images fake**, with wide score margins.

<img src="assets/discriminator_scores.png" width="760">

## What I'd try next

- Rebalance the two players: slow the discriminator further, or take more than one generator step per discriminator step
- Swap in a Wasserstein loss with gradient penalty (WGAN-GP) or spectral normalization, both standard fixes for mode collapse
- Add minibatch-discrimination features, or measure sample diversity (e.g., FID), so collapse shows up during training rather than after
- Restore an earlier checkpoint (around epoch 10–15) before the losses diverge

## Run it

The notebook was built for Google Colab with a GPU runtime.

```bash
pip install -r requirements.txt
jupyter notebook malaria_dcgan.ipynb
```

TensorFlow Datasets downloads the dataset on first run.

## Tech

Python · TensorFlow / Keras · TensorFlow Datasets · NumPy · Matplotlib · imageio
