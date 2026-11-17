# Draft figure captions (Journal of Medical Imaging: captions go in the manuscript, not in the image files)

**Fig. 1** Study workflow. All conditional generators share the DCGAN backbone of the previous study and differ only
in class conditioning and loss terms (W, Wasserstein loss with gradient penalty; SSIM, structural similarity loss;
Perc, perceptual loss). Synthetic images were evaluated against held-out validation images and by four
training-utility and fingerprint checks with thresholds fixed before the results were inspected.

**Fig. 2** Randomly selected real and synthetic chest radiographs (256 x 256 px) for each class. Rows: real
training images and each generator (DCGAN, cGAN, cGAN+W, cGAN+W+SSIM, cGAN+W+Perc, cGAN-opt). DCGAN was trained on TB images only (n/a for the other classes).

**Fig. 3** Image quality per class. (a, d, g) Kernel inception distance (KID) against held-out validation images;
dots are point estimates and horizontal lines 95% bootstrap confidence intervals (common axis across classes) (B = 1000, resampling both
synthetic and real images). (b, e, h) Precision and (c, f, i) recall (k = 5 nearest neighbors in Inception
feature space); dashed lines mark the value obtained when real validation images are scored as if they were
synthetic (reference; sample sizes differ). cGAN-opt (W + SSIM + Perc) is highlighted.

**Fig. 4** Training utility of synthetic images, evaluated on the real test set with resnet50 (3 seeds).
Open squares: real TB training images replaced by the same number of synthetic TB images, real images kept for
the other classes (check b). Filled circles: all classes replaced by synthetic images (check cas). Small markers
are individual seeds (squares above, circles below each row); large markers are seed means; the vertical line is
the real-data baseline (same architecture and seeds trained on real images only).

**Fig. S1** Real-versus-synthetic separability (check c): best five-fold cross-validated accuracy of simple
classifiers (intensity statistics, 16 x 16 and 32 x 32 thumbnails, image border) distinguishing real from
synthetic images of the same class. Open squares: real images from the 320-px cache (raw); filled circles: real
images re-rendered to 256-px PNG with the generator's own preprocessing (matched). Dotted line: chance (0.5);
dashed line: pre-specified threshold for a strong fingerprint (0.9).
