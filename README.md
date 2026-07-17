<div align="center">
<h1>Generalization and Memorization in Rectified
Flow <br> (ECCV 2026)</h1>

<a href="https://arxiv.org/abs/2603.13421"><img src="https://img.shields.io/badge/arXiv-2503.11651-b31b1b" alt="arXiv"></a>

**[VINE Lab, Vanderbilt University](https://vine-lab.notion.site/)**

[Mingxing (Ethan) Rao](https://mx-ethan-rao.github.io/), [Daniel Moyer](https://dcmoyer.github.io/)
</div>

<!-- <p align="center">
<img src=figures/MainFig.png />
</p> -->

**Abstract:**Generative models based on the Flow Matching objective, particularly Rectified Flow, have emerged as a dominant paradigm for efficient, high-fidelity image synthesis. However, while existing research heavily prioritizes generation quality and architectural scaling, the underlying dynamics of how RF models memorize training data remain largely underexplored. In this paper, we systematically investigate the memorization behaviors of RF through the test statistics of Membership Inference Attacks (MIA). We progressively formulate three test statistics, culminating in a complexity-calibrated metric that successfully decouples intrinsic image spatial complexity from genuine memorization signals. This calibration yields a significant performance surge -- boosting attack AUC by up to 15% and the privacy-critical TPR@1%FPR metric by up to 45% -- establishing the first non-trivial MIA specifically tailored for RF. Leveraging these refined metrics, we uncover a distinct temporal pattern: under standard uniform temporal training, a model's susceptibility to MIA strictly peaks at the integration midpoint, a phenomenon we justify via the network's forced deviation from linear approximations. Finally, we demonstrate that substituting uniform timestep sampling with a Symmetric Exponential (U-shaped) distribution effectively minimizes exposure to vulnerable intermediate timesteps. Extensive evaluations across three datasets confirm that this temporal regularization suppresses memorization while preserving generative fidelity.



  
## Requirements
The codebase is forked from [rectified-flow-pytorch](https://github.com/lucidrains/rectified-flow-pytorch).
Please refer to the environment setting for this [codebase](https://github.com/lucidrains/rectified-flow-pytorch).

## Experiments
Please download all dataset splits and checkpoints [here](https://drive.google.com/drive/folders/1_rVyG7DWAOnx1XPKIBKZ5A__J1iov4iI?usp=sharing).

#### Train a Rectified Flow Model (CIFAR-10, SVHN, ImageNet1k. MSCOCO)
```
train_rf_cifar10.py
train_rf_svhn.py
train_rf_mscoco.py
train_rf_imnt64.py

```
#### Attack a Rectified Flow Model with different compression algorithm
```
attack_cifar10.py
attack_svhn.py
attack_imnet.py
attack_latent_mscoco.py
```

#### Track FID and attack AUC for the checkpoints
```
cal_statistics_cifar10.py
cal_statistics_svhn.py
cal_statistics_imnet.py
cal_train_val_loss.py
```


## Remarks
### With all checkpoints and data splits([here](https://drive.google.com/drive/folders/1_rVyG7DWAOnx1XPKIBKZ5A__J1iov4iI?usp=sharing)), you should be able to reproduce all the results reported in the paper. 

### Please email Mingxing ([mingxing.rao@vanderbilt.edu](mailto:mingxing.rao@vanderbilt.edu)) if you have additional questions for reproduction.




## BibTeX

```
@article{rao2026generalization,
  title={Generalization and memorization in rectified flow},
  author={Rao, Mingxing and Moyer, Daniel},
  journal={arXiv preprint arXiv:2603.13421},
  year={2026}
}
```