#!/usr/bin/env python3
"""
train_cnn.py - Baseline training script for VGG11 on Fitzpatrick17k (or ISIC2019)
Usage example:
  export CUDA_VISIBLE_DEVICES=0
  nohup python train_cnn.py --training_title vgg11_baseline_fitz --epochs 201 \
    --lr 0.01 --batch_size 256 --dataset fitzpatrick17k --model vgg11 --class_num 114 --gpu 0 \
    > baseline_train.log 2>&1 &
"""

import os
import time
import argparse
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter
import torchvision

# project utilities (must exist in repo)
import aux_funcs as af
from data import dataset_handler
from fairness_metric import compute_fairness_metrics  # adapt import if your function name differs

# baseline reference numbers (used for FATE calc)
ACC_B = 0.5513
FC_B = 0.1636


def compute_fate(acc_m, acc_b, fc_m, fc_b, lamb=1.0):
    # If inputs are in 0..100, normalize to 0..1
    def norm(v):
        return v / 100.0 if v > 1.0 else v
    acc_m = norm(acc_m); acc_b = norm(acc_b); fc_m = norm(fc_m); fc_b = norm(fc_b)
    fate = ((acc_m - acc_b) / (acc_b + 1e-12)) - (lamb * (fc_m - fc_b) / (fc_b + 1e-12))
    return fate


def cnn_test(model, loader, device='cpu', writer=None, epoch=0):
    """Evaluate model on loader and compute fairness metrics + FATE."""
    model.eval()
    label_list = []
    y_pred_list = []
    gender_list = []

    with torch.no_grad():
        for batch in tqdm(loader, desc="Testing", leave=False):
            images = batch[0].to(device)
            labels = batch[1].to(device)
            genders = batch[2].to(device)

            outputs = model(images)
            _, preds = torch.max(outputs, 1)

            label_list.append(labels.detach().cpu().numpy())
            y_pred_list.append(preds.detach().cpu().numpy())
            gender_list.append(genders.detach().cpu().numpy())

    if len(label_list) == 0:
        raise RuntimeError("Empty test loader or no batches processed.")

    label_arr = np.concatenate(label_list)
    pred_arr = np.concatenate(y_pred_list)
    gender_arr = np.concatenate(gender_list)

    # compute fairness metrics using your repo function (expects arrays)
    # should return (group0_f1, group1_f1, metrics_dict)
    group0_f1, group1_f1, fairness_metrics = compute_fairness_metrics(label_arr, pred_arr, gender_arr)

    EOdd_abs = fairness_metrics.get("fairness/EOdds_abs", 0.0)
    avg_f1 = fairness_metrics.get("avg/F1", 0.0)

    fate = compute_fate(avg_f1, ACC_B, EOdd_abs, FC_B, lamb=1.0)

    # print summary
    print(f"\n[TEST] epoch={epoch} avg/F1={avg_f1:.4f} EOdds_abs={EOdd_abs:.4f} FATE={fate:.4f}")
    for k, v in fairness_metrics.items():
        print(f"  {k}: {v:.4f}")

    if writer is not None:
        writer.add_scalar("test/avg_F1", avg_f1, epoch)
        writer.add_scalar("test/EOdds_abs", EOdd_abs, epoch)
        writer.add_scalar("test/FATE", fate, epoch)
        # also log per-group F1 if provided
        writer.add_scalar("test/group0_f1", group0_f1, epoch)
        writer.add_scalar("test/group1_f1", group1_f1, epoch)

    return avg_f1, EOdd_abs, fate


def cnn_train(model, dataset, epochs, optimizer, scheduler, device='cuda',
              tensor_board_path='', models_path='', args=None):
    """Train model (baseline)."""
    writer = SummaryWriter(tensor_board_path)
    train_loader = dataset.train_loader
    test_loader = dataset.test_loader

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_losses = []
        start_time = time.time()

        current_lr = af.get_lr(optimizer)
        print(f"Epoch [{epoch}/{epochs}]  lr={current_lr:.6f}")

        for x, y, sensitive_group, idx in tqdm(train_loader, desc="Training", leave=False):
            images = x.to(device)
            labels = y.to(device)

            outputs = model(images)
            # use repo's loss criterion if available; otherwise CrossEntropy
            try:
                criterion = af.get_loss_criterion('')
                loss = criterion(outputs, labels)
            except Exception:
                loss = nn.CrossEntropyLoss()(outputs, labels)

            optimizer.zero_grad()
            loss.mean().backward()
            optimizer.step()

            epoch_losses.append(float(loss.mean().item()))

        scheduler.step()
        elapsed = time.time() - start_time
        mean_loss = np.mean(epoch_losses) if len(epoch_losses) > 0 else 0.0

        print(f"Epoch {epoch} done. CE Loss: {mean_loss:.6f}. Time: {int(elapsed)}s")

        # logging
        writer.add_scalar("train/CE_Loss", mean_loss, epoch)
        writer.add_scalar("train/LR", current_lr, epoch)

        # run test at end of epoch
        avg_f1, eodd, fate = cnn_test(model, test_loader, device=device, writer=writer, epoch=epoch)

        # save model periodically
        if epoch % 10 == 0 or epoch == epochs:
            save_dir = os.path.join(models_path)
            os.makedirs(save_dir, exist_ok=True)
            # Save both whole model (for your SNNL loader convenience) and state_dict
            model_path = os.path.join(save_dir, f"{epoch}.pth")
            state_dict_path = os.path.join(save_dir, f"{epoch}_state_dict.pth")

            try:
                torch.save(model, model_path)
            except Exception as e:
                print(f"Warning: failed to save full model: {e}")

            torch.save(model.state_dict(), state_dict_path)
            print(f"Saved checkpoints to {save_dir} (full model: {model_path}, state_dict: {state_dict_path})")

    writer.close()


def main():
    parser = argparse.ArgumentParser(description="Train baseline CNN (VGG11) for Fitzpatrick/ISIC")
    parser.add_argument('--training_title', type=str, default='vgg11_baseline_fitz')
    parser.add_argument('--epochs', type=int, default=201)
    parser.add_argument('--lr', type=float, default=0.01)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--dataset', type=str, default='fitzpatrick17k')
    parser.add_argument('--model', type=str, default='vgg11')
    parser.add_argument('--class_num', type=int, default=114)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--weight_decay', type=float, default=1e-5)
    parser.add_argument('--momentum', type=float, default=0.9)
    parser.add_argument('--nesterov', type=bool, default=True)
    args = parser.parse_args()

    # select gpu
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    device = af.get_pytorch_device()

    # setup seed and paths
    random_seed = af.get_random_seed()
    af.set_random_seeds()
    print(f"Random Seed: {random_seed}")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    models_path = f'networks/{random_seed}/{args.training_title}'
    tensorboard_path = f'runs/{args.training_title}_{random_seed}_{timestamp}'
    os.makedirs(models_path, exist_ok=True)
    os.makedirs(tensorboard_path, exist_ok=True)
    af.create_path(models_path)
    af.create_path(tensorboard_path)
    af.set_logger(f'outputs/{args.training_title}_{random_seed}')

    print("Arguments:", " ".join([f"--{k} {v}" for k, v in vars(args).items()]))

    # Build baseline model
    if args.model.lower() == "vgg11":
        model = torchvision.models.vgg11(pretrained=True)
        # adapt final classifier
        # Note: vgg11.classifier[6] exists only in torchvision's VGG; ensure index
        if isinstance(model.classifier, nn.Sequential) and len(model.classifier) >= 7:
            model.classifier[6] = nn.Linear(model.classifier[6].in_features, args.class_num)
        else:
            # fallback: replace classifier with a small MLP
            model.classifier = nn.Sequential(
                nn.Linear(512 * 7 * 7, 4096),
                nn.ReLU(inplace=True),
                nn.Dropout(),
                nn.Linear(4096, 4096),
                nn.ReLU(inplace=True),
                nn.Dropout(),
                nn.Linear(4096, args.class_num)
            )
    else:
        raise ValueError(f"Model {args.model} not supported in this baseline trainer.")

    model = model.to(device)
    print(model)

    # optimizer + scheduler
    optimizer = optim.SGD(filter(lambda p: p.requires_grad, model.parameters()),
                          lr=args.lr, weight_decay=args.weight_decay,
                          momentum=args.momentum, nesterov=args.nesterov)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=60, gamma=0.1)

    # dataset handler (expects data.py in repo)
    ds_handler = dataset_handler(args)
    dataset = ds_handler.get_dataset(is_one_batch=False)

    # run training
    cnn_train(model, dataset, args.epochs, optimizer, scheduler,
              device=device, tensor_board_path=tensorboard_path, models_path=models_path, args=args)

    # final evaluation
    print("Training finished. Running final test...")
    cnn_test(model, dataset.test_loader, device=device, writer=None, epoch=args.epochs)

    print("All done. Checkpoint dir:", models_path)


if __name__ == '__main__':
    main()
