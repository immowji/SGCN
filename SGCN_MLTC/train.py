import time
import os
import csv
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from utils import evaluate_metrics

train_losses, val_losses = [], []
train_f1s, val_f1s, test_f1s = [], [], []

def adjust_learning_rate(optimizer, epoch, args):
    """Reduce LR by 0.1 at epoch 1500"""
    if epoch == 1500:
        for param_group in optimizer.param_groups:
            param_group['lr'] *= 0.1

def train_model(args, model, optimizer, criterion, features, adj, labels, label_truth, idx_train, idx_val, idx_test, show_result=True):
    file_name = f"{args.activate_type}_lambda1_{args.lambda1}_lambda2_{args.lambda2}_resrate_{args.resrate}_lr_{args.learning_rate}_norm_edge_{args.norm_edge}"
    save_path = f"model/best_model_{file_name}.pth"
    best_val_f1 = 0

    # output directory
    out_dir = f"output_{args.dataset_type}/{args.output_dir}"
    os.makedirs(out_dir, exist_ok=True)

    # per-epoch CSV
    per_epoch_csv = os.path.join(out_dir, f"{file_name}_per_epoch.csv")
    header = [
        "epoch", "train_loss", "val_loss",
        "train_acc", "train_micro_f1", "train_macro_f1", "train_sensitivity", "train_specificity", "train_mcc", "train_auc",
        "val_acc", "val_micro_f1", "val_macro_f1", "val_sensitivity", "val_specificity", "val_mcc", "val_auc",
        "test_acc", "test_micro_f1", "test_macro_f1", "test_sensitivity", "test_specificity", "test_mcc", "test_auc",
        "epoch_time"
    ]
    with open(per_epoch_csv, 'w', newline='', encoding='utf-8') as f:
        csv.writer(f).writerow(header)

    for epoch in range(args.epochs):
        t = time.time()
        model.train()
        optimizer.zero_grad()

        _, output = model(features, adj)
        lambdas = args.lambda1

        # compute train loss with masking
        train_output, train_label = output[idx_train], labels[idx_train]
        mask = train_label > 0.5
        loss_train = criterion(train_output * mask, train_label * mask) + \
                     lambdas * criterion(train_output * (~mask), train_label * (~mask))
        # total loss with label_truth
        loss = loss_train + args.lambda2 * criterion(output[-label_truth.shape[0]:], label_truth.float())
        loss.backward()
        optimizer.step()

        # validation loss
        model.eval()
        with torch.no_grad():
            _, output_eval = model(features, adj)
        mask_val = labels[idx_val] > 0.5
        loss_val = criterion(output_eval[idx_val] * mask_val, labels[idx_val] * mask_val) + \
                   lambdas * criterion(output_eval[idx_val] * (~mask_val), labels[idx_val] * (~mask_val))

        # evaluate metrics
        out_epoch = output_eval.detach().cpu()
        labels_cpu = labels.detach().cpu()
        train_metrics = evaluate_metrics(out_epoch[idx_train], labels_cpu[idx_train])
        val_metrics = evaluate_metrics(out_epoch[idx_val], labels_cpu[idx_val])
        test_metrics = evaluate_metrics(out_epoch[idx_test], labels_cpu[idx_test])

        # save best model
        if val_metrics['micro_f1'] > best_val_f1:
            best_val_f1 = val_metrics['micro_f1']
            torch.save(model, save_path)

        # append losses & metrics for plotting
        train_losses.append(loss_train.item())
        val_losses.append(loss_val.item())
        train_f1s.append(train_metrics['micro_f1'])
        val_f1s.append(val_metrics['micro_f1'])
        test_f1s.append(test_metrics['micro_f1'])

        # write per-epoch CSV
        row = [
            epoch + 1,
            loss_train.item(), loss_val.item(),
            train_metrics['accuracy'], train_metrics['micro_f1'], train_metrics['macro_f1'], train_metrics['sensitivity'], train_metrics['specificity'], train_metrics['mcc'], train_metrics['auc'],
            val_metrics['accuracy'], val_metrics['micro_f1'], val_metrics['macro_f1'], val_metrics['sensitivity'], val_metrics['specificity'], val_metrics['mcc'], val_metrics['auc'],
            test_metrics['accuracy'], test_metrics['micro_f1'], test_metrics['macro_f1'], test_metrics['sensitivity'], test_metrics['specificity'], test_metrics['mcc'], test_metrics['auc'],
            time.time() - t
        ]
        with open(per_epoch_csv, 'a', newline='', encoding='utf-8') as f:
            csv.writer(f).writerow(row)

        # print progress
        print(f"Epoch {epoch+1:03d}/{args.epochs} | "
              f"Train Loss: {loss_train.item():.4f} | Val Loss: {loss_val.item():.4f} | "
              f"Train F1: {train_metrics['micro_f1']:.4f} | Val F1: {val_metrics['micro_f1']:.4f} | "
              f"Test F1: {test_metrics['micro_f1']:.4f} | Time: {time.time()-t:.2f}s")

        if show_result:
            with open(os.path.join(out_dir, file_name), 'a', encoding='utf-8') as f:
                print(f"Epoch: {epoch+1:04d} | loss_train: {loss_train.item():.4f} | f1_train: {train_metrics['micro_f1']:.4f} | "
                      f"loss_val: {loss_val.item():.4f} | f1_val: {val_metrics['micro_f1']:.4f} | "
                      f"f1_test: {test_metrics['micro_f1']:.4f} | time: {time.time()-t:.4f}s", file=f)

        # Early stopping
        if epoch > 1200 and np.min(val_losses[-args.early_stopping:]) > np.min(val_losses[:-args.early_stopping]):
            if show_result:
                print("Early Stopping...")
            break

    # ---------- Plots ----------
    epochs_range = range(1, len(train_losses) + 1)

    # Accuracy plot
    df_csv = pd.read_csv(per_epoch_csv)
    plt.figure(figsize=(10, 6))
    plt.plot(epochs_range, df_csv['train_acc'], label='Train Acc')
    plt.plot(epochs_range, df_csv['val_acc'], label='Val Acc')
    plt.plot(epochs_range, df_csv['test_acc'], label='Test Acc')
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Accuracy per Epoch")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"{file_name}_accuracy_epoch.png"), dpi=300)
    plt.close()

    # Loss plot
    plt.figure(figsize=(10, 6))
    plt.plot(epochs_range, train_losses, label='Train Loss')
    plt.plot(epochs_range, val_losses, label='Val Loss')
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Loss per Epoch")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"{file_name}_loss_epoch.png"), dpi=300)
    plt.close()

    # F1 plot
    plt.figure(figsize=(10, 6))
    plt.plot(epochs_range, train_f1s, label='Train Micro-F1')
    plt.plot(epochs_range, val_f1s, label='Val Micro-F1')
    plt.plot(epochs_range, test_f1s, label='Test Micro-F1')
    plt.xlabel("Epoch")
    plt.ylabel("Micro F1")
    plt.title("Micro F1 per Epoch")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"{file_name}_microf1_epoch.png"), dpi=300)
    plt.close()

    # ---------- Final metrics summary ----------
    last_row = df_csv.iloc[-1]
    final_csv = os.path.join(out_dir, f"{file_name}_final.csv")
    final_header = [
        "train_acc", "val_acc", "test_acc",
        "train_micro_f1", "val_micro_f1", "test_micro_f1",
        "train_macro_f1", "val_macro_f1", "test_macro_f1",
        "train_sensitivity", "val_sensitivity", "test_sensitivity",
        "train_specificity", "val_specificity", "test_specificity",
        "train_mcc", "val_mcc", "test_mcc",
        "train_auc", "val_auc", "test_auc"
    ]
    final_row = [
        last_row['train_acc'], last_row['val_acc'], last_row['test_acc'],
        last_row['train_micro_f1'], last_row['val_micro_f1'], last_row['test_micro_f1'],
        last_row['train_macro_f1'], last_row['val_macro_f1'], last_row['test_macro_f1'],
        last_row['train_sensitivity'], last_row['val_sensitivity'], last_row['test_sensitivity'],
        last_row['train_specificity'], last_row['val_specificity'], last_row['test_specificity'],
        last_row['train_mcc'], last_row['val_mcc'], last_row['test_mcc'],
        last_row['train_auc'], last_row['val_auc'], last_row['test_auc']
    ]
    write_header = not os.path.exists(final_csv)
    with open(final_csv, 'a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(final_header)
        writer.writerow(final_row)
