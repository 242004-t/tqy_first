import torch.utils.data as Data
import pandas as pd
import os
import torch
from torch.utils.data import DataLoader, Dataset,Subset
import itertools
import numpy as np
import torch
import torch.optim as optim
from sklearn.model_selection import KFold
from sklearn import metrics
import numpy as np
import os
import torch.nn as nn
import re
import random
from datapreprocess import MyDataSet
from datapreprocess import data_process
from model import FusionDense
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc


# base_to_int = {'A': 0, 'T': 1, 'C': 2, 'G': 3}
def load_state_dict(model, dict_path, strict=False):
    pattern = re.compile(
        r'^(.*denselayer\d+\.(?:norm|relu|conv))\.((?:[12])\.(?:weight|bias|running_mean|running_var))$')

    state_dict = torch.load(dict_path, map_location=torch.device('cpu'), weights_only=True)
    for key in list(state_dict.keys()):
        res = pattern.match(key)
        if res:
            new_key = res.group(1) + res.group(2)
            state_dict[new_key] = state_dict[key]
            del state_dict[key]
    model_dict = model.state_dict()
    state_dict_alter = {k: v for k, v in state_dict.items() if k in model_dict}
    model_dict.update(state_dict_alter)
    model.load_state_dict(model_dict, strict=strict)


# 用于计算验证集的损失函数
def validate(model, device, val_loader, criterion):
    model.eval()  # 设置模型为评估模式
    running_loss = 0.0
    with torch.no_grad():
        for seqs, labels in val_loader:
            labels = labels.to(device)
            outputs, _ = model(seqs, device)
            loss = criterion(outputs, labels)
            running_loss += loss.item()

    avg_val_loss = running_loss / len(val_loader)
    return avg_val_loss


# 验证集的精度、精确率、召回率、F1和MCC计算
def validate_metrics(model, device, val_loader):
    model.eval()
    y_pred = []
    y_true = []
    correct = 0
    total_num = len(val_loader.dataset)
    with torch.no_grad():
        for data, target in val_loader:
            target = target.to(device)
            output, _ = model(data, device)

            _, pred = torch.max(output.data, 1)
            y_pred.extend(pred.view(-1).detach().cpu().numpy())
            y_true.extend(target.view(-1).detach().cpu().numpy())
            correct += torch.sum(pred == target)

    acc = (correct / total_num).item()
    pre = metrics.precision_score(y_true, y_pred, zero_division=0)
    recall = metrics.recall_score(y_true, y_pred)
    f1 = metrics.f1_score(y_true, y_pred)
    mcc = metrics.matthews_corrcoef(y_true, y_pred)
    return acc, pre, recall, f1, mcc


def random_search_hyperparameters():
    # 设置一个超参数网格
    lr_choices = [0.0002, 0.0003, 0.0001]  # 学习率选择
    batch_size_choices = [8, 16, 32]  # 批次大小选择
    weight_decay_choices = [0.01, 0.001, 0.0001]
    # 随机从每个超参数选择中挑选
    lr = random.choice(lr_choices)
    batch_size = random.choice(batch_size_choices)
    weight_decay = random.choice(weight_decay_choices)

    return lr, batch_size, weight_decay


# 用于进行5次交叉验证的训练函数
def cross_validate(model, device, dataset, test_dataset, epochs, patiences, cell_name):
    acc_list = []
    precision_list = []
    recall_list = []
    f1_list = []
    mcc_list = []
    all_models = []
    all_labels = np.array([dataset[i][1].numpy() if isinstance(dataset[i][1], torch.Tensor) else dataset[i][1] for i in
                           range(len(dataset))])

    kfold = KFold(n_splits=5, shuffle=True, random_state=42)
    positive_idx = np.where(all_labels == 1)[0]
    negative_idx = np.where(all_labels == 0)[0]

    positive_splits = []
    for train_idx, val_idx in kfold.split(positive_idx):
        positive_splits.append((positive_idx[train_idx], positive_idx[val_idx]))

    negative_splits = []
    for train_idx, val_idx in kfold.split(negative_idx):
        negative_splits.append((negative_idx[train_idx], negative_idx[val_idx]))

    plt.figure(figsize=(10, 8))  # Create a figure to hold all ROC curves

    all_fpr = []
    all_tpr = []
    path = './model'
    for fold in range(5):
        print(f"Fold {fold}")
        pos_train_idx, pos_val_idx = positive_splits[fold]
        neg_train_idx, neg_val_idx = negative_splits[fold]
        train_indices = np.concatenate([pos_train_idx, neg_train_idx])
        val_indices = np.concatenate([pos_val_idx, neg_val_idx])
        np.random.shuffle(train_indices)
        np.random.shuffle(val_indices)

        train_subset = Subset(dataset, train_indices)
        val_subset = Subset(dataset, val_indices)

        lr, batch_size, weight_decay = random_search_hyperparameters()
        print(f"Fold {fold}, Selected learning rate: {lr}, Selected batch size: {batch_size}, Selected weight_decay: {weight_decay}")

        train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_subset, batch_size=batch_size, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=True)

        model_copy = model.__class__()
        model_copy.to(device)

        criterion = nn.CrossEntropyLoss()
        optimizer = optim.AdamW(model_copy.parameters(), lr=lr, weight_decay=weight_decay)

        best_val_accuracy = 0.0
        epochs_no_improve = 0
        save_file = os.path.join(path, cell_name + f'_model_fold_{fold}.pth')

        for epoch in range(epochs):
            model_copy.train()
            running_loss = 0.0
            for batch_idx, (seqs, labels) in enumerate(train_loader):
                labels = labels.to(device)
                optimizer.zero_grad()
                outputs, _ = model_copy(seqs, device)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                running_loss += loss.item()

            avg_train_loss = running_loss / len(train_loader)
            print(f"Epoch [{epoch + 1}/{epochs}], Train Loss: {avg_train_loss:.4f}")

            val_accuracy = validate_metrics(model_copy, device, val_loader)[0]
            print(f"Epoch [{epoch + 1}/{epochs}], val Accuracy: {val_accuracy:.4f}")

            if val_accuracy > best_val_accuracy:
                best_val_accuracy = val_accuracy
                epochs_no_improve = 0
                torch.save(model_copy.state_dict(), save_file)
            else:
                epochs_no_improve += 1
            if epochs_no_improve >= patiences:
                print(f"Early stopping after {epoch + 1} epochs without improvement.")
                break

        load_state_dict(model_copy, save_file)

        acc, precision, recall, f1, mcc = validate_metrics(model_copy, device, val_loader)
        acc_list.append(acc)
        precision_list.append(precision)
        recall_list.append(recall)
        f1_list.append(f1)
        mcc_list.append(mcc)
        all_models.append(model_copy)

        # Collect predictions for ROC curve calculation
        model_copy.eval()
        predictions = []
        true_labels = []
        for seqs, labels in val_loader:
            labels = labels.to(device)
            outputs, _ = model_copy(seqs, device)
            predictions.extend(outputs[:, 1].cpu().detach().numpy())
            true_labels.extend(labels.cpu().detach().numpy())

        fpr, tpr, thresholds = roc_curve(true_labels, predictions)
        all_fpr.append(fpr)
        all_tpr.append(tpr)

        roc_auc = auc(fpr, tpr)
        # Plot ROC curve for this fold and add to the same figure
        plt.plot(fpr, tpr, lw=1.5, alpha=0.5, label=f'Fold {fold} (AUC = {roc_auc:.2f})')

    # Calculate mean and standard deviation for ROC curve
    mean_fpr = np.linspace(0, 1, 100)
    mean_tpr = np.mean([np.interp(mean_fpr, fpr, tpr) for fpr, tpr in zip(all_fpr, all_tpr)], axis=0)
    std_tpr = np.std([np.interp(mean_fpr, fpr, tpr) for fpr, tpr in zip(all_fpr, all_tpr)], axis=0)
    # Calculate AUC for the mean ROC curve
    mean_auc = auc(mean_fpr, mean_tpr)
    std_auc = np.std([auc(fpr, tpr) for fpr, tpr in zip(all_fpr, all_tpr)])
    # Format the label with the AUC value and error
    mean_auc_str = f"{mean_auc:.2f} ± {std_auc:.2f}"
    # Plot mean ROC curve with error shading
    plt.plot(mean_fpr, mean_tpr, color='b', lw=2, label=f'Mean ROC curve (AUC = {mean_auc_str})')
    plt.fill_between(mean_fpr, mean_tpr - std_tpr, mean_tpr + std_tpr, color='gray', alpha=0.2,
                     label='Standard Deviation')

    # Plot ROC curve for all folds on the same plot
    plt.plot([0, 1], [0, 1], color='red', lw=2, linestyle='--')  # Add diagonal line
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'ROC Curve for {cell_name}')
    plt.legend(loc="lower right")

    # Save the ROC curve image
    plt.savefig(os.path.join(path, f'roc_curve_{cell_name}.png'))
    plt.close()

    # Print final cross-validation results
    print(cell_name)
    print("Cross-validation results:")
    print(f"Mean Accuracy: {np.mean(acc_list):.4f}")
    print(f"Mean Precision: {np.mean(precision_list):.4f}")
    print(f"Mean Recall: {np.mean(recall_list):.4f}")
    print(f"Mean F1 Score: {np.mean(f1_list):.4f}")
    print(f"Mean MCC: {np.mean(mcc_list):.4f}")


cell_names = ['liver']
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)
for cell_name in cell_names:
    print(cell_name)
    path = './preprocessed_dataset'
    window_size = 201
    train_file = os.path.join(path, cell_name + '_train.tsv')
    train_data, train_label = data_process(train_file, window_size)
    train_dataset = MyDataSet(train_data, train_label, mutation=False)
    test_file = os.path.join(path, cell_name + '_test.tsv')
    test_data, test_label = data_process(test_file, window_size)
    test_dataset = MyDataSet(test_data, test_label, mutation=False)
    model = FusionDense()
    model = model.to(device)
    cross_validate(model, device, train_dataset, test_dataset, epochs=15, patiences=10, cell_name=cell_name)

