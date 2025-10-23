from sklearn.metrics import precision_score, recall_score, f1_score, matthews_corrcoef
import numpy as np
import torch
from torch.utils.data import DataLoader
import os
from datapreprocess import data_process
from datapreprocess import MyDataSet
from model import FusionDense
import re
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

def calculate_metrics(preds, labels):
    preds=preds.cpu().numpy()
    labels=labels.cpu().numpy()
    precision = precision_score(labels, preds)
    recall = recall_score(labels, preds)
    f1 = f1_score(labels, preds)
    mcc = matthews_corrcoef(labels, preds)
    return precision, recall, f1, mcc

cell_names = ['liver']
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
batch_size = 50  # 你可以根据需求调整 batch size

for cell_name in cell_names:
    print(cell_name)
    path = './preprocessed_dataset'
    window_size = 201

    test_file = os.path.join(path, cell_name + '_test.tsv')
    test_data, test_label = data_process(test_file, window_size)

    # 初始化一个空列表来存储每个模型的预测结果
    all_preds = []

    # 进行5次实验，每次加载不同的模型
    for i in range(5):  # 这里从1到5加载模型
        dict_path = './model/' + cell_name+ '_model_fold_' + str(i) + '.pth'
        model_test = FusionDense()
        load_state_dict(model_test, dict_path)
        model_test = model_test.to(device)
        test_dataset = MyDataSet(test_data, test_label, mutation=False)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
        # 获取模型的预测结果
        model_test.eval()
        preds = []
        with torch.no_grad():
            for inputs, _ in test_loader:
                outputs,_ = model_test(inputs,device)
                _, predicted = torch.max(outputs, 1)
                preds.append(predicted.cpu().numpy())

        # 将每个模型的预测结果添加到all_preds中
        all_preds.append(np.concatenate(preds))

    # 进行硬投票：对每个样本在5个模型中的预测结果进行投票
    all_preds = np.array(all_preds)  # 形状为 (5, num_samples)
    final_preds = np.apply_along_axis(lambda x: np.bincount(x).argmax(), axis=0, arr=all_preds)
    final_preds = torch.tensor(final_preds, dtype=torch.long)
    # 计算评估指标
    acc = (final_preds == test_label).float().mean()
    pre, recall, f1, mcc = calculate_metrics(final_preds, test_label)  # 假设你已经定义了这个函数来计算指标

    print("Hard Voting Test results:")
    print(f"Accuracy: {acc:.4f}")
    print(f"Precision: {pre:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1: {f1:.4f}")
    print(f"MCC: {mcc:.4f}")
