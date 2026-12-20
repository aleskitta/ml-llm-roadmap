import numpy as np
from sklearn.metrics import recall_score, precision_score, roc_auc_score, f1_score

y_true = np.random.choice([0, 1], size=50, p=[0.7, 0.3])
y_proba =  np.random.uniform(0, 1, size=50)
threshold=0.5
y_pred = (y_proba >= threshold)

def manual_metrics(y_true, y_proba, threshold=0.5):
    y_pred = y_proba >= threshold 
    y_true_bool = (y_true == 1)
    TP = np.sum(y_true_bool & y_pred)
    TN = np.sum(~y_true_bool & ~y_pred)
    FP = np.sum(~y_true_bool & y_pred)
    FN = np.sum(y_true_bool & ~y_pred)
    precision = TP / (TP + FP) if TP + FP else 0
    recall = TP / (TP + FN) if TP + FN else 0
    F1_score = 2 * precision * recall / (precision + recall) if precision + recall else 0
    return {'precision': precision, 'recall': recall, 'F1_score': F1_score}

print('manual metrics:', manual_metrics(y_true, y_proba))
print('lib metrics:', 'precision:', precision_score(y_true, y_pred), 
      'recall:', recall_score(y_true, y_pred), 'F1:', f1_score(y_true, y_pred))

def manual_roc_auc(y_true, y_proba):
    if np.sum(y_true) == 0 or np.sum(y_true == 0) == 0: raise ValueError('Absolute class disbalance')
    res = 0
    y_proba_sorted_true = sorted(zip(y_proba, y_true), reverse=True)
    tp = 0
    cur_proba = -1
    tp_batch = 0
    fp_batch = 0
    for proba, y in y_proba_sorted_true:
        if cur_proba != proba:
            res += fp_batch * (tp + tp_batch / 2)
            tp += tp_batch
            tp_batch = 0
            fp_batch = 0
            cur_proba = proba 
        if y == 1:
            tp_batch += 1
        if y == 0:
            fp_batch += 1  
    res += fp_batch * (tp + tp_batch / 2)  
    res = res / np.sum(y_true) / np.sum(y_true == 0)
    return res

print('\nmanual roc auc score:', manual_roc_auc(y_true, y_proba))
print('lib roc auc score:', roc_auc_score(y_true, y_proba))
        
        