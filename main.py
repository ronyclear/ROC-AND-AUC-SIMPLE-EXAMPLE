import numpy as np
import random
import matplotlib.pyplot as plt

"""
ROC曲线介绍：Receiver Operating Characteristic Curve，受试者工作特征曲线，是评估二分类器的一种实用工具，评价方法是通过计算AUC（线下面积），
AUC越大，效果越好。
计算思路：
step1：获得分类器预测置信度列表score_list和gt标签；
step2：score_list从大到小排序；
step3：分别从左到右取score_list的值作为置信度阈值，即置信度大于该阈值的为Positive,小于为Negative，计算该阈值下的TPR和FPR作为ROC的纵坐标和横坐标，将其储存在列表中，
       其中，
       TPR是真阳率，表示的是在所有正样本中，分类正确的正样本所占的比例，TPR=TP/(FN+TP)，该值越大越好;
       FPR是假阳率，表示的是在所有负样本中，本来是负样本被预测为正样本的目标数与所有负样本数的比值，FPR=FP/(TN+FP)，该至越小越好
step4：重复step2，3，直至完成score_list中所有值作为阈值下的ROC值计算；
step5: 根据ROC绘制折现图；
step6: 计算AUC值，AUC值越大越好
"""


def calc_roc(y_true, predict_scores):
    """
    计算0.9至0.1置信度阈值下的TPR和FPR并绘制ROC
    :param y_true: 真实标签，1为真，0为假
    :param predict_scores:阈值的置信度
    :return: roc list
    """
    # 遍历置信度
    roc_list = []
    predict_scores_sorted_index = np.flip(np.argsort(predict_scores))  # 先从小到大排序，再翻转
    for idx in predict_scores_sorted_index:
        # 计算FPR
        thr = predict_scores[idx]
        y_predict_positive_index = np.where(predict_scores >= thr)[0]
        tp_counter = 0
        tn_counter = 0
        fp_counter = 0
        fn_counter = 0

        for ind in range(predict_scores.shape[0]):
            gt_label = y_true[ind]
            if ind in y_predict_positive_index:
                # predict positive, label true
                if gt_label == 1:
                    tp_counter += 1
                else:
                    fp_counter += 1
            else:
                if gt_label == 1:
                    fn_counter += 1
                else:
                    tn_counter += 1
        fpr = fp_counter / (fp_counter + tn_counter)
        tpr = tp_counter / (tp_counter + fn_counter)
        # x     y
        roc_list.append([round(fpr, 3), round(tpr, 3)])
    return roc_list


def plot_roc(roc_list, auc):
    # fig = plt.figure(figsize=(12,8))

    roc_arr = np.array(roc_list)
    plt.title(f"ROC curve, AUC is {round(auc, 2)}")
    plt.plot(roc_arr[:, 0], roc_arr[:, 1])
    plt.axis("square")
    plt.xlabel("FPR")
    plt.ylabel("TPR")
    plt.savefig("./roc.png", dpi=300)
    plt.show()



def calc_auc(roc_list):
    # 采用梯形法计算面积
    roc_arr = np.array(roc_list)
    return np.trapz(roc_arr[:, 1], roc_arr[:, 0])


if __name__ == "__main__":
    y_true = np.array([1, 0, 1, 0, 1, 0, 0, 1, 0, 0, 1, 0, 1, 0, 0, 1, 1, 0, 0, 0])
    y_score = np.array([.91, .82, .78, .72, .87, .54, .53, .52, .51, .21, .4, .39, .78, .37, .36, .65, .84, .33, .3, .1])
    res = calc_roc(y_true, y_score)
    area = calc_auc(res)
    print(res)
    print(area)
    plot_roc(res, area)
