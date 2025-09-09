
## ROC AND AUC SIMPLE EXAMPLE  

---

### ROC曲线介绍  
Receiver Operating Characteristic Curve，受试者工作特征曲线，是评估二分类器的一种实用工具，评价方法是通过计算AUC（线下面积），
AUC越大，效果越好。  
### 计算思路   
step1：获得分类器预测置信度列表score_list和gt标签；  
step2：score_list从大到小排序；  
step3：分别从左到右取score_list的值作为置信度阈值，即置信度大于该阈值的为Positive,小于为Negative，计算该阈值下的TPR和FPR作为ROC的纵坐标和横坐标，将其储存在列表中，
       其中，
       TPR是真阳率，表示的是在所有正样本中，分类正确的正样本所占的比例，TPR=TP/(FN+TP)，该值越大越好;
       FPR是假阳率，表示的是在所有负样本中，本来是负样本被预测为正样本的目标数与所有负样本数的比值，FPR=FP/(TN+FP)，该值越小越好。  
step4：重复step2,3，直至完成score_list中所有值作为阈值下的ROC值计算。   
step5: 根据ROC绘制折现图。  
step6: 计算AUC值，AUC值越大越好。  
### 可视化  
<img src="./roc.png" alt="roc curve" width=300>  

### Inference  
- https://zhuanlan.zhihu.com/p/349516115