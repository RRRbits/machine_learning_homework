from sklearn.datasets import fetch_olivetti_faces
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import ssl
import numpy as np
ssl._create_default_https_context = ssl._create_unverified_context


# 加载Olivetti数据集
def load_olivetti_faces():
    olivetti = fetch_olivetti_faces(shuffle=True, random_state=42)
    X_olivetti, y_olivetti = olivetti.data, olivetti.target
    return X_olivetti, y_olivetti
X_olivetti, y_olivetti = load_olivetti_faces()

# 数据预处理：标准化
scaler = StandardScaler()
X_olivetti = scaler.fit_transform(X_olivetti)


# 定义一个函数来训练和评估数据集
def train_and_evaluate(X, y, dataset_name="Dataset"):
    # 数据集拆分：训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

    # 使用主成分分析（PCA）进行特征降维（选择90%的方差）
    pca = PCA(n_components=0.90, whiten=True, random_state=42)  # 保留90%的方差
    X_train_pca = pca.fit_transform(X_train)
    X_test_pca = pca.transform(X_test)

    # 使用支持向量机（SVM）进行分类，添加正则化
    svc = SVC(kernel='rbf', class_weight='balanced', random_state=42)  # 适当调整C值和gamma

    # 使用GridSearchCV来寻找最佳的C和gamma
    param_grid = {'C': [0.1, 1, 10, 100], 'gamma': [0.001, 0.01, 0.1, 1, 'scale', 'auto']}
    grid_search = GridSearchCV(svc, param_grid, cv=3, scoring='accuracy', n_jobs=-1)
    grid_search.fit(X_train_pca, y_train)

    # 输出最佳参数
    print(f"Best parameters from GridSearchCV: {grid_search.best_params_}")

    # 获取最佳SVM模型
    best_svc = grid_search.best_estimator_

    # 使用StratifiedKFold进行交叉验证（保持每折样本的类别分布一致）
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    train_errors = []
    test_errors = []

    # 进行交叉验证
    for train_index, val_index in skf.split(X_train_pca, y_train):
        # 划分训练集和验证集
        X_train_cv, X_val_cv = X_train_pca[train_index], X_train_pca[val_index]
        y_train_cv, y_val_cv = y_train[train_index], y_train[val_index]

        # 训练SVM模型
        best_svc.fit(X_train_cv, y_train_cv)

        # 计算训练误差和验证误差
        train_accuracy = accuracy_score(y_train_cv, best_svc.predict(X_train_cv))
        val_accuracy = accuracy_score(y_val_cv, best_svc.predict(X_val_cv))

        # 计算误差
        train_errors.append(1 - train_accuracy)
        test_errors.append(1 - val_accuracy)

    # 计算交叉验证的平均训练误差和验证误差
    avg_train_error = np.mean(train_errors)
    avg_test_error = np.mean(test_errors)
    print(f"{dataset_name} Average Training Error: {avg_train_error:.4f}")
    print(f"{dataset_name} Average Validation Error: {avg_test_error:.4f}")

    # 在整个训练集上训练最终模型
    best_svc.fit(X_train_pca, y_train)

    # 输出分类准确率和性能报告
    accuracy = accuracy_score(y_test, best_svc.predict(X_test_pca))
    print(f"\n{dataset_name} Classification accuracy on test set: {accuracy:.4f}")
    print(f"{dataset_name} Classification Report:\n", classification_report(y_test, best_svc.predict(X_test_pca)))

    # 绘制训练误差和验证误差曲线
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, len(train_errors) + 1), train_errors, label='Training Error', color='blue')
    plt.plot(range(1, len(test_errors) + 1), test_errors, label='Validation Error', color='red')
    plt.xlabel('Fold Number')
    plt.ylabel('Error')
    plt.title(f'{dataset_name} Training and Validation Error Curve')
    plt.legend()
    plt.show()


# 对Olivetti数据集进行训练与评估
train_and_evaluate(X_olivetti, y_olivetti, dataset_name="Olivetti Faces")
