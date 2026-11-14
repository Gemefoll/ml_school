import marimo

__generated_with = "0.25.2"
app = marimo.App(width="full", auto_download=["ipynb"])

with app.setup:
    import marimo as mo
    import numpy as np
    import matplotlib.pyplot as plt
    from sklearn import decomposition
    from sklearn import datasets
    from sklearn import svm
    from sklearn import feature_selection
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    np.random.seed(5)
    dataset = datasets.load_breast_cancer()
    X = dataset.data
    y = dataset.target


@app.function
def loss1(X, y):
    X_tr, X_ts, y_tr, y_ts = train_test_split(X, y, random_state=5)
    lsvc = LogisticRegression(l1_ratio=0, max_iter=1000).fit(X_tr, y_tr)
    return lsvc.score(X_ts, y_ts)


@app.function
def loss2(X, y):
    X_tr, X_ts, y_tr, y_ts = train_test_split(X, y, random_state=5)
    lsvc = svm.LinearSVC(max_iter=1000).fit(X_tr, y_tr)
    return lsvc.score(X_ts, y_ts)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Сокращение размерности
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    В каждом из заданий:
    * Обучите два классификатора (svm и логистическую регрессию на датасете данном ниже) в датасете размерность из 30 признаков
    * Попребирайте различное количество итоговых размерностей и постройте графики качества от количества размерностей. Выведите обе модели на одном графике в каждой задаче
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Lasso regularization (2pts)
    """)
    return


@app.cell
def _():
    def _():
        lsvc = LogisticRegression(max_iter=1000).fit(X, y)
        model = feature_selection.SelectFromModel(lsvc, prefit=True)
        X_new = model.transform(X)
        return loss1(X_new, y), loss2(X_new, y)
    _()
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Forward selection (2pts)
    """)
    return


@app.cell
def _():
    def _():
        a1, a2 = [], []
        rg = range(1, 21)
        for i in rg:
            sfs = feature_selection.SequentialFeatureSelector(LogisticRegression(max_iter=1000), n_features_to_select=i, direction="forward")
            sfs.fit(X, y)
            X_new = sfs.transform(X)
            a1.append(loss1(X_new, y))
            a2.append(loss2(X_new, y))
            print(i)
        figure, (axis1, axis2) = plt.subplots(1, 2, figsize=(13, 5))
        axis1.plot(rg, a1)
        return axis2.plot(rg, a2)
    _()
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Backward elimination (2pts)
    """)
    return


@app.cell
def _():
    def _():
        a1, a2 = [], []
        rg = range(1, 5)
        for i in rg:
            sfs = feature_selection.SequentialFeatureSelector(LogisticRegression(max_iter=100), n_features_to_select=i, direction="backward")
            sfs.fit(X, y)
            X_new = sfs.transform(X)
            a1.append(loss1(X_new, y))
            a2.append(loss2(X_new, y))
            print(i)
        figure, (axis1, axis2) = plt.subplots(1, 2, figsize=(13, 5))
        axis1.plot(rg, a1)
        return axis2.plot(rg, a2)
    _()
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # PCA (2 pts)
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### EM алгоритм
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Оставлю это тут просто чтобы пугать людей
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    $$
    \log p(x|\theta) = \int q(z)\log p(x|\theta)dz = \int q(z)\log\dfrac{p(x,z|\theta)}{p(z|x,\theta)}dz = \int q(z)\log\dfrac{p(x,z|\theta)}{q(z)}dz+\int q(z)\log\dfrac{q(z)}{p(z|x,\theta)}dz = \mathcal{L}(q,\theta)+KL(q(z)|p(z|x,\theta))
    $$

    **E-step**
    $$ q(z)^{(n+1)} = p(z|x,\theta^{(n)}) $$
    **M-step**
    $$ \theta^{(n+1)} = \max\limits_{\theta} \mathcal{L}(q^{(n+1)},\theta) $$
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Обучите два классификатора (svm и огистическую регрессию на датасете данном ниже) в датасете размерность из 30 признаков. Попребирайте различное количество итоговых размерностей (до которых будет сокращать PCA) и постройте графики для обоих классификаторов. Сделайте выводы.
    """)
    return


@app.cell
def _():
    a1, a2 = [], []
    for i in range(1, 31):
        pca = decomposition.PCA(n_components=i)
        pca.fit(X)
        X_new = pca.transform(X)
        a1.append(loss1(X_new, y))
        a2.append(loss2(X_new, y))
    figure, (axis1, axis2) = plt.subplots(1, 2, figsize=(13, 5))
    axis1.plot(range(1, 31), a1)
    axis2.plot(range(1, 31), a2)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    #  Выводы (2pts)
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Forward и PCA работают быстрее, результаты примерно одинаковые
    """)
    return


if __name__ == "__main__":
    app.run()
