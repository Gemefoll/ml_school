import marimo

__generated_with = "0.25.2"
app = marimo.App(width="full", auto_download=["ipynb"])

with app.setup:
    import marimo as mo
    import altair as alt
    from random import randrange
    import pandas as pd
    import matplotlib.pyplot as plt
    import numpy as np


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Кластеризация ЕГЭ (8.5 если сделаны все задачи)
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Рядом лежат экселевские таблицы с координатами точек. В 3 и 4 задаче используется манхетеское расстояние. В остальных Евклидово.

    * Постройте Распределение точек
    * Кластеризуйте руками
    * Постройте Распределение точек, отметьте принадлежность кластеров цветами
    * Найдите среди в каждом кластере точку расстояние от которой до всех остальных минимально
    * Выведите усреднение центров всех кластеров * 1000
    """)
    return


@app.function
def k_means(pts: np.ndarray, k):
    cnt = np.array([pts[randrange(len(pts))] for _ in range(k)])
    pcnt = np.array(object=np.float32)
    klst = []
    while (cnt != pcnt).any():
        pcnt = cnt
        klst = [[] for _ in range(k)]
        for pt in pts:
            i = ((cnt - pt) ** 2).sum(axis=-1).argmin()
            klst[i].append(pt)
        klst = [np.array(klst[i]) for i in range(k)]
        for i in range(k):
            if len(klst[i]) != 0:
                cnt[i] = klst[i].mean(axis=0)
            else:
                cnt[i] = pts[randrange(len(pts))]
    return [((cnt - pt) ** 2).sum(axis=-1).argmin() for pt in pts]


@app.function
def ddbscan(pts: np.ndarray, eps):
    n = len(pts)
    usd = [False] * n
    ptr = 0
    col = [0] * n
    for i in range(n):
        if not usd[i]:
            q = [i]
            usd[i] = True
            col[i] = ptr
            while len(q) != 0:
                v = q[-1]
                q.pop()
                for j in range(n):
                    if (
                        not usd[j]
                        and ((pts[v] - pts[j]) ** 2).sum(axis=-1) <= eps
                    ):
                        usd[j] = True
                        q.append(j)
                        col[j] = ptr
            ptr += 1
    return col


@app.function
def cls(pts: np.ndarray, num):
    ans = [0] * len(pts)
    if num == 0:
        for i in range(len(pts)):
            ans[i] = int(3 * pts[i][0] + 4 < pts[i][1])
    elif num == 1:
        for i in range(len(pts)):
            if (pts[i][0] - 6.5) ** 2 + (pts[i][1] - 2) ** 2 < 3:
                ans[i] = 1
            elif (pts[i][0] - 10) ** 2 + (pts[i][1] - 1) ** 2 < 2:
                ans[i] = 2
    elif num == 2:
        for i in range(len(pts)):
            if pts[i][0] < 24:
                ans[i] = 1
    elif num == 3:
        for i in range(len(pts)):
            if pts[i][0] < -10:
                ans[i] = 1
            elif pts[i][0] < 18:
                ans[i] = 2
    elif num == 4:
        for i in range(len(pts)):
            if pts[i][0] + 2 < pts[i][1]:
                ans[i] = 1
    else:
        for i in range(len(pts)):
            p1 = 5 / 4 * pts[i][0] + 3 < pts[i][1]
            p2 = -1 * pts[i][0] + 2 < pts[i][1]
            if p1 and p2:
                ans[i] = 1
            elif p2:
                ans[i] = 2

    return ans


@app.cell
def _():
    tables = []

    cunt = [2, 3, 2, 3, 2, 3]

    for i in range(6):
        tables.append(
            pd.read_excel(
                f"src/EGE/data/{i}.xls{'x' if i >= 2 else ''}",
                names=["X", "Y"],
                engine="calamine",
            )
        )
        tables[i]["Cluster"] = cls(tables[i].to_numpy(), i)
        if i == 2 or i == 3:
            cnt = [-1] * cunt[i]
            pts = tables[i].to_numpy()
            for j in range(cunt[i]):
                bs = -1
                p = -1
                for k in range(len(pts)):
                    if pts[k][2] == j:
                        sum = 0
                        for l in range(len(pts)):
                            if pts[l][2] == j:
                                sum += abs(pts[l][0] - pts[k][0]) + abs(
                                    pts[l][1] - pts[k][1]
                                )
                    if p == -1 or bs > sum:
                        p = k
                        bs = sum
                cnt[j] = pts[p][0:2]
            cnt = np.array(cnt)
        else:
            cnt = [-1] * cunt[i]
            pts = tables[i].to_numpy()
            for j in range(cunt[i]):
                bs = -1
                p = -1
                for k in range(len(pts)):
                    if pts[k][2] == j:
                        sum = 0
                        for l in range(len(pts)):
                            if pts[l][2] == j:
                                sum += (
                                    (pts[l][0] - pts[k][0]) ** 2
                                    + (pts[l][1] - pts[k][1]) ** 2
                                ) ** 0.5
                    if p == -1 or bs > sum:
                        p = k
                        bs = sum
                cnt[j] = pts[p][0:2]
            cnt = np.array(cnt)
        print(cnt.mean(axis=0) * 1000)
        alt.Chart(tables[i]).mark_point().encode(
            alt.X(field="X", type="quantitative", sort="ascending"),
            alt.Y(field="Y", type="quantitative", sort="ascending"),
            color="Cluster:N",
        ).show()
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Кластеризация (0.75 за каждый алгоритм на всех данных)
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    На предложенных распределениях данных проверьте предложенные алгоритмы. Постройте графики кластеризации для каждой пары алгоритм-данные, разные кластеры покрасьте разным цветом. Воспользуйтесь sklearn реализациями. Параметры кластеризации для разных алгоритмов подберите такие, чтобы алгоритмы можно было сравнивать (по возможности одинаковое количество кластеров и т.д.)
    """)
    return


@app.cell
def _():
    import time
    import warnings
    from sklearn import cluster, datasets, mixture
    from sklearn.neighbors import kneighbors_graph
    from sklearn.preprocessing import StandardScaler
    from itertools import cycle, islice

    return StandardScaler, cluster, datasets, kneighbors_graph


@app.cell
def _(cluster):
    two_means = cluster.MiniBatchKMeans(
        n_clusters=2,
    )
    dbscan = cluster.DBSCAN(eps=0.1)

    clustering_algorithms = (
        ("MiniBatch\nKMeans", two_means),
        ("DBSCAN", dbscan),
    )
    return (clustering_algorithms,)


@app.cell
def _(
    StandardScaler,
    cluster,
    clustering_algorithms,
    datasets,
    kneighbors_graph,
):
    np.random.seed(0)
    n_samples = 1500
    # ============
    # Generate datasets. We choose the size big enough to see the scalability
    # of the algorithms, but not too big to avoid too long running times
    noisy_circles = datasets.make_circles(
        n_samples=n_samples, factor=0.5, noise=0.05
    )
    noisy_moons = datasets.make_moons(n_samples=n_samples, noise=0.05)
    blobs = datasets.make_blobs(n_samples=n_samples, random_state=8)
    no_structure = (np.random.rand(n_samples, 2), None)
    random_state = 170
    X, y = datasets.make_blobs(n_samples=n_samples, random_state=random_state)
    transformation = [[0.6, -0.6], [-0.4, 0.8]]
    # Anisotropicly distributed data
    X_aniso = np.dot(X, transformation)
    aniso = (X_aniso, y)
    varied = datasets.make_blobs(
        n_samples=n_samples,
        cluster_std=[1.0, 2.5, 0.5],
        random_state=random_state,
    )
    plot_num = 1
    # blobs with varied variances
    default_base = {
        "quantile": 0.3,
        "eps": 0.3,
        "damping": 0.9,
        "preference": -200,
        "n_neighbors": 10,
        "n_clusters": 3,
        "min_samples": 20,
        "xi": 0.05,
        "min_cluster_size": 0.1,
    }
    datasets_1 = [
        (
            noisy_circles,
            {
                "damping": 0.77,
                "preference": -240,
                "quantile": 0.2,
                "n_clusters": 2,
                "min_samples": 20,
                "xi": 0.25,
            },
        ),
        (noisy_moons, {"damping": 0.75, "preference": -220, "n_clusters": 2}),
        (
            varied,
            {
                "eps": 0.18,
                "n_neighbors": 2,
                "min_samples": 5,
                "xi": 0.035,
                "min_cluster_size": 0.2,
            },
        ),
        (
            aniso,
            {
                "eps": 0.15,
                "n_neighbors": 2,
                "min_samples": 20,
                "xi": 0.1,
                "min_cluster_size": 0.2,
            },
        ),
        (blobs, {}),
        (no_structure, {}),
    ]
    for i_dataset, (dataset, algo_params) in enumerate(datasets_1):
        params = default_base.copy()
        params.update(algo_params)
        # Set up cluster parameters
        _X, _y = dataset
        _X = StandardScaler().fit_transform(_X)
        bandwidth = cluster.estimate_bandwidth(_X, quantile=params["quantile"])
        connectivity = kneighbors_graph(
            _X, n_neighbors=params["n_neighbors"], include_self=False
        )
        connectivity = 0.5 * (connectivity + connectivity.T)
        # Create a figure with subplots for each clustering algorithm
        fig, axes = plt.subplots(
            1,
            len(clustering_algorithms),
            figsize=(8 * len(clustering_algorithms), 4),
        )
        if len(clustering_algorithms) == 1:
            axes = [axes]
        for ax, (name, algorithm) in zip(axes, clustering_algorithms):
            # Adjust algorithm parameters if present
            if hasattr(algorithm, "eps") and "eps" in params:
                algorithm.set_params(eps=params["eps"])
            if hasattr(algorithm, "n_clusters") and "n_clusters" in params:
                algorithm.set_params(n_clusters=params["n_clusters"])
            if hasattr(algorithm, "min_samples") and "min_samples" in params:
                algorithm.set_params(min_samples=params["min_samples"])
            if hasattr(algorithm, "damping") and "damping" in params:
                algorithm.set_params(damping=params["damping"])
            # Fit and predict cluster labels
            labels = algorithm.fit_predict(_X)
            # Scatter plot of the clusters
            scatter = ax.scatter(
                _X[:, 0], _X[:, 1], c=labels, cmap="viridis", s=10, alpha=0.7
            )
            ax.set_title(f"{name}\nDataset {i_dataset + 1}")
            ax.set_xlabel("Feature 1")
            ax.set_ylabel("Feature 2")
            fig.colorbar(scatter, ax=ax, label="Cluster")
        fig.suptitle(f"Clustering Results for Dataset {i_dataset + 1}")
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        plt.show()
    return


if __name__ == "__main__":
    app.run()
