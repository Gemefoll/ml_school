import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full", auto_download=["ipynb"])


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import torch
    from matplotlib import pyplot as plt

    return mo, np, plt, torch


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Логичтическая регрессия, метод опорных векторов, one-hot кодирование
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### О задании

    В этом задании вы изучите методы работы с категориальными переменными
    """)


@app.cell
def _():
    # magic command not supported in marimo; please file an issue to add support
    # %pylab inline
    import pandas as pd

    from sklearn.base import BaseEstimator
    from sklearn.datasets import load_diabetes
    from sklearn.model_selection import train_test_split

    return pd, train_test_split


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    __Задание 1.__ Обучение логистической регрессии на реальных данных и оценка качества классификации.

    **(2 балла)**
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Загрузим данные с конкурса [Kaggle Porto Seguro’s Safe Driver Prediction](https://www.kaggle.com/c/porto-seguro-safe-driver-prediction) (вам нужна только обучающая выборка). Задача состоит в определении водителей, которые в ближайший год воспользуются своей автомобильной страховкой (бинарная классификация). Но для нас важна будет не сама задача, а только её данные. При этом под нужды задания мы немного модифицируем датасет.
    """)


@app.cell
def _(pd):
    data = pd.read_csv("src/task_classification/data/train.csv", index_col=0)
    target = data.target.values
    data = data.drop("target", axis=1)
    return data, target


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Пересемплируем выборку так, чтобы положительных и отрицательных объектов в выборке было одинаковое число. Разделим на обучающую и тестовую выборки.
    """)


@app.cell
def _(data, np, pd, target, train_test_split):
    np.random.seed(910)
    mask_plus = np.random.choice(
        np.where(target == 1)[0], 100000, replace=True
    )
    mask_zero = np.random.choice(
        np.where(target == 0)[0], 100000, replace=True
    )
    data_1 = pd.concat((data.iloc[mask_plus], data.iloc[mask_zero]))
    target_1 = np.hstack((target[mask_plus], target[mask_zero]))
    X_train, X_test, y_train, y_test = train_test_split(
        data_1, target_1, test_size=0.5
    )
    return X_test, X_train, data_1, target_1, y_test, y_train


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Не забудьте отнормировать признаки (можно воспользоваться StandardScaler или сделать это вручную). Пока не будем обращать внимание на то, что некоторые признаки категориальные (этим мы займёмся позже).
    """)


@app.cell
def _(X_test, X_train):
    X_tnorm = (X_train - X_train.mean()) / X_train.std()
    Xt_tnorm = (X_test - X_train.mean()) / X_train.std()
    return X_tnorm, Xt_tnorm


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Обучите логистическую регрессию с удобными для вас параметрами, примените регуляризацию, найдтие оптимум. Сделайте предсказание на тестовой части выборки. Замерьте качество.
    """)


@app.cell
def _(mo, plt, torch):
    def work(X_ten, Xt_ten, y_ten, yt_ten, lr=0.1):
        model = torch.nn.Linear(X_ten.shape[1], 2)
        lossf = torch.nn.CrossEntropyLoss()
        opt = torch.optim.SGD([model.weight], lr=lr, weight_decay=0)
        num_eph = 1000
        test_frq = 10
        fig, ax = plt.subplots()
        (line_train,) = ax.plot([], [], label="train loss")
        (line_test,) = ax.plot([], [], label="test loss")
        ax.set_xlabel("Step")
        ax.set_ylabel("Loss")
        ax.set_title("Training Loss")
        ax.legend()
        fig.canvas.draw()

        losses_train = []
        losses_test = []

        for i in range(num_eph):
            model.weight.grad = None
            res = model(X_ten)
            loss = lossf(res, y_ten)
            loss.backward()
            opt.step()
            losses_train.append(loss.item())
            if i % test_frq == 0:
                with torch.inference_mode():
                    res = model(Xt_ten)
                    loss = lossf(res, yt_ten)
                losses_test.append(loss.item())
                line_train.set_data(range(len(losses_train)), losses_train)
                line_test.set_data(range(0, len(losses_test) * test_frq, test_frq), losses_test)
                ax.relim()
                ax.autoscale_view()
                fig.canvas.draw()
                fig.canvas.flush_events()
                mo.output.replace(fig)

    return (work,)


@app.cell
def _(X_tnorm, Xt_tnorm, torch, work, y_test, y_train):
    X_ten = torch.from_numpy(X_tnorm.to_numpy()).type(torch.float)
    y_ten = torch.from_numpy(y_train)
    Xt_ten = torch.from_numpy(Xt_tnorm.to_numpy()).type(torch.float)
    yt_ten = torch.from_numpy(y_test)
    work(X_ten, Xt_ten, y_ten, yt_ten)
    return X_ten, Xt_ten, y_ten, yt_ten


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    __Выводы__ в свободной форме:
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    __Задание 2.__ Изучение влияния регуляризатора на процесс обучения

    __(2 балла)__

    Проверьте на практике, как влияет регуляризатор на процесс обучения (убывание функции потерь на обучающей и отложенной выборках). Чтобы считать функцию потерь на отложенной выборке после каждой итерации, запускайте процесс обучения логистической регрессии с параметром $max\_iter=1$ и $w^{(0)}$, полученным на предыдущей итерации. Постройте два графика: на одном из них логистическая регрессия с коэффициентом регуляризации, равным 0, а на другом с некоторым разумным значением. На каждом графике одновременно должна быть и функция потерь для обучающей, и для тестовой выборки. Не забудьте сделать одинаковыми оси обоих графиков. Какие выводы вы можете сделать?
    """)


@app.cell
def _(X_ten, X_tnorm, Xt_ten, mo, plt, torch, y_ten, yt_ten):
    def _():
        fig, ax = plt.subplots()
        (line_train0,) = ax.plot([], [], label="train loss with 0")
        (line_test0,) = ax.plot([], [], label="test loss with 0")
        (line_train1,) = ax.plot([], [], label="train loss with non 0")
        (line_test1,) = ax.plot([], [], label="test loss with non 0")
        ax.set_xlabel("Step")
        ax.set_ylabel("Loss")
        ax.set_title("Training Loss")
        ax.legend()
        fig.canvas.draw()

        model0 = torch.nn.Linear(len(X_tnorm.columns), 2)
        opt0 = torch.optim.SGD([model0.weight], lr=0.1, weight_decay=0)
        model1 = torch.nn.Linear(len(X_tnorm.columns), 2)
        opt1 = torch.optim.SGD([model1.weight], lr=0.1, weight_decay=0.1)
        lossf = torch.nn.CrossEntropyLoss()
        num_eph = 1000
        test_frq = 10

        losses_trains = [[], []]
        losses_tests = [[], []]

        for i in range(num_eph):
            model0.weight.grad = None
            model1.weight.grad = None
            res0 = model0(X_ten)
            res1 = model1(X_ten)
            loss0 = lossf(res0, y_ten)
            loss0.backward()
            loss1 = lossf(res1, y_ten)
            loss1.backward()
            opt0.step()
            opt1.step()
            losses_trains[0].append(loss0.item())
            losses_trains[1].append(loss1.item())
            if i % test_frq == 0:
                with torch.inference_mode():
                    res = model0(Xt_ten)
                    loss = lossf(res, yt_ten)
                losses_tests[0].append(loss.item())
                with torch.inference_mode():
                    res = model1(Xt_ten)
                    loss = lossf(res, yt_ten)
                losses_tests[1].append(loss.item())
                line_train0.set_data(
                    range(len(losses_trains[0])), losses_trains[0]
                )
                line_train1.set_data(
                    range(len(losses_trains[1])), losses_trains[1]
                )
                line_test0.set_data(
                    range(0, len(losses_tests[0]) * test_frq, test_frq),
                    losses_tests[0],
                )
                line_test1.set_data(
                    range(0, len(losses_tests[1]) * test_frq, test_frq),
                    losses_tests[1],
                )
                ax.relim()
                ax.autoscale_view()
                fig.canvas.draw()
                fig.canvas.flush_events()
                mo.output.replace(fig)

    _()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    __Выводы:__
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Часть 2. Работа с категориальными переменными
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    В этой части мы научимся обрабатывать категориальные переменные, так как закодировать их в виде чисел недостаточно (это задаёт некоторый порядок, которого на категориальных переменных может и не быть). Существует два основных способа обработки категориальных значений:
    - One-hot-кодирование
    - Счётчики (CTR, mean-target кодирование, ...) — каждый категориальный признак заменяется на среднее значение целевой переменной по всем объектам, имеющим одинаковое значение в этом признаке.

    Начнём с one-hot-кодирования. Допустим наш категориальный признак $f_j(x)$ принимает значения из множества $C=\{c_1, \dots, c_m\}$. Заменим его на $m$ бинарных признаков $b_1(x), \dots, b_m(x)$, каждый из которых является индикатором одного из возможных категориальных значений:
    $$
    b_i(x) = [f_j(x) = c_i]
    $$

    __Задание 1.__ Закодируйте все категориальные признаки с помощью one-hot-кодирования. Обучите логистическую регрессию и посмотрите, как изменилось качество модели (с тем, что было ранее). Измерьте время, потребовавшееся на обучение модели.

    __(3 балла)__
    """)


@app.cell
def _(data_1):
    data_1


@app.cell
def _(data):
    cat_cols = list(filter(lambda x: "_cat" in x, data.columns.tolist()))
    return (cat_cols,)


@app.cell
def _(cat_cols, data_1, pd):
    one_hot_data = pd.get_dummies(
        data_1,
        columns = cat_cols,
        dtype=int
    )
    one_hot_data
    return (one_hot_data,)


@app.cell
def _(np, one_hot_data, target_1, torch, train_test_split, work):
    X_train1, X_test1, y_train1, y_test1 = map(lambda x: torch.from_numpy(x) ,train_test_split(
        one_hot_data.to_numpy().astype(np.float32), target_1, test_size=0.5
    ))

    X_t1norm = (X_train1 - X_train1.mean()) / X_train1.std()
    Xt_t1norm = (X_test1 - X_train1.mean()) / X_train1.std()
    work(X_t1norm, Xt_t1norm, y_train1, y_test1, 0.01)
    return y_test1, y_train1


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Как можно было заменить, one-hot-кодирование может сильно увеличивать количество признаков в датасете, что сказывается на памяти, особенно, если некоторый признак имеет большое количество значений. Эту проблему решает другой способ кодирование категориальных признаков — счётчики. Основная идея в том, что нам важны не сами категории, а значения целевой переменной, которые имеют объекты этой категории. Каждый категориальный признак мы заменим средним значением целевой переменной по всем объектам этой же категории:
    $$
    g_j(x, X) = \frac{\sum_{i=1}^{l} [f_j(x) = f_j(x_i)][y_i = +1]}{\sum_{i=1}^{l} [f_j(x) = f_j(x_i)]}
    $$

    __Задание 2.__ Закодируйте категориальные переменные с помощью счётчиков (ровно так, как описано выше без каких-либо хитростей). Обучите логистическую регрессию и посмотрите на качество модели на тестовом множестве. Сравните время обучения с предыдущим экспериментов. Заметили ли вы что-то интересное?

    __(2 балла)__
    """)


@app.cell
def _(
    cat_cols,
    data_1,
    pd,
    target_1,
    torch,
    train_test_split,
    work,
    y_test1,
    y_train1,
):
    def counter_naive(df, y, cat_cols):
        out = df.copy()
        y = pd.Series(y, index=df.index)
        global_mean = y.mean()

        for col in cat_cols:
            means = y.groupby(out[col]).mean()
            out[col] = out[col].map(means).fillna(global_mean)

        return out

    cnt_data = counter_naive(data_1, target_1, cat_cols)

    X_train2, X_test2, y_train2, y_test2 = train_test_split(
        cnt_data, target_1, test_size=0.5, random_state=42, stratify=target_1
    )

    X_t2norm = (X_train2 - X_train2.mean()) / X_train2.std()
    Xt_t2norm = (X_test2 - X_train2.mean()) / X_train2.std()
    work(
        torch.from_numpy(X_t2norm.to_numpy()).type(torch.float32),
        torch.from_numpy(Xt_t2norm.to_numpy()).type(torch.float32),
        y_train1,
        y_test1,
        0.1,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    __Вывод:__
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Отметим, что такие признаки сами по себе являются классификаторами и, обучаясь на них, мы допускаем "утечку" целевой переменной в признаки. Это ведёт к переобучению, поэтому считать такие признаки необходимо таким образом, чтобы при вычислении для конкретного объекта его целевая метка не использовалась. Это можно делать следующими способами:
    - вычислять значение счётчика по всем объектам расположенным выше в датасете (например, если у нас выборка отсортирована по времени)
    - вычислять по фолдам, то есть делить выборку на некоторое количество частей и подсчитывать значение признаков по всем фолдам кроме текущего (как делается в кросс-валидации)
    - внесение некоторого шума в посчитанные признаки (необходимо соблюсти баланс между избавление от переобучения и полезностью признаков).

    __Задание 3.__ Реализуйте корректное вычисление счётчиков двумя из трех вышеперчисленных способов, сравните. Снова обучите логистическую регрессию, оцените качество. Сделайте выводы.

    __(3 балла)__
    """)


@app.cell
def _():
    # Your code here
    # ...
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    __Вывод:__
    """)


if __name__ == "__main__":
    app.run()
