"""Train a small selector on the final result of each possible photo preparation."""

import argparse
import csv
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor


MODES = ("ordinary", "224", "288", "352", "416")
SMALL_GRID = 4


def pooled(values, grid):
    n, height, width = values.shape
    return values.reshape(n, grid, height//grid, grid, width//grid).mean(axis=(2,4)).reshape(n,-1)


def features(thumbnails):
    rgb = thumbnails.astype(np.float32)/255.
    gray = rgb.mean(axis=-1)
    dx = np.abs(np.diff(gray, axis=2, append=gray[:, :, -1:]))
    dy = np.abs(np.diff(gray, axis=1, append=gray[:, -1:, :]))
    spread = rgb.max(axis=3)-rgb.min(axis=3)
    mean = pooled(gray, SMALL_GRID)
    average = gray.mean(axis=(1,2),keepdims=True)
    contrast = np.maximum(gray.std(axis=(1,2),keepdims=True), .045)
    relative = (gray-average)/contrast
    return np.concatenate((mean, pooled(relative, 8), pooled(relative**2, SMALL_GRID),
                           pooled(dx/contrast, SMALL_GRID), pooled(dy/contrast, SMALL_GRID),
                           pooled(spread, SMALL_GRID)), axis=1)


def load(path):
    with np.load(path) as source:
        return {name:source[name] for name in ("thumbnails","scores","labels","groups","elapsed")}


def soft_outcomes(scores,truth):
    indices = np.arange(len(truth))
    positives = scores[indices,:,truth].astype(np.float32)
    other = scores.astype(np.float32)
    other[indices,:,truth] = -np.inf
    margin = positives-other.max(axis=-1)
    success = scores.argmax(axis=2)==truth[:,None]
    soft = .75*success+.25/(1+np.exp(-np.clip(margin/6.,-16.,16.)))
    return soft[:,:-1]-soft[:,-1:]


def standardize(x,center,scale):
    return (x-center)/scale


def predict(bundle, x):
    values = standardize(x,bundle["mean"],bundle["scale"])
    linear = values @ bundle["first_weights"] + bundle["first_bias"]
    if "second_weights" not in bundle:
        return linear
    return np.maximum(linear,0.) @ bundle["second_weights"] + bundle["second_bias"]


def choose(advantage, median_cost, reward, modes):
    utility = advantage + reward*(1.-median_cost[:-1]/median_cost[-1])
    eligible = np.asarray(modes)
    choices = utility[:,eligible].argmax(axis=1)
    best = utility[np.arange(len(utility)),eligible[choices]]
    return np.where(best>0,eligible[choices],len(MODES)-1)


def stats(classifier, truth, choices, elapsed):
    rows = np.arange(len(truth))
    hits = classifier[rows,choices]==truth
    cost = elapsed[rows,choices]
    return dict(correct=int(sum(hits)), cars=int(sum(hits & (truth==1))), trucks=int(sum(hits & (truth==9))),
                mean_locate_ms=round(float(cost.mean()),4), p95_locate_ms=round(float(np.percentile(cost,95)),4),
                **{f"photos_{name}":int(sum(choices==index)) for index,name in enumerate(MODES)})


def parameters(estimator,mean,scale):
    values=dict(mean=mean,scale=scale)
    if isinstance(estimator,Ridge):
        return dict(values,first_weights=estimator.coef_.T,first_bias=estimator.intercept_)
    return dict(values,first_weights=estimator.coefs_[0],first_bias=estimator.intercepts_[0],
                second_weights=estimator.coefs_[1],second_bias=estimator.intercepts_[1])


def save_table(path, rows):
    with path.open("w",encoding="utf8",newline="") as stream:
        writer = csv.DictWriter(stream,rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    train,dev = (load(args.data/f"{name}.npz") for name in ("training","development"))
    assert not set(train["groups"]).intersection(dev["groups"])
    x,xd = (features(item["thumbnails"]) for item in (train,dev))
    center,scale = x.mean(axis=0),np.maximum(x.std(axis=0),.025)
    y = soft_outcomes(train["scores"],train["labels"])
    xs = standardize(x,center,scale)
    models = {"ridge":Ridge(alpha=60)}
    for seed in (241,769):
        models[f"hidden_{seed}"]=MLPRegressor(hidden_layer_sizes=(20,), activation="relu", solver="adam",
                                             alpha=.45, max_iter=90, random_state=seed,
                                             learning_rate_init=.004, tol=.0001)
    predicted = dev["scores"].argmax(axis=2)
    standard = stats(predicted,dev["labels"],np.full(len(xd),len(MODES)-1),dev["elapsed"])
    costs = np.median(train["elapsed"],axis=0)
    rows=[]
    archives={}
    for model,estimator in models.items():
        estimator.fit(xs,y)
        bundle=parameters(estimator,center,scale)
        advantage=predict(bundle,xd)
        np.testing.assert_allclose(advantage,estimator.predict(standardize(xd,center,scale)),rtol=1e-5,atol=2e-7)
        archives[model]=bundle
        for allowed in ((0,1,2,3),(1,2,3),(2,3),(2,)):
            for reward in (-.22,-.14,-.08,-.04,0.,.05,.10,.17):
                routes=choose(advantage,costs,reward,allowed)
                rows.append(dict(model=model,reward=reward,candidates=" ".join(MODES[i] for i in allowed),
                                 **stats(predicted,dev["labels"],routes,dev["elapsed"])))
    actual=[row for row in rows if row["photos_416"]<len(xd)]
    same_classes=[row for row in actual if row["cars"]>=standard["cars"] and row["trucks"]>=standard["trucks"]]
    if same_classes:
        selected=min(same_classes,key=lambda row:(row["mean_locate_ms"],-row["correct"]))
    else:
        selected=max(actual,key=lambda row:(min(row["cars"]-standard["cars"],row["trucks"]-standard["trucks"]),
                                           row["correct"],-row["mean_locate_ms"]))
    np.savez_compressed(args.out/"selector.npz",**archives[selected["model"]],median_cost=costs)
    save_table(args.out/"policy.csv",[selected])
    save_table(args.out/"development.csv",rows)
    save_table(args.out/"fixed_development.csv",[
        dict(mode=name,**stats(predicted,dev["labels"],np.full(len(xd),index),dev["elapsed"]))
        for index,name in enumerate(MODES)])
    print("416 alone",standard)
    print("Selected on BDD100K development only",selected)


if __name__=="__main__":
    main()
