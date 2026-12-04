"""One-doubling forecast and matched-token size contrasts on the observed matrix."""
from pathlib import Path
import csv
import numpy as np

ROOT = Path("results/scaling")


def fit(train):
    x = np.arange(len(train))
    best = None
    for b in np.linspace(.02,1,99):
        phi = 2.**(-b*x)
        design = np.stack((np.ones(len(x)),phi),axis=1)
        c,a = np.linalg.lstsq(design,train,rcond=None)[0]
        # Include the boundaries of the nonnegative least-squares problem.
        for floor,scale in ((c,a),(0.,max(0.,np.dot(train,phi)/np.dot(phi,phi))),(np.mean(train),0.)):
            if floor<0 or scale<0:
                continue
            cost = np.sum((floor + scale*phi - train)**2)
            if best is None or cost < best[0]:
                best = (cost, b, floor, scale)
    _,b,c,a = best
    return c + a*2**(-b*len(train)), b


def write(path,rows):
    with path.open("w") as out:
        writer=csv.DictWriter(out,fieldnames=rows[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    lookup = {(r["mode"], r["scale"], int(r["step"])):r for r in csv.DictReader((ROOT/"loss.csv").open())}
    forecasts, contrasts=[],[]
    for mode in ("full","hybrid"):
        for scale in ("base","300m"):
            for domain in ("fineweb","pg19","mixture"):
                metric=domain+"_nll"
                train=np.array([float(lookup[mode,scale,k][metric]) for k in (400,800,1600,3200)])
                pred,b=fit(train)
                true=float(lookup[mode,scale,6400][metric])
                forecasts.append(dict(mode=mode,scale=scale,domain=domain,actual_65m=true,
                                      predicted_65m=pred,absolute_error=abs(pred-true),
                                      flat_baseline_abs_error=abs(train[-1]-true),exponent_grid_b=b))
    for mode in ("full","hybrid","dsa"):
        small_steps = {step for arch,size,step in lookup if arch == mode and size == "base"}
        big_steps = {step for arch,size,step in lookup if arch == mode and size == "300m"}
        for step in sorted((small_steps & big_steps) - {0}):
            for domain in ("fineweb","pg19","mixture"):
                metric=domain+"_nll"
                small=float(lookup[mode,"base",step][metric])
                big=float(lookup[mode,"300m",step][metric])
                contrasts.append(dict(mode=mode,tokens=step*10240,domain=domain,nll_27m=small,
                                      nll_306m=big,larger_minus_smaller=big-small))
    write(ROOT/"one-doubling-forecast.csv",forecasts)
    write(ROOT/"same-token-budget.csv",contrasts)


if __name__=="__main__":
    main()
