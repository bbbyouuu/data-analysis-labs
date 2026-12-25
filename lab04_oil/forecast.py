import csv
import json
import os
from pathlib import Path

os.environ['OPENBLAS_NUM_THREADS'] = '2'
import numpy as np
from scipy.signal import lfilter
from scipy.special import expit

work = Path(__file__).resolve().parent
root = work
data = root / '学生包'


def components(raw, delay=None):
    load, cool, disturb, air, command, aux = raw.astype(float).transpose(2, 0, 1)
    time = np.arange(raw.shape[1])
    last = np.maximum.accumulate(np.where(command != 0, time, 0), axis=1)
    mode = np.take_along_axis(command, last, axis=1)
    lag = np.where(mode > 0, 16, 4) if delay is None else np.full_like(last, delay)
    delayed = np.take_along_axis(load, np.maximum(time - lag, 0), axis=1)
    rate = .06 + .21 * expit(2 * cool - .5 * mode)
    slow_load = lfilter([.012], [1, -.988], np.tanh(load), axis=1)
    slow_aux = lfilter([.012], [1, -.988], np.tanh(aux), axis=1)
    predictors = np.stack([np.ones_like(load), mode, air, load**2,
                           np.tanh(load + .4 * disturb), np.tanh(delayed),
                           slow_load, slow_aux, aux], axis=2)
    return rate, predictors


def estimate(features, labels, indices, delay=None, keep_memory=True):
    columns = np.arange(9) if keep_memory else np.array([0,1,2,3,4,5,8])
    gram = np.zeros((len(columns), len(columns)))
    rhs = np.zeros(len(columns))
    for start in range(0, len(indices), 200):
        chosen = indices[start:start+200]
        rate, basis = components(features[chosen], delay)
        values = labels[chosen].astype(float) - 35
        design = (basis[:,73:] * rate[:,73:,None]).reshape(-1, 9)[:,columns]
        response = (values[:,1:] - (1-rate[:,73:])*values[:,:-1]).ravel()
        gram += design.T @ design
        rhs += design.T @ response
    weights = np.zeros(9)
    weights[columns] = np.linalg.solve(gram, rhs)
    return weights


def forecast(features, weights, delay=None):
    predictions = []
    for start in range(0, len(features), 160):
        rate, basis = components(features[start:start+160], delay)
        equilibrium = basis @ weights
        state = np.zeros(len(rate))
        output = np.empty((len(rate),96))
        for hour in range(168):
            state += rate[:,hour] * (equilibrium[:,hour] - state)
            if hour >= 72:
                output[:,hour-72] = state + 35
        predictions.append(output)
    return np.concatenate(predictions)


def submit(weights):
    test = np.load(data/'test_x.npy', mmap_mode='r')
    assert test.shape == (3389,168,6)
    with open(data/'sample_submission.csv', encoding='utf-8', newline='') as template:
        header, *rows = csv.reader(template)
    assert header == ['sample_id'] + [f'y_step_{step}' for step in range(1,97)]
    assert [row[0] for row in rows] == [str(index) for index in range(3389)]
    result = forecast(test, weights)
    assert result.shape == (3389,96) and np.isfinite(result).all()
    for index in (0, 159, 160, 1700, 3388):
        assert np.allclose(forecast(test[index:index+1], weights)[0], result[index], atol=1e-11, rtol=0)
    temp = work/'submission.tmp'
    with open(temp, 'w', encoding='utf-8', newline='') as destination:
        writer = csv.writer(destination, lineterminator='\r\n')
        writer.writerow(header)
        for row, predicted in zip(rows, result, strict=True):
            writer.writerow([row[0]] + [format(value, '.8f') for value in predicted])
    with open(temp, encoding='utf-8', newline='') as saved:
        entries = csv.reader(saved)
        assert next(entries) == header
        count = 0
        for sample, actual, expected in zip(rows, entries, result, strict=True):
            assert actual[0] == sample[0] and len(actual) == 97
            numbers = np.array(actual[1:], dtype=float)
            assert np.isfinite(numbers).all() and np.max(abs(numbers - expected)) < 5.01e-9
            count += len(numbers)
        assert count == 325344
    temp.replace(root/'submission.csv')
    print('CSV checked', len(rows), len(header), count, flush=True)


def run():
    features = np.load(data/'train_x.npy', mmap_mode='r')
    labels = np.load(data/'train_y.npy', mmap_mode='r')
    order = np.random.default_rng(2026).permutation(len(labels))
    validation, audit, training = order[:1800], order[1800:3000], order[3000:]
    median = np.median(labels[training], axis=0)
    stats = {'median': float(abs(labels[validation] - median).mean())}
    for title, delay, memory in [('single_delay_4',4,True), ('single_delay_16',16,True),
                                 ('no_memory',None,False), ('selected',None,True)]:
        fitted = estimate(features, labels, training, delay, memory)
        weights = np.round(fitted, 1)
        predicted = forecast(features[validation], weights, delay)
        stats[title] = float(abs(predicted-labels[validation]).mean())
        print(title, stats[title], fitted, flush=True)
    stats['unrounded'] = float(abs(forecast(features[validation],fitted)-labels[validation]).mean())
    stats['train_weights'] = fitted.tolist()
    predictions = forecast(features[audit], weights)
    errors = predictions-labels[audit]
    absolute = abs(errors)
    stats['audit'] = float(absolute.mean())
    stats['rmse'] = float(np.sqrt(np.mean(errors**2)))
    stats['bias'] = float(errors.mean())
    stats['blocks'] = absolute.reshape(len(audit),4,24).mean(axis=(0,2)).tolist()
    stats['hours'] = absolute.mean(axis=0).tolist()
    stats['p90'] = float(np.quantile(absolute, .9))
    stats['p95'] = float(np.quantile(absolute, .95))
    row_errors = absolute.mean(axis=1)
    bootstrap = np.random.default_rng(108).choice(row_errors, (5000,len(audit)), replace=True).mean(1)
    stats['ci'] = np.quantile(bootstrap, [.025,.975]).tolist()
    rate, basis = components(features[audit])
    innovations = errors[:,1:]-(1-rate[:,73:])*errors[:,:-1]
    stats['innov_std'] = float(innovations.std())
    stats['innov_corr'] = float(np.corrcoef(innovations[:,1:].ravel(),innovations[:,:-1].ravel())[0,1])
    stats['mode_scores'] = [float(absolute[basis[:,72:,1]==mode].mean()) for mode in [-1,1]]
    stats['mode_counts'] = [int((basis[:,72:,1]==mode).sum()) for mode in [-1,1]]
    representative = np.argmin(abs(row_errors-np.median(row_errors)))
    stats['example'] = int(audit[representative])
    stats['example_mae'] = float(row_errors[representative])
    np.savez(work/'example.npz',prediction=predictions[representative],actual=labels[audit[representative]])
    full = estimate(features, labels, order)
    stats['full_weights'] = full.tolist()
    final_weights = np.round(full, 1)
    assert np.allclose(final_weights, weights)
    print({key: value for key,value in stats.items() if key!='hours'}, flush=True)
    (work/'stats.json').write_text(json.dumps(stats,indent=2),encoding='utf-8')
    submit(final_weights)


if __name__ == '__main__':
    run()
