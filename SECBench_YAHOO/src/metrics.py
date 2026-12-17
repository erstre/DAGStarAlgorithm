import csv
import json
import math
import statistics
from pathlib import Path

def quantile(values, q):
    pos = (len(values) - 1) * q
    lo = int(pos)
    return (values[lo] + (values[min(lo+1, len(values)-1)]-values[lo])*(pos-lo)) / 1000

def summarize(folder, rate, warm, measured):
    first = last = count = None
    for f in folder.glob('worker-*.log'):
        for line in f.read_text().splitlines():
            if line.startswith('FIRST_EMISSION_US '):
                first = int(line.split()[1])
            if line.startswith('SOURCE_EOF '):
                _, n, stamp = line.split()
                count, last = int(n), int(stamp)
    if first is None or last is None or last < first + (warm+measured)*1_000_000:
        raise ValueError(f'Generator did not cover the observation window, first={first}, last={last}, input_count={count}')
    lo, hi = first + warm*1_000_000, first + (warm+measured)*1_000_000
    values = []
    total = 0
    checked = {}
    previous_window = -1
    with (folder/'spool.csv').open() as f:
        for fields in csv.reader(f):
            if len(fields) != 5:
                raise ValueError('Invalid tracker payload')
            campaign, window, counter, event, ingress = map(int, fields)
            if not (0 <= campaign < 100 and window == event//10_000_000*10_000_000 and event <= ingress):
                raise ValueError('Invalid campaign, window or microsecond timestamps')
            if window != previous_window:
                if window < previous_window: raise ValueError('Out of order window')
                checked.clear(); previous_window = window
            if counter != checked.get(campaign, 0) + 1:
                raise ValueError('Broken per-window count')
            checked[campaign] = counter
            total += 1
            if lo <= event <= ingress < hi:
                values.append(ingress-event)
    expected = rate*measured/3
    values.sort()
    (folder/'window.json').write_text(json.dumps(dict(first_emission_us=first, last_emission_us=last,
        input_events=count, measured_start_us=lo, measured_end_exclusive_us=hi, all_tracker_updates=total,
        observed_tuples=len(values), expected_tuples=expected),indent=2)+'\n')
    return dict(median_latency_ms=quantile(values,0.5) if values else None,
                p95_latency_ms=quantile(values,0.95) if values else None,
                mean_latency_ms=statistics.mean(values)/1000 if values else None,
                tuples_at_tracker=len(values),expected_tuples=int(expected) if expected.is_integer() else expected,
                saturated=int(len(values) < .95*expected))
