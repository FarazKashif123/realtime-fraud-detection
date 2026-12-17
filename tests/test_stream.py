import pandas as pd

from fraud_detection.stream.simulate import pick_stream, summarize


def test_summarize_counts_and_latency():
    s = summarize([1, 0, 1, 0], [True, True, False, False], [10, 20, 30, 40])
    assert s["frauds_caught"] == 1
    assert s["false_alarms"] == 1
    assert s["frauds_missed"] == 1
    assert s["latency_mean_ms"] == 25.0


def test_pick_stream_keeps_time_order_and_all_frauds():
    df = pd.DataFrame({"Time": [5, 1, 3, 9], "Class": [0, 0, 0, 1]})
    out = pick_stream(df, 2)
    assert list(out["Time"]) == [1, 3, 9]
    assert out["Class"].sum() == 1
