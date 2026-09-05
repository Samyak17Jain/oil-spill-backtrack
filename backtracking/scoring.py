"""
Weighted, explainable scoring model, per the pitch's formula:

    score = w1*(1 - norm_distance) + w2*(1 - norm_time_gap)
          + w3*course_alignment + w4*dwell_time_near_spill
          + w5*dark_vessel_signal

The base formula only had 4 terms; w5 (dark_vessel_signal) is added on top per
the earlier review of this pipeline: a vessel that killed its AIS transponder
near the spill in space and time is a materially stronger indicator than one
that merely passed close by with its transponder on the whole time, since the
former is exactly the behavior an illegal discharge would motivate. Weights
below reflect that -- tune against real labeled incidents once available.

Every term is normalized to [0, 1] and every score is returned with the raw
feature values it was computed from, so the ranked list can show *why* a
vessel was flagged instead of just a number.
"""
MAX_DISTANCE_KM = 100.0
MAX_TIME_GAP_HOURS = 24.0
MAX_DWELL_HOURS = 8.0

WEIGHTS = {
    "distance": 0.25,
    "time_gap": 0.20,
    "course_alignment": 0.15,
    "dwell": 0.10,
    "dark_signal": 0.30,
}


def _clamp01(x):
    return max(0.0, min(1.0, x))


def score_candidate(features):
    norm_distance = _clamp01(features["min_distance_km"] / MAX_DISTANCE_KM)
    norm_time_gap = _clamp01(features["time_gap_hours"] / MAX_TIME_GAP_HOURS)
    course_alignment_norm = _clamp01(1 - features["course_alignment_deg"] / 180.0)
    dwell_norm = _clamp01(features["dwell_hours"] / MAX_DWELL_HOURS)

    if features["is_dark"]:
        dark_signal = 1.0 if features.get("gap_overlaps_spill_detection_time") else 0.6
    else:
        dark_signal = 0.0

    score = (
        WEIGHTS["distance"] * (1 - norm_distance)
        + WEIGHTS["time_gap"] * (1 - norm_time_gap)
        + WEIGHTS["course_alignment"] * course_alignment_norm
        + WEIGHTS["dwell"] * dwell_norm
        + WEIGHTS["dark_signal"] * dark_signal
    )

    evidence = []
    if features["is_dark"]:
        tag = "overlapping spill detection time" if features.get("gap_overlaps_spill_detection_time") else "near spill window"
        evidence.append(f"AIS transponder dark for {features['dwell_hours']:.1f}h, {tag}")
    evidence.append(f"Closest approach to estimated origin: {features['min_distance_km']:.1f} km")
    evidence.append(f"Time offset from estimated release: {features['time_gap_hours']:.1f} h")
    if course_alignment_norm > 0.7:
        evidence.append(f"Heading consistent with origin (course diff {features['course_alignment_deg']:.0f} deg)")
    if features["dwell_hours"] > 0 and not features["is_dark"]:
        evidence.append(f"Lingered {features['dwell_hours']:.1f}h within {20:.0f} km of origin")

    return {
        "score": round(score, 4),
        "normalized": {
            "distance": round(1 - norm_distance, 3),
            "time_gap": round(1 - norm_time_gap, 3),
            "course_alignment": round(course_alignment_norm, 3),
            "dwell": round(dwell_norm, 3),
            "dark_signal": round(dark_signal, 3),
        },
        "evidence": evidence,
    }


def rank_candidates(candidate_features):
    """candidate_features: {mmsi: feature_dict} from features.build_candidate_features.

    Returns a list of dicts sorted by score descending, each merging the raw
    features, the scoring breakdown, and identifying info -- ready to serialize
    for the API/frontend.
    """
    ranked = []
    for mmsi, feats in candidate_features.items():
        result = score_candidate(feats)
        ranked.append({"mmsi": mmsi, "name": feats["name"], **result, "features": feats})

    ranked.sort(key=lambda r: r["score"], reverse=True)
    for i, r in enumerate(ranked):
        r["rank"] = i + 1
    return ranked
