"""Clean ANSYS force-displacement curves and recompute compressive strength.

Reads force_displacement_curves.json, removes numerical spikes using
rolling-median outlier detection, recomputes compressive strength from
the cleaned peak force, and updates lattice_dataset.csv.
"""

import json
import csv
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import RVE_SIZE, DATA_DIR
from simulation.fea import clean_force_displacement, compute_compressive_strength_from_curve


def main():
    json_path = DATA_DIR / "force_displacement_curves.json"
    csv_path = DATA_DIR / "lattice_dataset.csv"

    # Load curves
    with open(json_path) as f:
        curves = json.load(f)

    face_area = RVE_SIZE * RVE_SIZE  # 400 mm²

    print("=" * 70)
    print("Cleaning ANSYS force-displacement curves")
    print("=" * 70)

    cleaned_curves = {}
    strength_corrections = {}

    for sid, curve in curves.items():
        original_len = len(curve)
        cleaned = clean_force_displacement(curve)
        cleaned_len = len(cleaned)

        # Original strength (from first peak of raw curve)
        raw_peak = max(f for _, f in curve)
        raw_strength = raw_peak / face_area

        # Cleaned strength
        clean_peak = max(f for _, f in cleaned) if cleaned else 0.0
        clean_strength = clean_peak / face_area

        strength_corrections[sid] = clean_strength
        cleaned_curves[sid] = cleaned

        status = "OK" if original_len == cleaned_len else f"TRUNCATED ({original_len} -> {cleaned_len} points)"
        print(f"\nSample {sid}:")
        print(f"  Original: {original_len} points, peak={raw_peak:.1f} N, strength={raw_strength:.2f} MPa")
        print(f"  Cleaned:  {cleaned_len} points, peak={clean_peak:.1f} N, strength={clean_strength:.2f} MPa")
        print(f"  Status:   {status}")

    # Save cleaned curves
    cleaned_json_path = DATA_DIR / "force_displacement_curves_cleaned.json"
    with open(cleaned_json_path, 'w') as f:
        json.dump(cleaned_curves, f, indent=2)
    print(f"\nCleaned curves saved to: {cleaned_json_path}")

    # Update CSV: replace compressive_strength for ANSYS rows
    rows = []
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        for row in reader:
            rows.append(row)

    # Match ANSYS rows to curve samples (they are the last N ANSYS rows)
    ansys_indices = [i for i, r in enumerate(rows) if r.get('source') == 'ANSYS']
    print(f"\nFound {len(ansys_indices)} ANSYS rows in CSV")

    if len(ansys_indices) != len(strength_corrections):
        print(f"WARNING: {len(ansys_indices)} CSV rows but {len(strength_corrections)} curves!")
        print("Matching by order (last N ANSYS rows)")

    for csv_idx, sid in zip(ansys_indices, sorted(strength_corrections.keys())):
        old_val = float(rows[csv_idx]['compressive_strength'])
        new_val = strength_corrections[sid]
        rows[csv_idx]['compressive_strength'] = str(new_val)
        print(f"  Row {csv_idx} (sample {sid}): {old_val:.4f} -> {new_val:.4f} MPa")

    # Write updated CSV
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nUpdated CSV saved to: {csv_path}")

    # Also overwrite the original JSON with cleaned version
    with open(json_path, 'w') as f:
        json.dump(cleaned_curves, f, indent=2)
    print(f"Original JSON overwritten with cleaned curves")


if __name__ == "__main__":
    main()
