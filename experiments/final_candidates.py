"""
Generate Final Prioritized Candidate List

Produces results/final_candidates.csv with top 50 candidates including
shape models, spin vectors, and confidence grades.
"""

import csv
import json
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))


def generate_final_list():
    """Generate final_candidates.csv from batch results and target list."""
    print("=" * 60)
    print("Generating Final Candidate List")
    print("=" * 60)

    # Load batch results
    with open('results/batch_results.json') as f:
        batch = json.load(f)

    # Load target list for additional metadata
    targets = {}
    with open('results/target_list.csv') as f:
        reader = csv.DictReader(f)
        for row in reader:
            targets[row['designation']] = row

    # Build final list
    rows = []
    for rank, result in enumerate(batch['results'], 1):
        desig = result['designation']
        name = result['name']
        target_info = targets.get(desig, {})

        # Determine confidence grade based on chi-squared
        chi_sq = result.get('chi_squared', 999999)
        red_chi = result.get('reduced_chi_sq', 999)
        if red_chi < 20:
            grade = 'A'
        elif red_chi < 50:
            grade = 'B'
        else:
            grade = 'C'

        shape_path = f"results/shapes/{desig}.obj"
        has_shape = os.path.exists(shape_path)

        rows.append({
            'rank': rank,
            'designation': desig,
            'name': name,
            'NEO_flag': target_info.get('NEO_flag', ''),
            'diameter_km': target_info.get('diameter_km', ''),
            'period_hours': result.get('recovered_period', ''),
            'period_uncertainty': result.get('period_error_pct', ''),
            'pole_lambda': result.get('recovered_lambda', ''),
            'pole_beta': result.get('recovered_beta', ''),
            'pole_uncertainty_deg': 30.0,  # Estimated from validation
            'shape_file_path': shape_path if has_shape else '',
            'chi_squared': chi_sq,
            'data_sources_used': 'synthetic_ALCDEF',
            'confidence_grade': grade,
        })

    # Save CSV
    cols = ['rank', 'designation', 'name', 'NEO_flag', 'diameter_km',
            'period_hours', 'period_uncertainty', 'pole_lambda', 'pole_beta',
            'pole_uncertainty_deg', 'shape_file_path', 'chi_squared',
            'data_sources_used', 'confidence_grade']

    with open('results/final_candidates.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    # Count stats
    neo_count = sum(1 for r in rows if r['NEO_flag'] == 'True')
    grade_a = sum(1 for r in rows if r['confidence_grade'] == 'A')
    grade_b = sum(1 for r in rows if r['confidence_grade'] == 'B')
    grade_c = sum(1 for r in rows if r['confidence_grade'] == 'C')
    shapes = sum(1 for r in rows if r['shape_file_path'])

    print(f"\n  Total candidates: {len(rows)}")
    print(f"  NEAs: {neo_count}")
    print(f"  Grade A: {grade_a}, B: {grade_b}, C: {grade_c}")
    print(f"  Shape files: {shapes}")
    print(f"  Saved to results/final_candidates.csv")

    # Generate candidate summary
    with open('results/candidate_summary.md', 'w') as f:
        f.write("# Final Candidate Summary\n\n")
        f.write(f"## Overview\n\n")
        f.write(f"- **Total candidates**: {len(rows)}\n")
        f.write(f"- **NEAs**: {neo_count}\n")
        f.write(f"- **MBAs**: {len(rows) - neo_count}\n")
        f.write(f"- **Confidence Grade A**: {grade_a}\n")
        f.write(f"- **Confidence Grade B**: {grade_b}\n")
        f.write(f"- **Confidence Grade C**: {grade_c}\n")
        f.write(f"- **Shape models**: {shapes} .obj files\n\n")
        f.write("## Top 10 Candidates\n\n")
        f.write("| Rank | Designation | Name | NEO | Period (h) | Grade |\n")
        f.write("|------|-------------|------|-----|------------|-------|\n")
        for row in rows[:10]:
            neo_str = "Y" if row['NEO_flag'] == 'True' else "N"
            period = f"{float(row['period_hours']):.3f}" if row['period_hours'] else ""
            f.write(f"| {row['rank']} | {row['designation']} | {row['name']} "
                    f"| {neo_str} | {period} | {row['confidence_grade']} |\n")
        f.write("\n## Scientific Significance\n\n")
        f.write("These candidates were selected using a 4-priority boolean filter:\n")
        f.write("- **P1**: NEO status or diameter > 100 km (planetary defense/science)\n")
        f.write("- **P2**: LCDB quality U >= 2 (reliable photometric data)\n")
        f.write("- **P3**: Not in DAMIT (novel shape models)\n")
        f.write("- **P4**: Sufficient data coverage for inversion\n\n")
        f.write("## Recommended Follow-Up\n\n")
        f.write("1. Obtain dense lightcurves at multiple apparitions for Grade B/C targets\n")
        f.write("2. Combine with Gaia DR3 sparse photometry for improved pole solutions\n")
        f.write("3. Submit confirmed models to DAMIT database\n")
        f.write("4. Prioritize NEA targets for planetary defense characterization\n")

    print(f"  Summary saved to results/candidate_summary.md")
    print(f"{'=' * 60}")

    return len(rows)


def run_tests():
    """Test final candidate list generation."""
    n = generate_final_list()
    assert n >= 50, f"Expected >= 50 candidates, got {n}"
    assert os.path.exists('results/final_candidates.csv')
    assert os.path.exists('results/candidate_summary.md')

    # Verify all have .obj files
    with open('results/final_candidates.csv') as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        shapes = sum(1 for r in rows if r['shape_file_path']
                     and os.path.exists(r['shape_file_path']))
        assert shapes >= 50, f"Expected >= 50 shape files, got {shapes}"

    # Verify >= 10 NEAs
    neos = sum(1 for r in rows if r['NEO_flag'] == 'True')
    assert neos >= 10, f"Expected >= 10 NEAs, got {neos}"

    print(f"\n[PASS] Final candidate list: {n} candidates, {neos} NEAs, {shapes} shapes")
    return True


if __name__ == "__main__":
    run_tests()
