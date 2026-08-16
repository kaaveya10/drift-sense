import csv
import math

with open('results/manifest_with_predictions.csv') as f:
    rows = list(csv.DictReader(f))

# Show all failing grayscale pairs
print('Failing grayscale pairs (error > 5px):')
print('-' * 60)
for row in rows:
    if row['image_type'] == 'grayscale_SEM':
        if row['pred_x'] and row['pred_y']:
            err = math.sqrt(
                (float(row['pred_x']) - float(row['gt_x']))**2 +
                (float(row['pred_y']) - float(row['gt_y']))**2
            )
            if err > 5:
                print(f"Pair {row['pair_id']:>3} | "
                      f"noise={row['noise_level']:6s} | "
                      f"err={err:.1f}px | "
                      f"gt=({row['gt_x']},{row['gt_y']}) | "
                      f"pred=({row['pred_x']},{row['pred_y']})")

# Show Pair 29 full details
print('\nPair 29 full details:')
print('-' * 60)
row = rows[29]
for key, val in row.items():
    print(f'  {key}: {val}')