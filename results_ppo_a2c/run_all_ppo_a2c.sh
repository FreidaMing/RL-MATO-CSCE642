
#!/bin/bash

set -e  # Stop if any experiment fails

for algo in ppo a2c; do
    for penalty in 2 10; do
        for seed in 1 2 3 4 5; do
            echo "======================================"
            echo "Running $algo | penalty=$penalty | seed=$seed"
            echo "======================================"

            python ppo_a2c_run.py \
                --algo "$algo" \
                --volume-penalty "$penalty" \
                --seed "$seed" \
                --episodes 100 \
                --iterations 300 \
                --els 2 \
                --samples 4 \
                --block 5 \
                --out "results/${algo}_lambda${penalty}_seed${seed}"
        done
    done
done

echo "All experiments completed!"
