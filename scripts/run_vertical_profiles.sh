#!/bin/bash
set -e
echo $!

# TODO: überarbeiten

module load jupyter/base/2025-01-14
source ${HOME}/Jupyter_Modules_2025/bin/activate

export OMPI_MCA_coll_hcoll_enable=0
export PYTHONUNBUFFERED=TRUE

# python plot_bars_evaluation.py selected

# python plot_bars_minimal.py classification selected
# python plot_bars_minimal.py regression selected

# python plot_bars_minimal.py classification number
# python plot_bars_minimal.py regression number
# python plot_bars_minimal.py classification selected
# python plot_bars_minimal.py regression selected
# 
# python plot_bars_minimal.py classification remaining
# python plot_bars_minimal.py regression remaining
# 
# python plot_bars_minimal.py classification all
# python plot_bars_minimal.py regression all
# 
# python plot_time_steps.py classification selected
# python plot_time_steps.py regression selected
# 
# python plot_bars_evaluation.py selected
# python plot_bars_evaluation.py remaining
# # 
# python plot_result_bars.py regression acc_1min wind
# # python plot_result_bars.py regression acc_30min compare_avg
# # python plot_result_bars.py regression acc_30min compare_thr
# # 
# python feature_importances.py
# # 
# # # python plot_result_bars.py regression acc_1min compare_scaling
# # # wait
# # # exit 0
# # 
# # # python plot_histograms.py process_rates acc_10min
# # # wait
# # # python plot_histograms.py process_rates acc_1min acc_1min
# # # wait
# # # python plot_histograms_classification.py "2023-06-23T05:00:00" "20230623" "d_qr_acc"
# # 
# # 
# python plot_histograms_prediction.py acc 10min 
python plot_histograms_combined_evaluation.py acc 1min
python plot_histograms_combined_evaluation.py acc 10min
python plot_histograms_combined_evaluation.py acc 30min
python plot_histograms_combined_evaluation.py inst 10min
python plot_histograms_combined_evaluation.py acc 10min 20200903
python plot_histograms_combined_evaluation.py acc 10min 20180307
# exit 0