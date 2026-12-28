"""Offline scripts for the Qiu et al. 2022 MRI-only model.

download_lists.py  the rule matching each index scan to its original acquisition;
                   download-list (the IDA download list) and ptid-list
run_qiu.py  preprocessing + the five fold models, one result file per case

None of these is used during an episode; the diagnose_from_mri tool reads
the results the case builder stored.
"""
