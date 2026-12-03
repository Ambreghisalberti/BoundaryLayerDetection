# BoundaryLayerDetection

Part of the BL / X-line pipeline (steps 2–4: labelled set, gradient boosting model, BL predictions, map dataset). Companion repo: Maps_and_Xlines, in the same PycharmProjects folder.
Both were split from ~/BL_Xline_minimal (GitHub: Ambreghisalberti/Xlines_BL_maps), which must not be modified.

## General rules
- Notebook cells are verbatim copies of the original notebooks on kaa (see PROVENANCE.md). Any change must give the same results.
- Work step by step and only do what is asked. Ask when several similar versions of code exist.
- Never overwrite or delete data files. Never write into the reference folder `/DATA/ghisalberti/BL_Xline_minimal_outputs`.

## Machines
- The code is edited on the local computer (PyCharm). The data (`/DATA/ghisalberti/...`) and the "space" Python environment exist only on kaa (`ssh ghisalberti@kaa`, login shell zsh).
- The two machines do NOT share their home folder: local code must be copied to kaa to be tested. Use rsync, not GitHub.

## Workflow for every code change (follow these steps in order)
1. **Edit locally**, in this folder. Do not commit. Tell the user which files changed so they can review the diff in PyCharm (Git → Show Diff / Commit window).
2. **Ask for permission to test on kaa.** Do nothing on kaa before the user says yes.
3. **Copy the working files to kaa** (uncommitted changes included):
   `rsync -a --delete --exclude .git --exclude .idea --exclude data/ --exclude main.py ./ ghisalberti@kaa:~/test_code/BoundaryLayerDetection/`
4. **Run on kaa into a separate test folder**, never into the reference folder:
   - `REF=/DATA/ghisalberti/BL_Xline_minimal_outputs` (results before the change, read only)
   - `TEST=/DATA/ghisalberti/test_outputs/BoundaryLayerDetection` (results after the change)
   - `cd ~/test_code/BoundaryLayerDetection && BLXLINE_OUT=$TEST tools/space_python.sh tools/run_nb.py notebooks/<nb>.ipynb > $TEST/run_<nb>.log 2>&1`
   - `tools/space_python.sh` needs a running "space" kernel in JupyterHub on kaa: if none is found, ask the user to open a notebook with that kernel.
   - Long runs: start them with nohup in the background and check the log.
   - Only run the notebooks affected by the change.
5. **Compare** `$TEST` with `$REF` (`tools/compare.py NEW REF`, `tools/compare_tracked.py`). The test passes only if everything is IDENTICAL.
6. **If the test passes**: report the comparison to the user, then `git commit` and `git push` (from the local folder). Then ask whether to delete `$TEST` (some files are ~10 GB).
   **If anything differs or crashes**: do not commit or push. Report the differences (which file and column, how many values, max difference) and wait for the user.

## Agents (defined in ~/.claude/agents/)
- `reformer`: cleaning (names, comments, functions out of notebooks, duplicates). Does step 1 only.
- `tester`: steps 3–5 (same results on kaa data, corner-case tests in `tests/`, repetitions inside and between the two projects).
  Call it only after the user allowed testing on kaa. Commit/push (step 6) stays in the main session.

## Testing this repo
- Notebook 03 computes the predictions of 8 satellites (hours) and writes ~10 GB. If a change does not touch the prediction cell (`CommonPred.ipynb, cell 6`), hard-link the reference predictions instead (`ln -f $REF/all_pred/{sat}_pred_common_model_2025-05-06.pkl $TEST/all_pred/`) and run with `--skip "CommonPred.ipynb, cell 6]"`, as in `$REF/run_final_chain.sh`.
- Notebook 04 needs the output of 03: if 03 is not changed, symlink the reference file `BL_MMS1_THEMIS_Cluster_without_cusps_withoutNp<3_all_sat_1min_2025-05-06.pkl` into `$TEST` instead of rerunning 03.
- Compare: `BL_MMS1_THEMIS_Cluster_...pkl`, `BL_data_for_maps_...pkl` and the files of `all_pred/` with `tools/compare.py NEW REF`.
- A change in `blxline/maps.py` must also be checked in Maps_and_Xlines (the file exists in both repos).
