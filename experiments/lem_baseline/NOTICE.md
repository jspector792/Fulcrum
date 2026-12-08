# Licensing notice

This folder adapts code from **LargeEventsModel**
(https://github.com/nvsclub/LargeEventsModel, commit `7c09ef8`) by Tiago Mendes-Neves,
Luís Meireles and João Mendes-Moreira.

- Upstream's README states the code is licensed under the **GNU Affero General Public
  License (AGPL). The AGPL mandates that modified source code must be made openly available when the software is distributed or used as a network service.
- `lem_core.py` is derived from upstream `lib/lem.py` (vocabulary, MLP, simulator).
  `train_lem.py` follows upstream `0001 Train Tabular LEMs.py`. The other files are new,
  but they are written to work with the derived code, so treat the whole folder as AGPL.
- To keep FULCRUM's own license separate, this folder is untracked
  (`.git/info/exclude`), imports nothing from the FULCRUM code and is not imported by it.
  It shares data files only (raw StatsBomb JSON and index JSON in; CSVs out).
