# Author scripts for three supplementary figures

| Figure | Script | Input | Values plotted |
|---|---|---|---|
| `fig_lossabl.pdf` | `make_supp_figs.py` | `source_tables_for_figs.tex` (table `supp:tab:lossabl`) | `fig_lossabl.values.csv` |
| `fig_rankstab.pdf` | `make_supp_figs.py` | `source_tables_for_figs.tex` (tables `supp:tab:rankstab`, `supp:tab:rankstab_xt`) | `fig_rankstab.values.csv` (also holds the overlap of the 10 nearest identities, not plotted) |
| `fig_retrieve_verify.pdf` | `make_retrieve_fig.py` | values of Tab. `supp:tab:retrieve`, seed-1 rows, written in the script | `fig_retrieve_verify.values.csv` |

Run:

    python3 make_supp_figs.py source_tables_for_figs.tex <output_dir>
    python3 make_retrieve_fig.py <output_dir>

`source_tables_for_figs.tex` holds the three tables that these figures replaced in the supplementary; their numbers are unchanged. Requires Python 3 with matplotlib.
